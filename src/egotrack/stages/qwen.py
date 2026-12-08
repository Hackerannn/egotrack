"""Qwen keyframe ontology generation."""

from __future__ import annotations

import json
import re

import cv2
import numpy as np
from PIL import Image

from ..config import QwenConfig
from ..schema import ClipAnnotation, ObjectPrompt, SemanticContext
from .base import RunContext, Stage, StageError

PROMPT_VERSION = "egotrack_ontology_v1"
PROMPT = """You are annotating an egocentric manipulation video.
Return ONE JSON object and no markdown.
Use a concise task, one short scene description, and 1-5 manipulated or relevant objects.
Each object needs a short unique label and a concrete English grounding prompt.
Example:
{
  "task": "place bread on a plate",
  "scene": "a person preparing food",
  "objects": [
    {"label": "bread", "prompt": "piece of bread"},
    {"label": "plate", "prompt": "white plate"}
  ],
  "action_hints": ["pick up", "place"]
}
"""


def parse_qwen_json(text: str) -> dict:
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    candidate = fenced.group(1) if fenced else text
    try:
        data = json.loads(candidate)
    except json.JSONDecodeError:
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("Qwen response does not contain a JSON object") from None
        try:
            data = json.loads(candidate[start : end + 1])
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid Qwen JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("Qwen response must be a JSON object")
    return data


class QwenOntologyStage(Stage):
    name = "qwen_ontology"

    def __init__(self, config: QwenConfig) -> None:
        self.config = config
        self._model = None
        self._processor = None
        self._torch = None

    def _load(self) -> None:
        try:
            import torch
            from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        except ImportError as exc:
            raise StageError(
                "Qwen requires torch, transformers, accelerate, and qwen-vl-utils"
            ) from exc
        try:
            self._model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                self.config.model_id,
                torch_dtype="auto",
                device_map=self.config.device_map,
                local_files_only=self.config.local_files_only,
            ).eval()
            self._processor = AutoProcessor.from_pretrained(
                self.config.model_id,
                local_files_only=self.config.local_files_only,
            )
            if not str(self._model.device).startswith("cuda"):
                raise StageError("Qwen was not loaded on CUDA")
            self._torch = torch
        except StageError:
            raise
        except Exception as exc:
            raise StageError(f"Failed to load Qwen model {self.config.model_id}: {exc}") from exc

    @staticmethod
    def _keyframe_ids(frame_ids: list[int], count: int) -> list[int]:
        if len(frame_ids) <= count:
            return frame_ids
        indices = np.linspace(0, len(frame_ids) - 1, count).round().astype(int)
        return [frame_ids[int(index)] for index in indices]

    def process(self, clip: ClipAnnotation, context: RunContext) -> ClipAnnotation:
        self._load()
        try:
            from qwen_vl_utils import process_vision_info
        except ImportError as exc:
            raise StageError("qwen-vl-utils is required") from exc

        frame_ids = self._keyframe_ids(context.frames.frame_ids(), self.config.keyframe_count)
        images = [
            Image.fromarray(cv2.cvtColor(context.frames.get(frame_id), cv2.COLOR_BGR2RGB))
            for frame_id in frame_ids
        ]
        content = [{"type": "image", "image": image} for image in images]
        content.append({"type": "text", "text": PROMPT})
        messages = [{"role": "user", "content": content}]
        text = self._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self._processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(self._model.device)
        with self._torch.inference_mode():
            generated = self._model.generate(
                **inputs,
                max_new_tokens=self.config.max_new_tokens,
                do_sample=False,
            )
        prompt_length = inputs["input_ids"].shape[1]
        output = self._processor.batch_decode(
            generated[:, prompt_length:], skip_special_tokens=True
        )[0].strip()

        output_dir = context.output_dir
        output_dir.mkdir(parents=True, exist_ok=True)
        raw_path = output_dir / "qwen_raw_response.json"
        raw_path.write_text(
            json.dumps(
                {
                    "model_id": self.config.model_id,
                    "prompt_version": PROMPT_VERSION,
                    "keyframe_ids": frame_ids,
                    "response": output,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        try:
            data = parse_qwen_json(output)
            semantic = SemanticContext(
                task=str(data["task"]).strip(),
                scene=str(data["scene"]).strip(),
                objects=[
                    ObjectPrompt(
                        label=str(item["label"]).strip(), prompt=str(item["prompt"]).strip()
                    )
                    for item in data["objects"]
                ],
                action_hints=[str(value).strip() for value in data.get("action_hints", [])],
                qwen_model=self.config.model_id,
                raw_response_path=str(raw_path),
            )
        except Exception as exc:
            raise StageError(f"Qwen returned an invalid ontology: {exc}") from exc
        if not semantic.task or not semantic.scene:
            raise StageError("Qwen returned an empty task or scene")
        clip.semantic = semantic
        (output_dir / "qwen_annotation.json").write_text(
            semantic.model_dump_json(indent=2), encoding="utf-8"
        )
        clip.provenance["qwen"] = {
            "model_id": self.config.model_id,
            "prompt_version": PROMPT_VERSION,
            "keyframe_ids": frame_ids,
        }
        return clip

    def close(self) -> None:
        self._model = None
        self._processor = None
        if self._torch is not None and self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()
