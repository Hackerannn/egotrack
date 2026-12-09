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

PROMPT_VERSION = "egotrack_active_object_v6"
PROMPT = """You are annotating egocentric active-object segmentation data.
Return ONE JSON object and no markdown.
Images are complete keyframes from one continuous clip in chronological order.
Identify the single physical object that a hand is directly touching, holding,
using, or manipulating. The target must be supported by the hand region, not
merely by an action description. Ignore ingredients, destinations, containers,
and scene objects that appear only as the goal of the activity. Ignore tables,
floors, walls, furniture, rooms, and incidental background objects.
If two hands manipulate different objects, choose the object with the clearest
direct hand contact. If the exact label is uncertain, use a short generic
physical-object label rather than inventing a detailed name.
Do not choose an object merely because it is physically close to the hand.
Use changes across keyframes: prefer an object that is grasped, lifted, moved,
occluded by the hand, poured, or visibly manipulated. A static nearby object is
a distractor.
Return exactly one object with a unique short label, a concrete English
grounding prompt naming only the object, and an optional confidence.
Example:
{
  "objects": [
    {
      "label": "spoon",
      "prompt": "metal spoon directly held by the hand",
      "confidence": 0.86
    }
  ]
}
"""
CANDIDATE_PROMPT = """
The allowed candidate labels are listed below. They are unordered and include
distractors. Select exactly one candidate label; never invent a label outside
the list. Use the visual and temporal criteria in the main instructions.
Candidates:
{candidates}
"""

BACKGROUND_OBJECT_TERMS = (
    "background",
    "ceiling",
    "counter",
    "countertop",
    "desk",
    "factory",
    "floor",
    "furniture",
    "machine bed",
    "room",
    "scene",
    "table",
    "wall",
    "work area",
    "workbench",
    "workstation",
    "workspace",
)


def filter_background_objects(
    objects: list[ObjectPrompt],
) -> tuple[list[ObjectPrompt], list[str]]:
    """Remove scene-level labels and enforce unique, actionable object prompts."""
    kept: list[ObjectPrompt] = []
    rejected: list[str] = []
    seen: set[str] = set()
    for item in objects:
        label_key = item.label.casefold().strip()
        if any(term in label_key for term in BACKGROUND_OBJECT_TERMS):
            rejected.append(item.label)
            continue
        if label_key in seen:
            continue
        seen.add(label_key)
        kept.append(item)
        if len(kept) == 3:
            break
    return kept, rejected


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

    def _generate(self, messages: list[dict], process_vision_info) -> str:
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
        return self._processor.batch_decode(generated[:, prompt_length:], skip_special_tokens=True)[
            0
        ].strip()

    def process(self, clip: ClipAnnotation, context: RunContext) -> ClipAnnotation:
        self._load()
        try:
            from qwen_vl_utils import process_vision_info
        except ImportError as exc:
            raise StageError("qwen-vl-utils is required") from exc

        frame_ids = self._keyframe_ids(context.frames.frame_ids(), self.config.keyframe_count)
        image_roles = [f"KEYFRAME_FULL frame={frame_id}" for frame_id in frame_ids]
        images = [
            Image.fromarray(cv2.cvtColor(context.frames.get(frame_id), cv2.COLOR_BGR2RGB))
            for frame_id in frame_ids
        ]
        content = [{"type": "image", "image": image} for image in images]
        prompt = PROMPT
        if self.config.candidate_labels:
            candidates = "\n".join(f"- {label}" for label in self.config.candidate_labels)
            prompt += CANDIDATE_PROMPT.format(candidates=candidates)
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]
        output = self._generate(messages, process_vision_info)
        initial_output = output
        candidate_correction = None
        if self.config.candidate_labels:
            try:
                selected = str(parse_qwen_json(output)["objects"][0]["label"]).strip()
            except (KeyError, IndexError, TypeError, ValueError):
                selected = ""
            allowed = {item.casefold().strip() for item in self.config.candidate_labels}
            if selected.casefold() not in allowed:
                correction = (
                    f'Your previous label "{selected}" is not allowed. Choose exactly one '
                    "label from the candidate list below based on the object directly "
                    "manipulated by a hand. Copy the chosen label verbatim. Return the "
                    "same JSON schema and no markdown.\n\n"
                    + "\n".join(f"- {label}" for label in self.config.candidate_labels)
                )
                messages.extend(
                    [
                        {
                            "role": "assistant",
                            "content": [{"type": "text", "text": output}],
                        },
                        {
                            "role": "user",
                            "content": [{"type": "text", "text": correction}],
                        },
                    ]
                )
                output = self._generate(messages, process_vision_info)
                candidate_correction = {
                    "initial_label": selected,
                    "reason": "label outside candidate set",
                }

        output_dir = context.output_dir
        output_dir.mkdir(parents=True, exist_ok=True)
        raw_path = output_dir / "qwen_raw_response.json"
        raw_path.write_text(
            json.dumps(
                {
                    "model_id": self.config.model_id,
                    "prompt_version": PROMPT_VERSION,
                    "keyframe_ids": frame_ids,
                    "image_roles": image_roles,
                    "initial_response": initial_output,
                    "response": output,
                    "candidate_correction": candidate_correction,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        try:
            data = parse_qwen_json(output)
            objects = [
                ObjectPrompt(
                    label=str(item["label"]).strip(),
                    prompt=str(item["prompt"]).strip(),
                    confidence=item.get("confidence"),
                )
                for item in data["objects"]
            ]
            objects, rejected_objects = filter_background_objects(objects)
            if not objects:
                raise ValueError("Qwen returned only background or scene-level objects")
            objects = objects[: self.config.max_objects]
            if self.config.candidate_labels:
                allowed = {item.casefold().strip(): item for item in self.config.candidate_labels}
                canonical = allowed.get(objects[0].label.casefold().strip())
                if canonical is None:
                    raise ValueError(
                        f"Qwen selected a label outside the candidate set: {objects[0].label}"
                    )
                objects[0] = objects[0].model_copy(update={"label": canonical})
            semantic = SemanticContext(
                objects=objects,
                qwen_model=self.config.model_id,
                raw_response_path=str(raw_path),
            )
        except Exception as exc:
            raise StageError(f"Qwen returned an invalid ontology: {exc}") from exc
        clip.semantic = semantic
        (output_dir / "qwen_annotation.json").write_text(
            semantic.model_dump_json(indent=2), encoding="utf-8"
        )
        clip.provenance["qwen"] = {
            "model_id": self.config.model_id,
            "prompt_version": PROMPT_VERSION,
            "keyframe_ids": frame_ids,
            "image_roles": image_roles,
            "filtered_background_labels": rejected_objects,
            "candidate_labels": self.config.candidate_labels,
            "candidate_correction": candidate_correction,
        }
        return clip

    def close(self) -> None:
        self._model = None
        self._processor = None
        if self._torch is not None and self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()
