# EgoTrack Mask

[English](README.en.md) | 简体中文

EgoTrack 是一套面向第一视角操作视频的**主动操作物体分割流水线**。
项目串联 Qwen2.5-VL、MediaPipe、Grounding DINO 与 SAM2，在
EPIC-KITCHENS VISOR 的接触关系片段上生成目标物体的视频 mask，并使用真值
mask 完成定量评测。

项目实现与实验整理：[Hackerannn](https://github.com/Hackerannn)

> 本项目负责模型编排、目标筛选、视频传播、数据转换、评测和质量分析；
> Qwen2.5-VL、Grounding DINO、SAM2、MediaPipe 与 VISOR 均使用各自公开资源。

## 项目解决什么问题

给定一段第一视角操作视频，EgoTrack 依次回答三个问题：

1. 视频中的**主动操作物体**是什么？
2. 能否在完整画面或手部候选区域中定位该物体？
3. 能否得到时间稳定、与 VISOR 真值对齐的视频 mask？

项目输出不只是可视化视频，还包括逐帧 mask、COCO 标注、mask 指标、
运行清单和实验汇总，可用于后续机器人数据生成或视觉感知研究。

本项目不负责手物接触状态预测，也不重新训练视觉语言模型、检测器或
视频分割模型。

## 核心结果

当前 benchmark 使用 10 个 EPIC-KITCHENS VISOR 片段，每个片段包含
31 至 60 帧。

| 实验 | 完成度 | Mean IoU | Median IoU | 精确目标匹配 |
|---|---:|---:|---:|---:|
| D1 | 10/10 | **0.6411** | **0.8165** | **100%** |
| D2 | 10/10 | 0.4925 | 0.6132 | 100% |
| Q1 | 10/10 | 0.4430 | 0.5697 | 60% |

D1 是当前最佳配置。增加手部中心裁剪或让 Qwen 自由选择候选目标，并没有
改善总体指标。现有主要失败原因是同类实例歧义、物体部分可见以及抽屉等
场景级目标。

逐片段结果和失败分析见
[`docs/results.md`](docs/results.md)。

## 效果展示

### D1：完整画面分割

| 盘子 | 豆奶 |
|:---:|:---:|
| ![盘子 D1](docs/assets/demo/plate-d1.gif) | ![豆奶 D2](docs/assets/demo/soy-milk-d2-two-hands.gif) |
| 全帧目标分割，IoU 0.8881 | 双手候选约束，IoU 0.7843 |

### Q1：目标选择成功与失败

| 成功：麦片袋 | 失败：勺子被识别为抽屉 |
|:---:|:---:|
| ![麦片袋 Q1 成功](docs/assets/demo/cereal-bag-q1-success.gif) | ![勺子 Q1 失败](docs/assets/demo/spoon-q1-failure.gif) |
| Qwen 选择到有效候选，IoU 0.9439 | 目标类别错误，IoU 0.0113 |

失败案例被保留在项目展示中。当前问题不只是 mask 传播质量，还包括
“语义类别正确时实例是否选对”以及“候选列表是否选中了真正的主动物体”。

## 技术链路

```text
第一视角视频 / 图像序列
  → VISOR in_contact_object 目标，或 Qwen 主动物体提议
  → MediaPipe 手部关键点、候选排序和可选手部 ROI
  → Grounding DINO 多锚点候选检测
  → 最佳种子的双向 SAM2 视频传播
  → JSON / COCO / Overlay
  → VISOR 真值 mask 定量评测
```

推理与评测严格分离：

- 真值 mask、接触关系和动作标签只在评测阶段使用；
- Qwen、DINO 和 SAM2 不接触 VISOR 真值；
- 每帧记录预测 mask、检测框、目标类别和 IoU；
- 失败运行保留错误信息，不生成伪造结果。

## 三组实验

| 实验 | 目标来源 | DINO / SAM2 策略 |
|---|---|---|
| D1 | VISOR 接触关系目标 | 完整画面检测、手部感知排序、单个最佳种子 |
| D2 | VISOR 接触关系目标 | 完整画面 + MediaPipe 手部裁剪，最多三个回退种子 |
| Q1 | Qwen 候选约束选择 | 与 D2 相同的 DINO/SAM2 后端 |

D1 和 D2 使用数据标签作为目标来源，用于衡量 mask 流水线本身的能力。
Q1 只接收 RGB 关键帧和无序候选列表，其中包含干扰类别；Qwen 不会看到
正确目标、接触关系、动作描述或真值 mask。

## 工程实现

- 构建 Qwen、MediaPipe、Grounding DINO、SAM2 的模块化推理流水线；
- 实现手部感知的目标候选排序和手部中心 ROI；
- 修复 VISOR `853×480` 标注画布缩放问题；
- 修复 SAM2 非方形视频中的 box prompt 坐标语义；
- 实现 DINO 目标类别约束、候选回退和失败结果保留；
- 设计 D1/D2/Q1 三组可复现对照实验；
- 输出逐帧 JSON、COCO、mask 指标、运行清单和诊断视频；
- 使用严格验证脚本检查 30 次运行及最终指标是否一致。

## 快速开始

环境要求：

- Python 3.10–3.12
- NVIDIA CUDA GPU
- CUDA-compatible PyTorch
- Qwen2.5-VL、Grounding DINO、MediaPipe 和 SAM2 模型文件

```bash
python3.11 -m venv .venv
source .venv/bin/activate

pip install -e '.[models]'
bash scripts/setup_models.sh
python scripts/check_environment.py
```

## VISOR 测试子集

最终实验使用 EPIC-KITCHENS VISOR `P01_107` 视频中的 10 个片段。目标来自
VISOR 稀疏 `in_contact_object` 关系，而不是仅根据画面中存在的物体选择。
片段覆盖盘子、食品盒、豆奶、麦片盒、麦片袋、抽屉、勺子和杯子。

源视频与真值 mask 统一缩放到 `1280×720`。

```bash
bash scripts/fetch_visor_p01_107.sh

python scripts/prepare_visor_subset.py \
  --dataset-config configs/visor_p01_107_clips.yaml \
  --source-dir datasets/visor_source \
  --output datasets/visor_contact10 \
  --overwrite
```

生成目录：

```text
datasets/visor_contact10/
├── manifest.yaml
├── provenance.json
└── clips/<clip_id>/
    ├── frames/*.jpg
    └── gt_masks/*.png
```

## 运行实验

运行并评测全部 30 次 D1/D2/Q1 实验：

```bash
python scripts/run_experiments.py \
  --manifest datasets/visor_contact10/manifest.yaml \
  --output-root outputs/experiments_v3 \
  --overwrite
```

每次运行都会生成 `mask_metrics.json`。汇总指标包括目标匹配率、mask IoU、
Dice、mask 帧覆盖率、时间 IoU、运行时间和失败原因。

严格验证本地结果：

```bash
python scripts/validate_results.py \
  --root outputs/experiments_v3 \
  --strict
```

不重新运行模型，仅根据已有结果重新生成 README 演示：

```bash
python scripts/render_demo_previews.py
```

## 输出结构

```text
outputs/experiments_v3/
├── experiment_summary.json
├── experiment_summary.md
├── summary_report.md
└── <clip_id>/<experiment>/
    ├── clip_full.json
    ├── frames/*.json
    ├── annotations.coco.json
    ├── mask_metrics.json
    ├── overlay.mp4
    ├── run_manifest.json
    └── run_failed.json          # 仅失败时生成
```

覆盖层用于人工检查 mask 质量：

- VISOR 真值 mask：低透明度绿色填充，仅用于展示；
- SAM2 预测 mask：65% 填充和明亮轮廓；
- Grounding DINO 检测框：黄色；
- 同时显示目标标签、逐帧 IoU、目标放大区域和 `NO PREDICTION` 状态；
- MediaPipe 手部骨架仅用于诊断，不参与接触状态评分。

真值轮廓在推理完成后绘制，不会被送入任何模型。

## 当前局限

- 每个片段只关联一个语义类别，类别正确不代表实例正确；
- 部分可见物体、小物体和大型场景对象仍容易失败；
- Qwen 的候选选择可能混淆相邻的操作相关物体；
- 10 个片段适合验证工程链路和形成定量基线，不代表完整 VISOR benchmark；
- 下一步更值得解决的是实例级目标跟踪和候选关联，而不是继续增加模型数量。

## 数据与许可证

完整处理数据、全部 overlay、指标、运行清单和报告暂存于私有
Hugging Face Dataset：

`wanjr/egotrack-benchmark-v3`

如需复现可申请访问。原始数据、模型权重和完整 `outputs/` 不提交到 Git。

VISOR 使用 CC BY-NC 4.0 许可证，仅可用于其研究和非商业用途。使用数据时
需要遵守 VISOR 和 EPIC-KITCHENS 的许可条款并引用对应论文。

## 更多文档

- [数据集与 VISOR 帧映射](docs/dataset.md)
- [架构说明](docs/architecture.md)
- [实验结果与失败分析](docs/results.md)
- [Hugging Face Dataset Card 模板](docs/huggingface_dataset_card.md)
- [发布策略](docs/publishing.md)
- [模型说明](docs/models.md)
- [参考资料](docs/references.md)

## License

项目代码使用 [MIT License](LICENSE)。第三方模型、数据集和机器人资源仍遵循
各自上游许可证。
