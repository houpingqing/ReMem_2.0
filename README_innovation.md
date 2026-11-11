# Reasoning with Memory: A Temporal Granularity-Adaptive Framework for Training-Free Long Video Understanding

<p align="center">
  <a href="https://arxiv.org/abs/2607.24794"><img src="https://img.shields.io/badge/arXiv%20paper-2607.24794-b31b1b.svg" alt="arXiv paper"></a>
  <a href="https://arxiv.org/pdf/2607.24794"><img src="https://img.shields.io/badge/Paper-PDF-b31b1b.svg" alt="Paper PDF"></a>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2607.24794">Reasoning with Memory: A Temporal Granularity-Adaptive Framework for Training-Free Long Video Understanding</a>
</p>

## Overview

This repository contains the official implementation of **ReMem**, a training-free keyframe selection framework for zero-shot LongVideoQA.

ReMem is designed for the plug-and-play setting as a keyframe sampling method: before sending a long video to an MLLM, it selects a compact set of informative frames under a fixed visual-token budget. Unlike static query-to-frame selection, ReMem explicitly models the temporal granularity of each question and the structural memory of the video.

## Motivation

![Motivation and performance comparison](assets/intro.png)

Multimodal Large Language Models (MLLMs) demonstrate strong generalization on video tasks, but their restricted context windows make long video understanding difficult. Existing keyframe selection methods usually compare the query with each frame independently. This static query-to-frame matching can retrieve locally relevant frames, but it often overlooks relationships between different moments in the video.

As shown above, different questions require different temporal granularities. Fine-grained questions may only need dense evidence around a short moment, while long-range reasoning questions require frames that preserve event evolution and temporal dependencies. Uniform sampling wastes visual tokens, while purely query-adaptive methods can over-sample redundant frames from a few high-scoring segments.

ReMem addresses this limitation with memory-augmented temporal granularity-adaptive sampling. It uses LLM long-term memory to parse the question, estimates how much temporal context is needed, and then uses video structural memory to route the final frame budget across temporally coherent events.

## Abstract

We propose **ReMem**, a temporal granularity-adaptive keyframe selection framework for training-free LongVideoQA. ReMem introduces a dual-level memory-augmented adaptation mechanism. At the query level, **Memory-Driven Question Parsing** uses an LLM to estimate temporal granularity and extract visual entities from the question and candidate answers. At the video level, **Synergistic Dual-Semantic Frame Alignment** builds a structural memory graph over CLIP frame features, and **Structure-Aware Dynamic Frame Routing** selects temporally coherent, query-relevant keyframes for downstream MLLM reasoning.

Across four LongVideoQA benchmarks and three MLLMs, ReMem achieves strong zero-shot performance. For example, with LLaVA-Video, ReMem reaches **54.5%** on LVBench and **67.1%** on LongVideoBench.

## Method

![Overview of ReMem](assets/method.png)

ReMem contains three main stages:

1. **Memory-Driven Question Parsing**
   - Estimate query temporal granularity with GPT-4o.
   - Extract discriminative visual entities from the question and candidate answers.

2. **Synergistic Dual-Semantic Frame Alignment**
   - Encode questions, entities, and video frames with CLIP.
   - Enhance the query with entity memory.
   - Build a temporal-semantic memory graph over video frames.
   - Fuse static visual-semantic similarity and memory-augmented temporal-semantic similarity.

3. **Structure-Aware Dynamic Frame Routing**
   - Form a candidate frame pool from dual-semantic scores.
   - Cluster candidate frames with TW-FINCH.
   - Allocate the final frame budget across coherent temporal events.
   - Feed the selected frames to an MLLM through `lmms_eval`.

## Installation

Create a Python environment and install the core dependencies:

```bash
conda create -n remem python=3.10
conda activate remem

pip install torch torchvision
pip install transformers openai decord pillow numpy scipy scikit-learn accelerate
```

The question parsing code uses the OpenAI Python SDK, but it can connect to any
OpenAI-compatible server. For a locally served Qwen3-8B model, set the endpoint
and model name before running the question parsing stage:

```bash
export OPENAI_API_KEY="EMPTY"
export OPENAI_BASE_URL="http://127.0.0.1:8000/v1"
export OPENAI_MODEL="Qwen/Qwen3-8B"
```

`OPENAI_API_KEY="EMPTY"` is only a placeholder required by the SDK; a local
OpenAI-compatible server does not need a real OpenAI key. If your server uses a
different model name or address, change `OPENAI_MODEL` or `OPENAI_BASE_URL`.

## Dataset Preparation

The current code release includes a Video-MME-style example, but the ReMem preprocessing pipeline is the same for other LongVideoQA datasets such as LongVideoBench, MLVU, and LVBench. For a new dataset, prepare an annotation JSON with the same fields, place the videos under a dataset-specific video directory, and update the paths in `frame_select.py`.

For example, Video-MME can be organized as:

```text
VideoMME/
|-- videos/
|   |-- xxx.mp4
|   `-- ...
`-- val_qa.json
```

Each item in the annotation JSON should contain the fields used by `frame_select.py`:

```json
{
  "question_id": "example_id",
  "video_name": "example.mp4",
  "question": "What happens after the person enters the room?",
  "candidates": ["A", "B", "C", "D"],
  "duration": 120.0,
  "granularity": 0.7,
  "entity_keywords": ["person entering room", "doorway", "following action"]
}
```

The `granularity` and `entity_keywords` fields are produced by the query parsing utilities:

- `granularity_analysis.py`: maps each question to a continuous temporal granularity score.
- `entity_extraction.py`: extracts 3-5 visually discriminative entity phrases from the question and answer candidates.

Example usage inside your data preparation script:

```python
import os
from granularity_analysis import classify_question as classify_granularity
from entity_extraction import classify_question as extract_entities

api_key = os.environ["OPENAI_API_KEY"]

granularity = float(classify_granularity(question, api_key))
entity_keywords = extract_entities(question, candidates, api_key)
```

## Frame Selection

Before running frame selection, check the dataset paths in `frame_select.py`:

Using Video-MME as an example:

```python
label_path = "./VideoMME/val_qa.json"
video_root = "./VideoMME/videos"
output_path = "./VideoMME/val_qa_selected.json"
```

Then run:

```bash
python frame_select.py
```

The output JSON will include:

```json
{
  "frame_idx": [0.0, 30.0, 75.0, "..."]
}
```

By default, LLaVA-Video uses a 64-frame budget, while Qwen2-VL and Qwen3-VL use a 32-frame budget in the provided evaluation scripts.

## Evaluation

Evaluation follows the [`lmms_eval`](https://github.com/EvolvingLMMs-Lab/lmms-eval) toolkit.

Install `lmms_eval`:

```bash
git clone https://github.com/EvolvingLMMs-Lab/lmms-eval
cd lmms-eval
pip install -e .
```

Make sure your local `lmms_eval` setup reads the selected `frame_idx` field from the ReMem output annotation when `use_topk=True` is enabled.

Example evaluation scripts are provided under `eval/`.

The scripts evaluate:

- `LLaVA-Video-7B-Qwen2` with 64 selected frames.
- `Qwen2-VL-7B-Instruct` with 32 selected frames.
- `Qwen3-VL-8B-Instruct` with 32 selected frames.

Please update checkpoint paths in the scripts according to your local environment:

```text
./LLaVA-Video-7B-Qwen2
./Qwen2-VL-7B-Instruct
./Qwen3-VL-8B-Instruct
```

## 创新点实现方案（基于官方 ReMem）

本节是基于当前官方代码结构的实现设计，**不是已完成的代码改动**。目标是在保留 ReMem 基线、CLIP 编码器和评测接口的前提下，实现 PPT 中的两个创新：多模态时序记忆图，以及面向问题意图的粒度自适应动态选帧。建议先把当前基线结果和环境配置记录下来，再在独立分支或新文件中实现 V2，确保任何阶段都可以回退并进行公平对照。

### 1. 当前基线与改造边界

当前主流程位于 `frame_select.py`：

1. 读取问题的 `granularity` 和 `entity_keywords`，用 `encoder.py` 中的 CLIP 模型编码问题、关键词及视频帧。
2. `dataset.py:load_video_1fps` 按 1 FPS 解码视频，产生实际视频帧索引 `frames_id`。
3. `build_memory_graph` 对帧特征做 KMeans，取代表帧作为图节点，只建立时间相邻边和视觉相似边；`graph_reasoning` 从问题相关节点开始做两轮扩散。
4. 将静态相似度和记忆图相似度融合，取最多 150 个候选帧，再由 TW-FINCH 聚类并分配固定 64 帧，写回 `frame_idx`。

因此本方案保留 CLIP 特征提取、现有评分作为基础信号、TW-FINCH 作为可选事件聚类工具，以及 `frame_idx` 输出字段。主要替换点是现有 `build_memory_graph`/`graph_reasoning` 的单一帧图，以及 `worker` 中“固定候选数 + 固定预算”的路由逻辑。暂不改动 `lmms_eval` 模型调用方式；评测仍读取 `frame_idx`，Qwen3-VL 的 32 帧设置和 LLaVA-Video 的 64 帧设置继续作为各自预算上限。

### 2. 创新一：构建多模态时序记忆图

#### 2.1 图的节点设计

将图从“少量视觉代表帧”扩展为异构图。建议先实现视觉与时间主干，再把可用的字幕、ASR 和 OCR 作为可选证据接入，避免没有这些标注时流程无法运行。

| 节点类型 | 必要字段 | 生成方式 |
| --- | --- | --- |
| `event` | `event_id`、`start_sec`、`end_sec`、`frame_ids`、视觉特征、边界置信度 | 将 1 FPS 帧序列切成时间连续的事件片段；边界综合相邻 CLIP 特征变化、相似度曲线变化和 TW-FINCH 分组确定 |
| `frame` | 原始帧索引、时间戳、CLIP 特征、所属事件 | 直接复用现有 1 FPS 解码及 CLIP 帧特征；保存解码帧索引，后续输出仍写原视频帧索引 |
| `concept` | 文本、概念类别（实体/动作）、CLIP 文本特征 | 从问题和候选答案抽取实体、动作及区分答案所需的视觉概念；用 CLIP 文本—帧相似度将概念锚定到相关事件，避免把未在视频中出现的问句实体直接当成事实 |
| `subtitle` / `asr` | 文本、起止时间、文本特征、来源 | 有带时间戳字幕或 ASR 结果时加载；没有时跳过，不伪造音频内容 |
| `ocr` | 识别文本、时间戳、置信度 | 可选接入 OCR 结果；首版可以不启用，后续按需增加提取器 |

#### 2.2 图的边设计

边采用显式类型和权重，至少包含：

- `contains`：事件包含帧、字幕或 OCR 片段。
- `before`、`temporal_adjacent`：事件的时间先后和相邻关系，边上保留时间间隔。
- `visual_similar`：视觉语义相近事件之间的边，权重由 CLIP 特征相似度给出。
- `same_entity`、`same_action`：同一实体或动作概念在多个事件中的关联，由概念与事件的对齐分数建立。
- `text_visual_align`、`audio_visual_align`：字幕/OCR/ASR 与视觉事件的时间及语义对齐边。
- `causal_candidate`：可选的候选因果关系边，必须记录证据来源和置信度。仅凭先后顺序不能断言因果；没有明确文本或视觉证据时，只保存 `before` 关系，不生成事实性的因果边。

首版建议用稀疏邻接表保存图，而不是构造所有节点间的稠密矩阵。每个节点保存 `type`、时间范围、特征引用和来源，每条边保存 `type`、`weight`、`source`。这样可在保持现有 PyTorch/NumPy 技术栈的同时支持异构关系扩散；无需一开始引入 PyG/DGL。

#### 2.3 事件边界与多模态证据

先对全视频做现有 1 FPS 粗采样和 CLIP 编码。按时间顺序计算相邻帧特征差异，并结合 TW-FINCH 的时间聚类结果生成连续事件段；对短于最小时长的片段合并，对过长片段在明显特征变化处切分。边界置信度由特征变化强度、聚类边界和问题相关性共同记录。边界阈值先作为配置参数，并在验证集上校准，不在实现中写死为对所有视频通用的常数。

字幕/ASR/OCR 接口使用统一的时间片段格式，例如 `[{"start_sec": 2.1, "end_sec": 4.8, "text": "...", "source": "asr"}]`。可先支持用户提供的字幕或预先生成的 ASR/OCR JSON；之后再单独接入音频识别和 OCR 工具。这样能先验证多模态图的检索逻辑，也不把额外模型依赖、解码错误混入基线复现。

### 3. 创新二：面向问题意图的粒度自适应动态选帧

#### 3.1 问题解析输出

将当前只输出连续 `granularity` 和 `entity_keywords` 的解析结果扩展为结构化查询。建议增加 `question_type`（`local_action`、`long_range`、`mixed`）、`granularity`、`entity_keywords`、`action_keywords`、`temporal_cues` 和 `evidence_modalities`。保留原字段名以兼容旧标注；新增字段缺失时根据 `granularity` 与关键词使用回退规则。解析仍通过现有 OpenAI SDK 兼容接口调用 Qwen3-8B，不要求更换推理模型。

粒度方向沿用当前代码约定：高 `granularity` 表示短时、局部细节，低值表示跨时段或长程理解。问题解析要区分“需要看多长时间范围”和“需要多少局部细节”：例如混合问题既要覆盖事件起因与结果，也要在关键动作窗口内密集取帧。

#### 3.2 查询驱动的图检索

用问题、候选答案以及实体/动作关键词构成查询锚点，分别与 `event`、`concept`、`subtitle` 和 `ocr` 节点计算文本—视觉或文本—文本相关性，再从高相关节点沿不同类型边做带重启概率的有限步扩散。扩散时按关系类型设置权重，避免大量视觉相似边淹没时间关系。对长程/因果类问题优先保留跨越多个时间段的高相关事件路径；对局部动作问题优先定位少量候选事件及其细粒度窗口；混合问题同时保留关键局部窗口和较远的上下文事件。

输出不仅是一个排序分数，还应保留命中的事件、节点路径、时间范围和对应帧索引，便于检查“为什么选这些帧”。因果问题可通过 `before`、实体持续出现和明确的多模态证据形成候选证据链，但模型最终判断仍交给下游 MLLM。

#### 3.3 粗到细定位、帧密度和预算分配

1. **全局粗扫：**沿用 1 FPS 特征作为低成本全视频索引，对每个事件计算问题相关度、图扩散激活度、边界置信度及事件时间位置。
2. **定位候选片段：**按查询激活度找峰值事件，并沿时间邻接/实体关系扩展；局部问题扩展范围较窄，长程问题保留分散的相关事件，混合问题同时保留局部窗口与远端上下文。相邻重叠窗口合并，避免重复覆盖。
3. **窗口内细采样：**在预算允许时，对局部动作窗口以高于 1 FPS 的采样密度解码；其余片段保持稀疏采样。长程问题把帧分散到多段关键事件，不能把预算全部耗在一个相似度峰值上。
4. **按事件分配预算：**先确定总上限 `B`（由评测模型配置决定，Qwen3-VL 默认 32，LLaVA-Video 默认 64），再按事件相关性、图路径覆盖、问题类型和冗余惩罚分配到事件。每个被检索事件先获得最小覆盖份额，剩余预算按边际收益迭代分配；同一短窗口内使用时间间隔约束/最大边际相关性抑制重复帧。
5. **组装与兼容：**将最终视频帧去重并按原始时间排序，输出原视频的 `frame_idx`。首版始终输出不超过 `B` 且尽量达到 `B` 的帧数，以兼容当前评测脚本的固定 `nframes` 配置；短视频不足预算时只输出有效的不同帧，不重复伪造索引。只有确认评测适配器能消费变长帧列表后，才开放低于预算的输出策略。

可将事件优先级写成可调的加权和，例如 `event_score = w_q * query_similarity + w_g * graph_activation + w_p * path_coverage + w_b * boundary_confidence - w_r * redundancy`。权重通过验证集上的消融实验选取；局部、长程、混合三类使用不同的预算分配规则，而不是仅靠一个粒度值直接决定固定采样间隔。

### 4. 建议的代码组织与逐步实施

先新增模块，避免一开始重写官方主程序：

| 文件 | 职责 |
| --- | --- |
| `query_parser_v2.py` | 结构化解析问题意图、粒度、实体/动作及时间线索；保留旧解析结果回退 |
| `multimodal_memory.py` | 定义节点/边数据结构；从帧特征、时间边界及可用字幕/OCR/ASR 构建异构记忆图 |
| `evidence_extractors.py` | 统一读取预计算的字幕/ASR/OCR 时间片段；各模态缺失时返回空集合 |
| `dynamic_frame_router.py` | 查询锚定、关系加权扩散、候选窗口生成、细采样和帧预算分配 |
| `frame_select_v2.py` | 串接解析结果、1 FPS 编码、记忆图和动态路由；沿用原标注格式及 `frame_idx` 输出 |

实施顺序：

1. **冻结基线：**记录当前代码版本、模型权重、解码设置、随机种子、输入标注和基线准确率；保存原 `frame_select.py` 输出，后续所有方案使用同一视频、问题和帧预算比较。
2. **扩展标注：**先给每题离线生成并人工抽查 `question_type` 等结构化查询字段。保留原 `granularity`/`entity_keywords`，保证旧版 JSON 仍能运行。
3. **构建视觉事件图：**仅使用现有 1 FPS CLIP 特征创建事件/帧节点和时间、视觉边；输出可读 JSON 诊断文件，抽查边界、时间戳及帧索引映射。
4. **加入概念和文本证据：**用 CLIP 将问题实体/动作锚定到事件；先读取外部字幕/ASR/OCR JSON，再分别启用实际提取器。对比无文本证据与有文本证据时的节点检索结果。
5. **实现意图检索和路由：**先复用原有融合分数作为 `query_similarity`，逐步加入图扩散、路径覆盖、局部/长程/混合分配和去冗余。保留配置开关以便逐项关闭做消融。
6. **接入下游评测：**保证输出记录含 `question_id`、原字段和 `frame_idx`，帧索引对应原视频帧；用现有 `use_topk=True` 流程跑小批样例，确认取帧顺序、有效帧数和模型输入一致后再跑完整验证集。
7. **调参与汇报：**只在验证集调窗口阈值、关系权重和预算比例；最终测试集仅评估一次。保存逐题选帧、命中事件、分配预算、图路径和失败原因，确保结果可复查。

### 5. 验证与消融设计

使用同一数据划分、视频解码器、CLIP 权重、下游 MLLM、提示词和帧预算比较：

| 版本 | 内容 | 用途 |
| --- | --- | --- |
| A | 官方 ReMem 原流程 | 复现基线 |
| B | A + 多模态异构图，仍用原选帧预算策略 | 衡量图结构贡献 |
| C | A + 粒度/意图动态路由，使用原图 | 衡量选帧策略贡献 |
| D | B + C 完整方法 | 衡量组合效果 |
| E | D 去掉字幕/ASR/OCR，或去掉路径扩散/窗口内细采样 | 定位各组件贡献 |

主要报告 Video-MME 等目标基准的准确率，并同时记录每题实际帧数、时间覆盖范围、跨事件覆盖率、重复帧比例、选帧阶段耗时和显存。若主张因果/长时推理改进，应单独按局部动作、长程事件、因果/多跳问题分组报告，检查收益是否确实来自跨事件证据覆盖，而非总帧数或下游提示词变化。

### 6. 重要实现约束

- 当前 `frame_select.py` 中 `MemoryQueryExpander` 是随机初始化的线性层，除非有训练或固定权重依据，不应把它作为可复现的语义增强来源；V2 应优先使用已编码的 CLIP 文本概念和可解释的相似度/图传播，或明确保存并加载经过训练的权重。
- 图节点时间戳统一使用秒，写回 `frame_idx` 时使用解码器对应的原始帧索引；不能把 1 FPS 序列位置误当成原视频帧号。
- 音频、字幕、OCR 均为可选输入。没有相应数据时，方法退化为视觉—文本事件图，仍可完成核心实验；不得把缺失模态静默当作空白事实或生成虚假的边。
- 所有预算以评测配置为准，消融时固定预算。动态是“预算在事件与时间窗口之间重新分配”，不是无约束增加总输入帧数。
- 保留基线脚本和输出作为对照；先验证新旧路径的索引与评测兼容性，再将 V2 设为默认入口。

### 7. 代码级落地清单：模型、文件和函数改动

下面给出建议的首版实现。首版的多模态范围明确为**视频视觉 + 问题文本 + 可选时间戳 ASR/OCR 文本**；不把“字幕文本向量”误称为原始音频声学向量。这样可以在现有 CLIP 和 Qwen 环境上先完成主体创新，再决定是否增加声学编码器。

#### 7.1 模型职责固定

| 用途 | 模型 | 在本项目中的调用位置 |
| --- | --- | --- |
| 问题意图、粒度、实体/动作和时间线索解析 | `Qwen/Qwen3-8B`，通过现有 OpenAI 兼容接口 | 新增 `query_parser_v2.py`；复用 `OPENAI_BASE_URL`、`OPENAI_MODEL`。输出 JSON，不让它直接预测帧号 |
| 视频帧与文本的共享语义向量 | 现有 `./models/clip-vit-large-patch14-336`（OpenAI CLIP ViT-L/14@336） | 复用 `encoder.py:CLIPDoubleTower`；用于问题/关键词/ASR/OCR 文本向量、帧向量、相似度和图节点特征 |
| 最终视频问答 | `./Qwen3-VL-8B-Instruct`，保持当前 `eval/videomme_qwen3_vl.sh` 配置 | 只在 `lmms_eval` 阶段回答问题；不在帧选择循环中反复调用，保证与基线比较时下游模型不变 |
| 可选语音识别 | `openai/whisper-large-v3` | 新增离线 `extract_asr.py`，每个唯一视频预处理一次，输出带起止秒数的 ASR JSON；帧选择多卡 worker 只读缓存，不各自加载 Whisper |
| 可选画面文字识别 | PaddleOCR 的 PP-OCR 模型 | 新增离线 `extract_ocr.py`，仅对粗采样帧或候选事件帧运行，输出带时间戳和置信度的 OCR JSON；第一轮实验可关闭 |

模型入口可参考 [CLIP ViT-L/14@336](https://huggingface.co/openai/clip-vit-large-patch14-336)、[Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B)、[Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct)、[Whisper large-v3](https://huggingface.co/openai/whisper-large-v3)。项目已有 CLIP 与 Qwen3-VL 本地权重时继续使用本地路径；新增 Whisper/OCR 仅为启用对应模态时的离线依赖。

#### 7.2 查询标注字段与 `query_parser_v2.py`

在 `prepare_videomme.py` 当前构造每条 QA 标注的位置，保留原字段，并增加以下字段：

```json
{
  "granularity": 0.82,
  "question_type": "local_action",
  "entity_keywords": ["person", "door"],
  "action_keywords": ["opens the door", "walks into the room"],
  "temporal_cues": ["after entering"],
  "evidence_modalities": ["visual", "asr"]
}
```

在 `query_parser_v2.py` 实现 `parse_question(question, candidates) -> dict`：用一条 Qwen3-8B 请求返回 JSON；解析失败时依次尝试剥离 Markdown 代码围栏、修复 JSON，再退回当前 `granularity_analysis.classify_question` 和 `entity_extraction.classify_question`。在 `prepare_videomme.py` 中缓存解析结果，按 `question_id` 跳过已完成项。若已存在旧版 `val_qa.json`，增加一个单独的 `enrich_annotations.py` 对缺失字段补齐，避免覆盖原标注。

解析约束：`question_type` 只能是 `local_action`、`long_range`、`mixed`；`granularity` 必须是 `[0,1]` 浮点数且沿用“高值=局部短时”的方向；动作/实体词条各输出 3–5 个短语。选帧算法不读取 Qwen 的自由文本推理链，只读取校验后的字段。当前 `frame_select.py` 中随机初始化的 `MemoryQueryExpander` 在 V2 路径中不复用；改成 CLIP 特征的确定性归一化加权，避免每次运行产生不同的查询向量。

#### 7.3 多模态图代码改动

新增 `multimodal_memory.py`，实现以下纯数据/算法接口：

```python
build_events(frame_features, frame_ids, fps, boundary_cfg) -> list[Event]
build_memory_graph(events, frame_features, query, evidence, clip_model) -> MemoryGraph
typed_personalized_pagerank(graph, seed_scores, relation_weights, steps=3, restart=0.6)
```

具体生成顺序：

1. 在 `frame_select.py:worker()` 调用现有 `load_video_1fps(video_path)` 和 `text_guided_frames_tokens(...)` 得到粗采样帧特征。保留 `frames_id` 为源视频帧索引；`dataset.py` 新增 `load_video_at_fps(video_path, fps, start_sec, end_sec)`，只负责窗口细采样并同样返回源视频帧索引。
2. `build_events` 对按时间排列的 CLIP 帧特征计算 `d_t = 1 - cosine(f_t, f_(t-1))`。将 `d_t` 的局部峰值作为视觉边界候选，再与 TW-FINCH 在整段 1 FPS 特征上的分组变化合并；最小/最大事件时长作为配置项。首版不训练边界网络。每个事件保存 `start_sec/end_sec/frame_ids/pooled_feature/boundary_confidence`。TW-FINCH 聚类标签必须按时间连续段拆分，不能把相隔很远但同类的帧误合并成一个连续事件。
3. 为每个事件创建一个 `event` 节点，为代表帧创建 `frame` 节点并连 `contains` 边。代表特征取事件内 CLIP 帧向量的归一化均值；保留全部粗采样帧引用供后续选帧。
4. 将 `entity_keywords`、`action_keywords`、答案选项和 ASR/OCR 片段分别用 CLIP text tower 编码成 `concept`、`asr`、`ocr` 节点。对 ASR/OCR 边，要求时间区间与事件重叠；再以 CLIP 文本—事件相似度过滤弱关联，连 `text_visual_align` 边。没有缓存文件时相应节点集合为空，图构建仍继续。
5. 只连接必要边：时间相邻事件连 `temporal_adjacent`；事件对按 top-k CLIP 相似度连 `visual_similar`；实体/动作文本对事件相似度超过配置阈值时连 `same_entity`/`same_action`；ASR/OCR 与时间重叠事件连对齐边。保存边权、关系类型和来源。先不自动建立断言式 `causes` 边；需要跨事件推理时沿时间边与实体/动作边寻找候选路径。

推荐的首版边权均归一化到 `[0,1]`：

```text
w_visual = max(0, cosine(event_i, event_j))
w_align  = time_overlap_ratio * max(0, cosine(text_node, event_node))
w_temporal = exp(-abs(start_j - end_i) / tau)
```

在 `typed_personalized_pagerank` 中先按关系类型乘 `relation_weights`，再对每个节点的出边归一化。查询种子分数由 Qwen 提供的实体/动作 CLIP 文本特征与节点的最大相似度组成；用现有问题—帧 CLIP 相似度作为视觉种子。迭代 `activation = restart * seed + (1-restart) * A.T @ activation` 三轮，输出节点激活和可追溯的高分邻接路径。实现时统一矩阵方向，保证 `A[i,j]` 表示 `i -> j`，避免扩散时把边方向反用。

#### 7.4 动态路由代码改动与可执行算法

新增 `dynamic_frame_router.py`，核心接口为：

```python
route_frames(question_meta, graph, coarse_scores, frame_ids,
             video_path, clip_model, frame_budget, config) -> dict
```

将 `frame_select.py:worker()` 中从 `alpha = ...` 到 `selected_indices` 的固定流程抽成该函数。V2 逐项替换关系如下：

| 当前代码位置 | 当前行为 | V2 改法 |
| --- | --- | --- |
| `worker()` 解析 `granularity/entity_keywords` | 只读旧字段 | 读取 `question_type` 等新字段；缺字段时由 `granularity` 回退分类 |
| `MemoryQueryExpander` 初始化与 `E_q_prime` | 随机初始化线性层融合关键词 | 移除该 V2 调用；用 CLIP 问题向量和实体/动作向量按相关度加权求和并归一化 |
| `build_memory_graph()` | KMeans 代表点 + 时间链/视觉相似矩阵 | 改为 `multimodal_memory.build_memory_graph()`，生成事件、帧、概念、ASR/OCR 异构节点和有类型边 |
| `graph_reasoning()` | 两轮同权传播 | 改为类型加权的三轮 Personalized PageRank，保留路径来源 |
| `topk(final_scores, 150)` + `finch_cluster(...,64)` | 固定 150 候选、静态聚类配额 | 改为事件级候选窗口检索、窗口内二次采样和按总预算 `B` 分配 |
| `data['frame_idx'] = ...` | 写固定 64 左右帧 | 仍写同一字段；写入去重、升序的源视频帧索引，另可写 `selected_events` 诊断信息 |

具体路由顺序：

1. **算基础分：**对每个粗采样帧计算 `S_v = cosine(question_CLIP, frame_CLIP)`；对每个问题概念计算 `S_k`；将事件内帧分数取 top-mean 作为事件相关度 `S_e`。
2. **合并图分：**把事件种子相关度与 Personalized PageRank 激活归一化后融合：`R_e = 0.50*S_e + 0.35*P_e + 0.15*boundary_confidence`。权重作为配置，先固定做消融，之后只在验证集调。
3. **选事件/窗口：**按 `R_e` 排序取峰值事件；局部问题优先相邻高分事件，长程问题优先选时间上分散且覆盖不同阶段的事件，混合问题同时保留峰值窗口和至少一个远端高分事件。按时间合并重叠窗口，并将命中事件 ID、时间范围写入诊断记录。
4. **先分配预算：**`B` 从评测配置读取，不硬编码在算法中。建议首轮固定比例：`local_action` 将 80% 预算给峰值局部窗口、20% 给其余上下文；`long_range` 分别为 25%/75%；`mixed` 为 55%/45%。`granularity` 在各窗口内部控制密度：高值窗口内更密、低值在更长时间范围稀疏覆盖。比例是起始超参数，验证集调优且消融中固定总帧数。
5. **窗口内取帧：**每个局部窗口调用新增 `dataset.load_video_at_fps(..., fps=2.0, ...)` 得到细粒度候选帧并用同一 CLIP 编码；长程上下文从 1 FPS 粗采样池选帧。候选帧得分包含视觉相关度、事件图激活和实体/动作对齐分；用最大边际相关性选择，若与已选帧视觉相似度过高或时间距离过近则扣分，直到该窗口预算用完。
6. **预算兜底：**若某窗口候选不足，把剩余预算给下一个高分未覆盖事件；若总候选仍不足 `B`，只输出真实唯一帧，不伪造帧号。保存前校验索引范围 `0 <= idx < len(VideoReader(video_path))`，按原视频帧索引排序。

建议 `frame_select_v2.py` 的主流程写成下面的伪代码，便于先单视频调试再接多 GPU：

```python
meta = load_and_validate_annotation(item)
coarse_frames, raw_ids, fps = load_video_1fps_with_fps(video_path)
frame_feats = clip_encode_images(coarse_frames)
query = encode_question_and_concepts(meta, clip_model)
events = build_events(frame_feats, raw_ids, fps, cfg.boundaries)
evidence = load_asr_ocr_cache(video_name)  # 缺失时为空
graph = build_memory_graph(events, frame_feats, query, evidence, clip_model)
node_scores, paths = typed_personalized_pagerank(graph, query, cfg.relations)
selected = route_frames(meta, graph, frame_scores, raw_ids,
                        video_path, clip_model, budget, cfg.router)
item["frame_idx"] = selected["frame_idx"]
item["selected_events"] = selected["event_ids"]  # 可选诊断字段
```

#### 7.5 实际文件修改顺序

1. `query_parser_v2.py`：先完成结构化 Qwen JSON 解析和字段校验；`prepare_videomme.py`/`enrich_annotations.py`：生成缓存标注。
2. `dataset.py`：增加返回 `(frames, original_frame_ids, timestamps)` 的 `load_video_at_fps`，用 `VideoReader.get_avg_fps()` 将秒数转换成源帧索引；不改变现有 `load_video_1fps`，避免破坏基线。
3. `multimodal_memory.py`：先只实现视觉事件边界和 `event/frame` 图，检查索引；再加入 query concept；最后读取 ASR/OCR 缓存并建立对齐边。
4. `extract_asr.py`、`extract_ocr.py`：离线生成 `VideoMME/evidence/asr/<video_id>.json` 与 `VideoMME/evidence/ocr/<video_id>.json`；按视频缓存，失败的视频写明错误并允许无该模态继续运行。
5. `dynamic_frame_router.py`：先只用粗采样帧实现事件选择与固定预算；确认准确输出源帧索引后，再加入局部 2 FPS 二次解码、类型预算和去冗余。
6. `frame_select_v2.py`：串接上述模块，JSON 输入输出沿用 `frame_select.py` 的结构。完成单 GPU 小批处理后再复用原来的 `mp.spawn` 分片/合并机制；每个 worker 只加载 CLIP，不能每个进程重复加载 Whisper。
7. `eval/videomme_qwen3_vl.sh`：保持 Qwen3-VL 模型及 `use_topk=True,nframes=32` 不变，只把输入 annotation 指向 V2 选帧输出。这样测得差异来自选帧与记忆图，而不是问答模型变化。

V2 首轮必须能在 ASR/OCR 关闭时完整运行；开启 ASR/OCR 后只增加图节点与对齐边，不应改变标注 schema 和下游 `frame_idx` 接口。对每个样例保存 `question_type`、`event_id/start/end`、各事件预算、最终帧索引和路由分数，方便人工逐题核查。

## Acknowledgement

This project builds on excellent open-source projects, including [AKS](https://github.com/ncTimTang/AKS), [lmms_eval](https://github.com/EvolvingLMMs-Lab/lmms-eval), thanks for their excellent works.


## Citation

If you find ReMem useful for your research, please consider citing our paper:

```bibtex
@article{meng2026reasoning,
  title={Reasoning with Memory: A Temporal Granularity-Adaptive Framework for Training-Free Long Video Understanding},
  author={Meng, Linghao and Li, Qiankun and Mao, Junyuan and Liao, Pujin and He, Zhicheng and Zhang, Enbo and Wang, Kun and Liu, Yang and Fu, Huazhu and Jin, Yueming},
  journal={arXiv preprint arXiv:2607.24794},
  year={2026},
  note={Accepted by ECCV 2026}
}
```
