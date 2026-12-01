# Graph + EgoJev VideoMME 快照

本轮从 GPT-4o 问题解析标注和原视频出发，构建带字幕的事件图，将事件相关性与 EgoJev 粗定位、细校验的概率融合，独立选出最多 32 帧。Qwen3-VL-8B-Instruct 使用这些帧和检索到的字幕重新回答全部 2,700 题。B0 的答题样本用于计算逐题差值。

| 实验 | 短视频 | 中视频 | 长视频 | 总体 |
|---|---:|---:|---:|---:|
| Graph + EgoJev | 80.89% | 67.89% | 57.11% | 68.63% |
| B0 | 80.33% | 64.78% | 57.00% | 67.37% |

本机原始报告位于 `results/graph_egojev/attempt_002/evaluation/report.json`，对应的 `val_qa_selected.json` 位于 `attempt_002`。数据、缓存、模型和评测产物保留在本机。

在已激活的 `remem` 环境中，从仓库根目录运行。按实际空闲情况选择四张卡，输出目录必须尚未存在。

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID python -u eval/run_graph_egojev.py \
  --gpus 0,1,2,3 --output results/graph_egojev/repro_001
```

中断后可用 `--resume-from <旧输出目录>` 和新的 `--output` 复用已完成的分片。运行依赖 `VideoMME/` 下的原视频、字幕及 `val_qa_gpt4o_2024_11_20.json`，脚本指定的本地模型，以及 `/mnt/d/hpq/lmms-eval` 中的冻结适配器提交 `f550079433cd1fcc648f85fe826adefd37f8db25`。评测会从 B0 的 `manifest.json` 校验适配器哈希，并从 `acceptance.json` 读取 B0 的逐题样本路径。离线评测使用根目录的 `videomme/` 数据集缓存。
