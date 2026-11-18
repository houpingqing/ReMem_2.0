# 项目历史产物清理记录

日期：2026-11-18 (Asia/Shanghai)。按用户要求删除过期测评和中间文件，保留问题解析及冻结基线。

## 保留范围

- 当前 67.3704% 原始实验目录、完整选帧 JSON 和逐题预测。
- 2026-11-18 回答阶段复跑日志、结果和逐题预测。
- 早期冻结记录 `BASELINE_FREEZE.md` 引用的 GPT-4o 原始基线结果及选帧 JSON。
- 原视频、字幕、parquet、模型、源码、实验方案及 Git 历史。
- 下列每种现存解析配置的一份完整问题解析；路径保持不变。

| 文件 | 模型 / 来源 | 题数 | SHA-256 |
|---|---|---:|---|
| `VideoMME/val_qa_gpt4o_2024_11_20.json` | GPT-4o，gpt-4o-2024-11-20 | 2700 | `2c9a119b898a85c471323365971b3557886aa5a1a23a3c6004aca9b7b56a6e99` |
| `VideoMME/val_qa_doubao_no_thinking_v2.json` | 豆包，无思考模式 v2 | 2700 | `e8df3866b02c2796a4edc549529b74d326054c77479aca0ba2d980ac4f34edf5` |
| `VideoMME/val_qa.json` | 早期解析，来源模型未确认；保留原文件，不猜测模型身份 | 2700 | `e55867fe448a42a7aef019b77fe60d61516f09f5e18a4b1f3e5edf240440e089` |

本次项目范围内未发现独立的 DeepSeek 完整解析文件；不据此断言其他目录没有保存。粒度取反文件属于派生实验，不作为另一模型的原始解析保留。

## 历史指标简表

仅保留紧凑指标用于后续对照；被删除实验的完整 JSON、日志、数据库与分片不再留存。分组分数为历史日志显示的一位小数，平均分优先取结果 JSON。

| 实验目录 | 短 | 中 | 长 | 平均 | 原始产物 |
|---|---:|---:|---:|---:|---|
| videomme_32_5e3401d_detquery_long30 | 80.3000% | 64.8000% | 57.0000% | 67.3704% | 保留 |
| videomme_32_5e3401d_repro | 79.0000% | 64.2000% | 54.2000% | 65.8148% | 已清理 |
| videomme_32_5e3401d_repro_long30 | 78.8000% | 62.3000% | 56.3000% | 65.8148% | 已清理 |
| videomme_32_5e3401d_seed1234_long30 | 78.2000% | 63.8000% | 56.0000% | 66.0000% | 已清理 |
| videomme_32_adaptive_density_v1 | 76.3000% | 60.8000% | 54.1000% | 63.7407% | 已清理 |
| videomme_32_baseline_rerun_20261118 | 80.3000% | 64.8000% | 57.0000% | 67.3704% | 保留 |
| videomme_32_granularity_graph_v2 | 76.0000% | 59.2000% | 52.8000% | 62.6667% | 已清理 |
| videomme_32_granularity_sfinch_v1 | 76.4000% | 61.6000% | 53.7000% | 63.8889% | 已清理 |
| videomme_32_multimodal_gpt4o_2024_11_20 | 未记录 | 未记录 | 未记录 | 未记录 | 已清理 |
| videomme_32_multimodal_gpt4o_2024_11_20_1fps | 78.1000% | 64.2000% | 55.0000% | 65.7778% | 已清理 |
| videomme_32_multimodal_gpt4o_2024_11_20_1fps_boundary5 | 78.2000% | 63.7000% | 53.4000% | 65.1111% | 已清理 |
| videomme_32_multimodal_gpt4o_2024_11_20_stride5 | 78.0000% | 66.9000% | 55.9000% | 66.9259% | 已清理 |
| videomme_32_remem | 未记录 | 未记录 | 未记录 | 64.5556% | 已清理 |
| videomme_32_remem_gpt4o_2024_11_20 | 未记录 | 未记录 | 未记录 | 63.1481% | 保留 |
| videomme_32_remem_gpt4o_2024_11_20_flip_g | 未记录 | 未记录 | 未记录 | 63.8519% | 已清理 |
| videomme_32_remem_video | 75.8000% | 60.8000% | 53.9000% | 63.4815% | 已清理 |
| videomme_32_sqlite_event_summaries | 79.0000% | 64.1000% | 54.3000% | 65.8148% | 已清理 |
| videomme_32_sqlite_event_summaries_long30 | 79.0000% | 64.1000% | 56.2000% | 66.4444% | 已清理 |

## 删除清单

| 路径 | 文件数 | 文件字节数 |
|---|---:|---:|
| `VideoMME/val_qa_gpt4o_2024_11_20_flip_g.json` | 1 | 2827606 |
| `VideoMME/val_qa_selected.json` | 1 | 3665345 |
| `VideoMME/val_qa_selected_doubao_no_thinking_v2.json.shards` | 8 | 2109477 |
| `VideoMME/val_qa_selected_gpt4o_2024_11_20_flip_g.json` | 1 | 5073469 |
| `VideoMME/val_qa_selected_multimodal_gpt4o_2024_11_20_1fps.json` | 1 | 65998265 |
| `VideoMME/val_qa_selected_multimodal_gpt4o_2024_11_20_1fps_boundary5.json` | 1 | 60817769 |
| `VideoMME/val_qa_selected_multimodal_gpt4o_2024_11_20_stride5.json` | 1 | 24512489 |
| `VideoMME/val_qa_sqlite_event_summaries.json` | 1 | 63714272 |
| `VideoMME/val_qa_sqlite_event_summaries_long30.json` | 1 | 25988069 |
| `results/videomme_32_5e3401d_detquery_long30/val_qa_selected.json.shards.4gpu` | 4 | 2382224 |
| `results/videomme_32_5e3401d_repro` | 10 | 39976182 |
| `results/videomme_32_5e3401d_repro_long30` | 10 | 32866072 |
| `results/videomme_32_5e3401d_seed1234_long30` | 10 | 32966740 |
| `results/videomme_32_adaptive_density_v1` | 17 | 2402499899 |
| `results/videomme_32_granularity_graph_v2` | 5 | 7697201 |
| `results/videomme_32_granularity_sfinch_v1` | 6 | 7471546 |
| `results/videomme_32_multimodal_gpt4o_2024_11_20` | 1 | 118637 |
| `results/videomme_32_multimodal_gpt4o_2024_11_20_1fps` | 7 | 6703036 |
| `results/videomme_32_multimodal_gpt4o_2024_11_20_1fps_boundary5` | 8 | 6817823 |
| `results/videomme_32_multimodal_gpt4o_2024_11_20_stride5` | 4 | 6698803 |
| `results/videomme_32_remem` | 2 | 1886354 |
| `results/videomme_32_remem_gpt4o_2024_11_20_flip_g` | 2 | 1885723 |
| `results/videomme_32_remem_video` | 3 | 2002184 |
| `results/videomme_32_sqlite_event_summaries` | 10 | 4558306350 |
| `results/videomme_32_sqlite_event_summaries_long30` | 10 | 1193302063 |

合计 125 个文件，文件逻辑大小 8,558,287,598 字节（约 7.97 GiB）。实际磁盘回收量以文件系统为准。

执行状态：已完成。删除后已核对三份问题解析与当前冻结选帧文件的 SHA-256，均未改变。
