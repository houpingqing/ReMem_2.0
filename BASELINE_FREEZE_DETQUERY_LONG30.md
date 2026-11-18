# VideoMME baseline freeze: deterministic query fusion, long stride 30s

## Frozen source

- Git branch: `baseline/videomme-67.37-detquery-long30`
- Parent source commit: `5e3401d` (`Add SQLite event summaries and graph retrieval baseline`)
- Experiment change: deterministic CLIP question/entity fusion and stable per-question seed in `frame_select_v2.py`.
- Frame selector SHA-256: `6920fc8e67c85ae3a95f09cc2898924801b4d5c823c5bbcb47e8b95780bb1c36`
- Freeze commit: recorded after this document and the selector change are committed.

This is the experiment version associated with `results/videomme_32_5e3401d_detquery_long30/`. It is not the unmodified `5e3401d` source commit.

## Evaluation configuration

- Query feature: deterministic CLIP question/entity fusion; no randomly initialized `MemoryQueryExpander`.
- Per-question selector seed: base seed `1234`.
- Event-boundary stride: 5 seconds.
- Long-video candidate-frame stride: 30 seconds.
- Final frame budget: 32.
- Answer model: Qwen3-VL-8B-Instruct.
- Model arguments: `use_topk=True,nframes=32,max_pixels=786432,enable_thinking=False`.
- Evaluation log records 675/675 model responses and aggregate score 67.3704.
- Run log: `results/videomme_32_5e3401d_detquery_long30/pipeline.log`.

## Frozen result artifacts

- Selected annotation: `results/videomme_32_5e3401d_detquery_long30/val_qa_selected.json`
  - SHA-256: `fe44aab740b95512d569246112b33a8158fcd1a2437a2d948abffcc6f2bbfe68`
- Aggregated evaluation result: `results/videomme_32_5e3401d_detquery_long30/evaluation/models__Qwen3-VL-8B-Instruct/20261117_160957_results.json`
  - SHA-256: `a7e5e678df10396811cfb3b1ef8303adfd8b77eff6f6ee69112c744ad36949ba`
- Evaluation log: `results/videomme_32_5e3401d_detquery_long30/evaluation.log`
- Frame-selection log: `results/videomme_32_5e3401d_detquery_long30/frame_selection.log`

| Video duration group | Accuracy |
|---|---:|
| Short | 80.3% |
| Medium | 64.8% |
| Long | 57.0% |
| Overall | 67.3704% |

The result artifacts are retained locally under `results/`; they are not copied into Git because they are large. Future comparisons should use this branch and preserve the listed annotations, model arguments, and evaluation protocol.
