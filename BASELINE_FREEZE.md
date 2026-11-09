# ReMem VideoMME baseline freeze

Freeze date: 2026-11-09 (Asia/Shanghai)

This is a retrospective baseline record. The implementation order was missed: a temporary, standalone `event_boundary.py` was added and exercised before this record existed. That file has been removed, and the `ruptures` package installed for it has been uninstalled. No event-boundary code was connected to frame selection or evaluation. Future implementation work starts only after this record is reviewed and retained.

## Source versions

- ReMem repository: `36b050b934ca96b3bef7bc5fe0c321102be8d1e0` (`原始版本`).
- lmms-eval checkout: `/mnt/d/hpq/lmms-eval`, commit `94373bfefa93c903b5e13dbefb42f39d19feded8` (`原始版本`).
- Baseline selection code remains in `frame_select.py`; it was not edited for the temporary VideoStir experiment.
- Environment: `/mnt/d/miniconda3/envs/remem`; Python 3.10; PyTorch `2.12.0+cu126`; Transformers `4.57.6`; Accelerate `1.15.0`.

## Inputs and selected frames

- Query annotation: `VideoMME/val_qa_gpt4o_2024_11_20.json` (2,700 questions).
- Selected-frame annotation: `VideoMME/val_qa_selected_gpt4o_2024_11_20.json` (2,700 questions; 32-frame budget).
- Video root: `VideoMME/videos`.
- Parser model: `gpt-4o-2024-11-20` through the configured OpenAI-compatible API; credentials are intentionally not recorded here.
- Frame-selection model: `openai/clip-vit-large-patch14-336`.
- Frame selection used the first four visible GPUs in the recorded 4-GPU run. Random seed was not separately recorded for frame selection.

SHA-256:

| Artifact | SHA-256 |
|---|---|
| `frame_select.py` | `951a176e58e1a9351d5ebdd7e0ec1364ecb6646ccb757de2db83744c59914d52` |
| `encoder.py` | `4df12d51d301a3e770efc50101387c0537345db25952befd6019c4384e4cdb42` |
| `dataset.py` | `4127d4ea8428319eecbc5f576698496c288d6e468dae41debaa5996f85cb4bd3` |
| `twfinch.py` | `435c4461c95d52ccc96c40e2a9b03c55d29365906ec800756a886fbde17e021c` |
| `VideoMME/val_qa_gpt4o_2024_11_20.json` | `2c9a119b898a85c471323365971b3557886aa5a1a23a3c6004aca9b7b56a6e99` |
| `VideoMME/val_qa_selected_gpt4o_2024_11_20.json` | `1f4025d798e2cd57c9211c529dbb62cf8c8371ddbca51814c017e98423954540` |
| `eval/videomme_qwen3_vl.sh` | `397037c8eb8cc524644005f38648a4a5e44236d512a939f95a983a2f92032012` |
| Qwen3-VL `config.json` | `5cd452860dc1e9c29dd71cc3cef7f39b338b7a40793f7a260655c2d3568f3661` |
| Qwen3-VL `model.safetensors.index.json` | `520b2e05079402e9468a8701d03d1154d14b2599593afb6effa7fb60c1bff070` |

The Qwen3-VL checkpoint is `/mnt/d/hpq/models/Qwen3-VL-8B-Instruct` and consists of four safetensors shards. Per-shard SHA-256:

| Checkpoint shard | SHA-256 |
|---|---|
| `model-00001-of-00004.safetensors` | `d5d0aef0eb170fc7453a296c43c0849a56f510555d3588e4fd662bb35490aefa` |
| `model-00002-of-00004.safetensors` | `8be88fb5501e4d5719a6d4cc212e6a13480330e74f3e8c77daa1a68f199106b5` |
| `model-00003-of-00004.safetensors` | `83de00eafe6e0d57ccd009dbcf71c9974d74df2f016c27afb7e95aafd16b2192` |
| `model-00004-of-00004.safetensors` | `0a88b98e9f96270973f567e6a2c103ede6ccdf915ca3075e21c755604d0377a5` |

## Evaluation result

- Result JSON: `results/videomme_32_remem_gpt4o_2024_11_20/models__Qwen3-VL-8B-Instruct/20261107_045907_results.json`.
- Per-question outputs: sibling `20261107_045907_samples_videomme_remem.jsonl`.
- Effective sample count: 2,700.
- VideoMME perception score: `63.148148148148145` (63.15%). The saved evaluator JSON contains one overall perception score, not separate short/medium/long scores.
- Evaluation model arguments: `pretrained=/mnt/d/hpq/models/Qwen3-VL-8B-Instruct,use_topk=True,nframes=32,max_pixels=786432,enable_thinking=False`.
- Batch size: 1; four processes; GPUs `0,1,2,3`; seeds recorded by evaluator: random 0, NumPy 1234, Torch 1234, few-shot 1234.
- Result JSON SHA-256: `e54f5389c2f4b7b02d169748ff587c7dd316f23ce70f6e1f90c9cbfb06dc9e45`.
- Samples JSONL SHA-256: `4a994e9a0cf83a7c1d477b074b5eb6e8d6b90b12d09a210397bb95ceac806bdb`.

## Excluded from the frozen baseline

`README_innovation.md`, `query_parser_v2.py`, the GPT-4o helper scripts, and `videomme/` are untracked workspace artifacts and are not part of the frozen ReMem source commit. The temporary `event_boundary.py` is removed. Do not overwrite the listed input annotations, selected-frame annotation, result JSON, samples JSONL, or model checkpoint when implementing subsequent steps.
