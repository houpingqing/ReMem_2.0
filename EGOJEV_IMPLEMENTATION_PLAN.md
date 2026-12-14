# EgoJev coarse-to-fine evidence selection experiment

## Frozen comparison

Compare against `results/adaptive_granularity_v1/B0/val_qa_selected.json` and its passed `acceptance.json`. The frozen B0 is 2,700 VideoMME questions evaluated with Qwen3-VL-8B-Instruct, 32 selected frames, and the current lmms-eval adapter. Its reference accuracy is short 80.33%, medium 64.78%, long 57.00%, overall 67.37%.

Only `frame_idx` changes. Keep the 2,700 question rows, question text, options, answers, selected-frame budget (maximum 32), answering model/checkpoint, generation settings, evaluator, and scoring fixed. The selector must never read the gold `answer` field.

## Selector

1. Divide each source video into 32 equal temporal bins. Decode the midpoint frame of each bin as a low-resolution, separate image. Label images 1 through 32 in temporal order. Present the labeled images, question, and answer options to Qwen3-VL. Append the selection prefix to the assistant turn. Score the full numeric continuation including its closing bracket by summing conditional log probabilities. Reuse the visual prefix cache and normalize the scores over the candidate labels to get `Pc`.
2. Divide the video into four equal windows. Sum `Pc` within each window and refine the three highest-mass windows. Each refined window is divided into 32 equal bins and read as a separate labelled-image decision by the same Qwen checkpoint, producing a local distribution `q_w`. Scale it so its mass equals that window's coarse mass. For the unrefined window, split each coarse-bin mass equally among its four fine children.
3. Map every fine bin `s` to its parent coarse bin `j(s)`. Compute `P*(s) ∝ sqrt(Pc[j(s)] * Pf[s])`, normalize, and place 32 frame samples at probability quantiles `(b + 0.5) / 32`. Treat each fine bin as having uniform density. Interpolate within the bin at each quantile and map that timestamp to an original source frame. If rounding collides, adjust the indices locally to keep 32 distinct source frames whenever available.
4. Write a new annotation preserving all B0 fields and replacing only `frame_idx`; store selector settings and probability diagnostics in a separate JSONL. Evaluate this annotation through the same frozen lmms-eval path, then report short, medium, long, overall accuracy, paired transitions, localization concentration, and runtime.

## Validation gates

- Preflight verifies passed B0 acceptance, exact question IDs, immutable question/options/answer/video metadata, numeric label continuations and free VRAM on the requested GPUs.
- CPU checks verify all probability vectors normalize, refinement preserves the selected window's mass before fusion, quantile indices are monotonic, and output rows preserve every field except `frame_idx`.
- A small GPU smoke run must complete coarse and fine logit readout and one answer evaluation before launching all 2,700 questions.
- Full evaluation is compared question-by-question to B0. Improvement is accepted only if overall accuracy increases without silently changing model inputs or scoring. Report per-duration deltas regardless of outcome.

## Costs and interpretation

For each question the selector reads 32 coarse images plus 3 × 32 fine images, then the answerer reads up to 32 selected images. This is substantially more VLM visual input than B0. Coarse-to-fine improves localization only if the model's listwise label probabilities track evidence; a higher localization mass is not itself a higher answer score. VideoMME does not provide evidence-time annotations for validating localization directly, so the full multiple-choice score is the outcome metric. A negative result remains informative and should be reported without tuning on the full test set.

The final answer stage uses the B0 generation path and 32-frame budget to isolate selection. EgoJev’s separate answer-logit and post-answer timestamp readouts are outside this comparison. The evaluator snapshot restores the B0 hashes for the tracked adapter and task files on top of the local evaluator package.
