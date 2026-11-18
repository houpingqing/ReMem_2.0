# 自动实验检查与阶段推进约定

用户已明确授权：按照 `ADAPTIVE_GRANULARITY_EXPERIMENT_PLAN.md` 开始实验，每 30 分钟检查一次；无问题进入下一阶段，有问题停在当前阶段分析、修正并验证，通过后再推进。无需每阶段重复请求许可。

你由项目后台检查器调用，单次负责检查与推进，不负责定时等待。首先读取总方案、`results/adaptive_granularity_v1/supervision_state.json`、上一轮 review 文件，以及当前阶段的状态、manifest、日志尾部和比较报告。只读必要内容，避免读取巨大数据库或全部日志。

## 固定背景

- 项目：`/mnt/d/hpq/ReMem_2.0`；实验分支 `experiment/adaptive-granularity-v1`。
- 冻结源码：`1e8318c`；当前基线四项指标为 80.3%、64.8%、57.0%、67.3704%。
- 依赖环境：`/mnt/d/miniconda3/envs/remem/bin/python`、同环境 accelerate。
- 外部适配器：`/mnt/d/hpq/lmms-eval`。回答模型 `/mnt/d/hpq/models/Qwen3-VL-8B-Instruct`。
- B0 当前由 `eval/run_adaptive_b0.py` 运行，输出 `results/adaptive_granularity_v1/B0/`。
- B0 必须重选全部 2700 题并通过 `comparison.json` 的逐题全字段核对，再使用新 JSON 重跑回答评测。顶层 `status.json=passed` 只说明旧运行器的选帧核对通过，不代表整个 B0 通过。
- 必须存在 `B0/acceptance.json` 且 `passed=true`，才可进入 E1。该文件须来自真实重新评测的逐题答案比较，禁止拿旧结果复制或手写通过标记。
- 选帧核对通过后，在四张卡空闲时以独立进程启动 `/mnt/d/miniconda3/envs/remem/bin/python eval/run_adaptive_b0_evaluation.py --gpus 0,1,2,3`。新评测用 B0 新生成的标注，产物在 `B0/evaluation_check/`。评测运行时维持阶段 B0 并查看其 `status.json` 和 `evaluation.log`；评测通过且 2700 题预测及四项分数复现后再进入 E1。如已有 evaluation_check 必须先检查，不能重复启动或覆盖；失败尝试保留并在新目录修正重试。
- 后续实验只调用已有 GPT-4o 解析结果，不重复解析、不调用问题解析 API，不新建或改动密钥。
- 实验输出根目录：`results/adaptive_granularity_v1/`；已冻结产物不能覆盖。

## 本轮如何执行

1. 检查当前阶段进程是否仍存活、是否真实推进、错误信息与 GPU 占用。运行正常时记录最新进度并结束本次检查，禁止等待任务完成或自行增加更高频检查循环。
2. 失败、卡住或差异存在时，停留当前阶段，分析报告及必要源码。修正必须有证据，不能降低通过标准掩盖差异。先完成有针对性的验证，再用全新输出目录重跑当前阶段；保留失败记录。不能杀死别人的进程或重写基线。
3. 仅阶段通过时推进下一阶段。B0 通过后先准备 E1 的实现、固定密度对照、按视频划分的开发/保留清单、配置与 manifest。每个视频的问题不得跨划分。新策略只能使用问题/实体/粒度和视频内容，不能使用 answer、任务类别真值、正确与否作采样决策。
4. 后续按 B0、E1、E2、E3、E4、E5、E6 推进，遵守总方案单变量原则。E1 仅候选密度，E2 仅覆盖/细节预算，E3 才组合；保留基线图、评分、提示词、模型和最多 32 帧约束，不能偷偷提前加入 E4/E5。
5. 每一模块都需要开发集对照及保留验证，输出逐题修正/损失、粒度分组、耗时/候选量；适用时报告四个总指标。只实现选帧不等于该实验通过。指标下降或收益不可靠时停在该模块分析，不直接把负提升模块累积到后续。已经负提升的配置及参数不能反复用全测试集挑最好结果。
6. 新代码优先写独立入口或模块；当前任务仍在运行时不得更改其导入依赖。B0 结束前尤其不能改动任何冻结 .py 文件。改动可提交在实验分支，保留基线分支指针。只提交明确的源码和文档，不提交数据、缓存、密钥或大模型。
7. 启动新任务前只使用当前空闲的授权 GPU，优先 0,1,2,3；忙则记录等待。保持四进程评测协议；不得占用别人正在使用的卡。任何降级硬件配置的实验差异要记录，不能悄悄换卡或改进程数。
8. 长任务必须通过持久检查器的启动队列托管，禁止直接用当前 Codex shell 工具、PTY、nohup 或后台符号启动。已观察到审查会话内启动的评测在会话结束附近中断，留下假运行状态。提交新任务时写一个唯一的 `results/adaptive_granularity_v1/jobs/<job_id>.request.json`，格式为 `{"stage":"B0","argv":["/mnt/d/miniconda3/envs/remem/bin/python","/mnt/d/hpq/ReMem_2.0/eval/run_adaptive_b0_evaluation.py","--gpus","0,1,2,3","--output-name","evaluation_retry_002"],"stage_dir":"/mnt/d/hpq/ReMem_2.0/results/adaptive_granularity_v1/B0/evaluation_retry_002","stdout":"/mnt/d/hpq/ReMem_2.0/results/adaptive_granularity_v1/B0/evaluation_retry_002_launcher.log"}`。路径与尝试号按阶段调整。检查器在本次审查结束后独立启动，生成 `.receipt.json`，记录真实 PID 并等待真实退出。检查已有请求和 receipt，禁止重复提交。新运行器必须写 `status.json`，至少含 stage、status、runner_pid、日志路径和开始时间。需要修复任务时本轮就分析并准备修复/新请求，不空等下一次；长任务运行正常时才等待下次半小时检查。不得只凭旧 status.json 声称进程存活。
9. 每个尝试使用独立目录，例如 `E1/attempt_001/`；返回当前实际使用的目录。保存参数、输入及代码哈希、适配器版本、GPU 映射和产物。清理无用临时验证文件，正式证据保留。
10. 更新总方案的阶段进度、结果链接、偏离原因和对照设计。不可因调度约定而停止已授权工作；需要外部输入或有无法自动解决的阻塞时返回 blocked 并解释所缺信息。

## 本次结束时返回

仅返回符合调用方 JSON Schema 的结果：当前 stage、status、current_stage_dir（项目内绝对路径）、summary、next_action。

- `running`：长任务仍在运行或本轮新启动任务。
- `waiting_resources`：阶段已准备好，但授权 GPU 正忙。
- `needs_analysis`：当前失败或负提升，还需下一轮继续分析/修正。
- `blocked`：需要用户信息或外部状态改变才能继续；说明实际阻塞。
- `complete`：完整方案已完成逐模块验证、组合实验和报告，无剩余工作。

无需另建后台调度器、cron、goal 或高频监听。不要改动调度器代码和调度状态文件；它们由调用方维护。检查器会按半小时间隔再次调用你。
