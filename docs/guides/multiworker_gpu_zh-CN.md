# 单 GPU owner 的多进程搜索供给

旧θ5的[10×1000准备配置](../archive/next_az_training_zh-CN.md)采用W8/A500/B500/micro64/slot1/wait5ms，源run后续轮0–9完成。此设置限定该历史负载，不能当作当前实体注意力／M4的最快配置；吞吐与资源范围依对应实际记录解释。

native_cuda_pool 后端使用 spawn 搜索进程和主进程中的唯一冻结 CUDA 模型。搜索进程独占游戏、原生 PUCT 树、特征编码、逐局校验与归档；主进程只处理跨进程合批、推理与结果分发。现有 native_cuda、native_cpu、CPU eager 和旧采集格式继续走原路径。旧 alphazero_loop_cuda.json 未替换。

2026-11-26 当前 λ 分支采用 W14/A2000、每 worker 两槽。worker 写共享槽时把实际叶宽补零到最小 `candidate_buckets` 档位。owner 继续合并同模型的不同编译桶，按批内最大桶分配目标宽度。同宽槽段连续复制，混宽批内的窄槽段在 C++ 中逐行扩宽。`padding_positions` 只统计 owner 扩宽产生的补零，worker 写入时的补零未计入。超出最后编译桶但未超 `shared_candidate_width` 的请求统一落到共享容量桶和 eager 路径。

## 配置语义

| 字段 | native_cuda_pool 含义 |
| --- | --- |
| backend | native_cuda_pool 启用本协议；旧 native_cuda 仍是单进程 |
| workers | 旧采集外层进程数，池化后端必须为 1，绝不复制 CUDA 模型 |
| search_workers W | 请求的搜索进程数；实际为 min(W, A, 本次缺失游戏数) |
| total_active_games A | 本次采集全局同时保有的游戏上限，与 W、B 独立 |
| max_batch_size B | owner 单次物理推理的全局行数上限 |
| local_microbatch | 一个 worker 单槽导出的最大行数 |
| shared_slots | 每个 worker 的共享输入/结果槽数 |
| shared_candidate_width | 每槽预分配的最大候选宽度；超出时显式报容量错误，需在配置中增大 |
| candidate_buckets | worker 写 shm 的对齐档位；同桶槽段在 owner 中单次 `memcpy`，混桶编译批仍直接合批并在 C++ 中扩宽，超出最大档而不超共享容量时使用共享容量档、eager 推理 |
| max_batch_wait_ms | owner 见到首批 READY 后等待其它描述符的有限时间 |
| precision | 默认 `float32`；CUDA owner 可选 `tf32`/`bfloat16`/`float16`（简写 `fp32`/`bf16`/`fp16` 统一为长名） |
| fused_entity_ops | 仅 EntityAttention 冻结推理可选的 self QKV／cross KV 合并与显式 FFN epilogue 候选，默认 false |
| leaf_cache_rows | owner 叶输入精确缓存容量，默认 0 禁用；非默认值只允许 `native_cuda_pool` |
| compact_candidate_transport | 共享 schema 字段，默认 false；仅在 `native_cuda_pool` 允许显式启用 |

所有容量为正整数。shared_candidate_width 至少覆盖最大编译档位。池化后端要求 batch_interface=native、native_transport=reused；推理默认 FP32，精度与融合为显式 opt-in。active_games_per_worker 是旧后端字段，在新后端不控制并发；示例中设为 1 以免误读。

新增字段在默认值时不写入 `to_dict()`/manifest，已有 `precision: float32` 仍按旧格式保留，因此旧 manifest、语义指纹和恢复路径不变；启用项会进入配置与指纹。

`leaf_cache_rows=N>0` 在 owner gather 后、launch 前消费：按推理器/模型、policy/value、候选桶与源宽度、完整有效 FP32 内容及 mask 做精确 key，先识别同批重复，再命中已完成批结果；只把 miss 行压到 staging 前缀进入真实前向，随后按原 logical 行序回填。缓存按 `pipeline_slots` 分 lane，容量在 lane 间拆分，默认 0 时完全旁路。`owner["leaf_cache"]` 记录 logical/unique/physical 行、同批与既有命中、全命中批、graph rows/padding 和字节量；命中数不等于已省掉静态图 batch padding。owner 输出校验、双 lane 与原始 world/simulation 行身份保持不变。

有限验证入口：

```bash
conda run -n splendor env PYTHONPATH=src python -m pytest -q tests/test_leaf_inference_cache.py
```

## 精度与EntityAttention算子实验

`precision` 只改变冻结推理副本。`float32` 保持原算子与状态；`tf32` 要求 Ampere 及以上，在每次 owner 前向以及 compile/CUDA Graph 捕获期间临时启用，结束后恢复调用方原值，避免污染其它训练/评测。当前 PyTorch 只使用 `fp32_precision`（matmul 与 cudnn conv）这一套 API，旧版本才回退 `allow_tf32`，不混用两套设置。`bfloat16`/`float16` 要求 EntityAttention 模型：非 CUDA 设备不静默执行，CUDA 能力不足或模型不支持时明确报错。native 输入、staging、输出和回读仍是 FP32；Linear/SDPA 主干走半精度，LayerNorm、最终 policy/value 头、市场关系与masked mean等显式敏感归约保持 FP32。value-only 使用同一 state 编码和同一精度，因此与 policy/value 路径一致。

`fused_entity_ops=true` 在 evaluator 私有副本上把 self-attention 的 query/key/value 权重拼成一次 QKV GEMM，把 cross-attention 的 key/value 拼成一次 KV GEMM；拼接张量不注册为 buffer，原 checkpoint 键、权重和训练状态不变。FFN 使用显式 `Linear -> GELU -> Linear` 形式；compiled 路径用 `torch._inductor.list_mode_options(mode 或 default, dynamic)` 展开 preset，再合并 `max_autotune_gemm` 与 `epilogue_fusion`，只向 `torch.compile` 传 `options` 而不传 `mode`，静态 batch 仍传 `dynamic=false`。default/native-cudagraph 不打开 Inductor 内部 cudagraph，native-cudagraph 仍由项目外部捕获。本实现没有手写 fused kernel；本机 4050 真实短测通过 fused CUDA Graph，但日志明确 SM 不足、未选中 `max_autotune_gemm`，因此 4090 D 上的编译/融合效果仍未验证。相关验证只报告数值等价与编译调用，不把未测得的融合收益写成结论，也不宣称端到端提速。超宽 eager、compiled 和 native-cudagraph 都走同一 evaluator 精度上下文。

有限验证入口：

```bash
conda run -n splendor env PYTHONPATH=src python -m pytest -q \
  tests/test_collection_precision.py tests/test_inference_modes.py tests/test_entity_attention.py
```

任务队列按 game ID 分配，worker 按额度领取；完成后立即补充，不迁移活动中的搜索树。G<A、G<W、A<W 和恢复尾段均裁剪实际启动数及活跃额度。worker 编号、任务领取顺序、物理 batch 不参与随机种子派生。每个 world 的待评估叶仍由原生 SearchJob 的 exported 标记限制为一个。

## 共享槽与复制

主进程在启动前为每个 worker 的每个槽创建三段预分配共享内存：FP32 特征、uint8 mask、FP32 融合结果。worker 在本进程中把 NativeBatch 直接指向共享输入槽，按候选桶宽度写 row-major/stride 格式并补齐零；大数组和搜索树不进 Queue。队列只发送 worker、slot、generation、rows、kind、对齐 width、轮次模型版本和完成通知。checkpoint SHA 在 worker 启动时确认一次，批中只核对轮次模型版本与桶；game/world/simulation 到行的映射保留在 worker 的 NativeBatch。

一个正常批的主机/设备数据路径：

1. 原生编码直接写共享输入，无额外 host 副本。
2. owner 在 C++ 中把共享输入复制到复用的 pinned float/mask staging。同宽桶批次的源/目标 stride 相同，按槽连续区间执行一次 `memcpy`；混宽桶（如 `48` 与 `64` 合批）或旧输入路径在 C++ 中逐行复制共有前缀并补零，不因隔离宽度而拆碎合批。布局步长按 transfer 缓存，`owner_gather_contiguous_parts`、`owner_gather_widen_parts`、`owner_gather_widen_rows` 和 `owner_gather_part_widths` 用于核对实际路径。共享内存本身不是 pinned。
3. 两个 H2D 分别传 float 与 mask 到复用设备缓冲。现有 transfer 在设备内融合 logits/value，再做一次融合 D2H。
4. owner 在 C++ 中检查每行所有输出的有限性，同时按 worker 宽度把 logits/value 写进共享结果槽；整批通过后才通知 worker。失败报告定位到 worker、slot、generation 和原请求行。结果复制与有限性检查都计入 `owner_dispatch_seconds`。

policy/value-only 分别合批。owner 一批不必等待所有 worker，满 B 立即发；请求不足时按 max_batch_wait_ms 到期发。一个微批大于剩余 B 时分段，维护行偏移与完成数，全部完成后才通知 worker。部分描述符移至待处理队列尾部，避免大批长期占先。结果写完再发通知，worker 消费完成才复用槽；generation 检查拒绝旧结果与重复结果。Queue 的锁与信号量承担进程间发布/获取同步。owner 完成 D2H 并复制结果后才释放源请求；下一次推理不会覆盖尚未分发的输出视图。

编译档位之外的宽度统一回退到 shared_candidate_width 的有界缓冲，不为每一个超档宽度无限保留 GPU staging。正式路径不按叶节点序列化 NumPy/DecisionRequest，也不使用 Manager 的高频代理。

## 故障与恢复

主进程是共享段的唯一创建者和 unlink 责任方。worker 成功退出或异常退出时关闭映射；主进程在 finally 中 join/terminate 全部子进程、关闭并 unlink 全部共享段。worker 异常写 failures/worker-*.json，包含去重的活跃游戏 seed、trace、root request、搜索现场及在途 slot/generation；owner 的输出和批量异常写 failures/owner.json，保留受影响描述符。未完成局不归档，已完成局保留。任务 ID 只预先放入全局活跃额度对应的数量，完成一局后补入下一局；提前终止时取消尚未消费消息的队列发送线程退出等待。进程退出与结果等待有有限超时及对端存活检查。`validate_run()` 将 worker/owner 故障报告与旧格式一起汇总，并按 game ID 去重。新一次 --resume 只跳过完整归档游戏，并重新创建所有进程与槽。

2026-10-05 的 OOM 暴露了上述正常异常清理的边界：owner 被 SIGKILL 时不会运行 finally，worker 可能阻塞在 Queue.put 或队列发送线程退出刷新，原先只在 replies.get 超时后检查父进程不足以防止孤儿进程。现在 worker 入口启动独立线程等待 multiprocessing 父进程 sentinel；owner 死亡时直接退出进程，不再等待没有读端的队列刷新。操作系统释放 worker 的映射和描述符，共享 resource tracker 在最后一个客户端退出后 unlink 共享段。该机制也覆盖 owner 在 worker 启动阶段就被杀死的情况；正常采集仍保留原来的结果刷新、finally 和错误现场协议。强制终止时不保证生成失败现场，已经完整提交的对局保留。回归及本机孤儿清理记录见[退出清理验证](../../artifacts/entity_attention_worker_cleanup_20261005/README.md)。

每次 generate() 调用加载本轮唯一冻结模型，结束后不再持有 worker 或共享段。AlphaZero 的 learner 接在 collect 返回之后，可使用同一 GPU。

## 统计与已验证范围

status.json 的 gpu_owner 保存请求和实际 W/A、B、微批/槽容量、共享字节数、owner CPU 秒、输入等待（含超时）、合批等待、连续/异宽 gather 分段数、gather、分发、峰值待处理行、宽度与 padding 分布、发批原因、owner CUDA 内存峰值和实际推理/编译诊断。workers 保存各 worker 的完成 game IDs、模拟数、CPU 秒、等待结果与队列背压；顶层旧统计继续报告本次 session 的 games/s、policy 样本/s、simulations/s。顶层 cpu_peak_rss_kib 是 owner 与 worker 的单进程峰值最大值，不是所有进程 RSS 之和；shared_bytes 是本协议预分配共享段容量；gpu_peak_bytes 是 PyTorch 分配峰值，不含驱动上下文。进程 CPU 秒可相加且可能超过墙钟；gather/forward/H2D/D2H 为不同主机计时口径，不能直接解释为 GPU 利用率。短窗口基准中，owner 的网络位置/批次按 owner 自己的测量秒数计算，模拟速率为各 worker 在各自测量区间的速率之和；完成局数只计窗口内增量。`common_seconds` 仅供观察区间重叠，不作为这些速率的分母。owner 与 worker 的 CPU 秒/工作量分开报告，不把不同窗口的 CPU 秒相加后除以模拟数。

既有回归覆盖共享布局逐字段一致、混合宽度与补齐、真实 GPU 输出数值一致、确定性 owner 下 N>1/value-only 搜索结果一致、W=1 与非整除/尾段配置、slot generation、worker/owner 故障清理、真实 CUDA 完整游戏 checked replay，以及极小 AlphaZero collect→CUDA learner→checkpoint→evaluation。真实 GPU 合批下只要求合理 FP32 容差；受控 owner 的策略和访问数精确一致。稳态窗口和两组完整 500 局采集已有原始结果，见 [GPU pool 报告](../reports/multiworker_gpu_zh-CN.md)。窗口收益不等于整轮收益，现有结果不支持自动替换生产默认。

## 可执行命令

有限分项统计另见 [2026-10-02 报告](../reports/pipeline_profile_zh-CN.md) 和 [`profile_speed_pipeline.py collection`](../../scripts/profile_speed_pipeline.py)。诊断包装保存真实叶宽、worker 微批宽、owner 物理档位及完成时间；开局窗口与小轮次分开报告，worker 累计等待不并入 owner 墙钟。

小规模正式采集及 checked replay：

~~~bash
conda run --no-capture-output -n splendor env PYTHONPATH=src python -m splendor.selfplay_fast generate \
  --config configs/native_search/selfplay_cuda_pool_smoke.json --output runtime/selfplay_cuda_pool_smoke
conda run -n splendor env PYTHONPATH=src python -m splendor.selfplay_fast validate \
  --input runtime/selfplay_cuda_pool_smoke --replay
~~~

极小 AlphaZero 闭环：

~~~bash
conda run --no-capture-output -n splendor env PYTHONPATH=src python -m splendor.alphazero_loop \
  --config configs/native_search/alphazero_loop_cuda_pool_smoke.json \
  --output runtime/az_native_cuda_pool_smoke
~~~

需要重新测量时可从以下预设开始。--search-workers、--total-active、--batch、--local-microbatch、--shared-slots 和 --shared-candidate-width 可直接覆盖，不用改代码。短窗口命令的 games-per-worker 只为窗口提供足够游戏，不表示必须完成这些局：

~~~bash
conda run --no-capture-output -n splendor env PYTHONPATH=src python scripts/benchmark_collect_throughput.py \
  --config configs/native_search/throughput_cuda_pool_8x500_b256.json \
  --games-per-worker 80 --warmup-seconds 2 --seconds 35 \
  --output artifacts/inference_throughput/multiworker_gpu/pool_b256.json
conda run --no-capture-output -n splendor env PYTHONPATH=src python scripts/benchmark_collect_throughput.py \
  --config configs/native_search/throughput_cuda_pool_8x500_b500.json \
  --games-per-worker 80 --warmup-seconds 2 --seconds 35 \
  --output artifacts/inference_throughput/multiworker_gpu/pool_b500.json
conda run --no-capture-output -n splendor env PYTHONPATH=src python scripts/benchmark_collect_throughput.py \
  --config configs/native_search/selfplay_cuda_baseline_500.json \
  --games-per-worker 640 --warmup-seconds 2 --seconds 35 \
  --output artifacts/inference_throughput/multiworker_gpu/single_b500.json
~~~

只有短窗口显示稳定收益时，再分别运行 selfplay_fast generate，以 selfplay_cuda_baseline_500.json 和胜出的 throughput_cuda_pool_8x500_b*.json 采集各 500 局到不同新目录。已有完整采集的配置快照和 summary 已保留到 artifacts；复测应使用新输出目录，不覆盖历史记录。

## 2026-10-03 等待与搬运改动

worker 在当前可供给槽全部提交后报告 `blocked` 及槽 generation。owner 在处理 hello/complete/done/error 后，按当前生产者和实际在途槽判断：满批、真正到 deadline、所有可供给槽到齐、生产者耗尽。结果返回会撤销对应 worker 的 blocked 状态；分段请求保留槽所有权，policy/value 分开，超出已编译上限的请求单独分组，队列保持轮转。单 worker 或不足 8 局仍完成所有对局。

同布局 gather 直接块复制；不同布局只清零候选 padding 后缀。共享容量仍明确限制为 256，超限报错，不截断候选。`configs/speed_2026-10-03/collection_optimized.json` 在原 16/32/48 档之外采用 64 档，保持 W=8/A=500/B=500、micro=64、slots=1、wait=5ms。两组各1,000局生产采集与全量checked replay已通过，主墙钟1714.56→1384.04秒；这是本机每组一次的联合改动结果，详见[完整性能专题](../reports/end_to_end_speed_optimization_zh-CN.md)。

`gpu_owner.batch_trigger_detail` 记录触发原因、行数、是否等待和等待时长，旧 `deadline` 分类不可当作真实超时。设置 `SPLENDOR_SPEED_ROW_STATS=1` 可额外聚合实际叶候选宽度、微批宽度和根对局阶段；它不写逐叶日志。

`supply_series` 以5秒间隔记录全轮剩余局数、active/blocked worker、pending rows/slots；`tail_intervals_exclusive` 的above100、11to100、9to10、2to8、last1互斥。额外汇总的last100/10/8/1区间则嵌套，不能相加。根opening/middle/late按双方合计回合<10、10–49、≥50统计，与全轮剩余局数分开。

`compile_failure_policy=fail_fast` 除后端编译错误也覆盖Dynamo缓存限额的隐式eager退化；不通过增加无限图数量掩盖。共享容量以内而编译档位外的合法宽请求仍有明确eager执行语义，统计单列，和编译失败回退区分。

## 2026-10-05 固定形状与独立双缓冲

新增`execution.batch_buckets`（默认空）与pool的`execution.pipeline_slots=2`（默认1）。固定B先将真实行补齐到最小覆盖档位；复用的pinned输入和device视图按固定行数执行，D2H及worker结果仅取真实行。`batch_padding_positions`计额外B行，既有`padding_positions`仍计候选宽度补齐单元，二者单位不同。静态CUDA预热使用与实际采集相同的native行stride。Dynamo的partial包装共享代码缓存，静态模式按`len(B) × (2 × len(C) + 1)`设置局部、有限图上限，保留fail-fast；没有关闭缓存限额或默许编译失败回退。

`compile_mode="native-cudagraph"`是项目的native执行模式：用torch.compile的default模式生成固定形状kernel，然后每个transfer按固定B捕获自己的前向及设备输出融合，直接重放固定device输入地址。H2D与真实行D2H仍在图外；与PyTorch的`reduce-overhead`路径相比，避免每批17个字段的额外D2D拷贝。图按lane/kind/C/B独立持有，不跨lane共享地址；首次捕获在测量预热中完成，捕获异常直接失败，超C档位仍走原有eager路径。该模式要求native CUDA、native批接口、静态B和reused transport。`inference.native_graph_captures/replays`区分实际捕获和重放，编译调用数不代表重放次数。

owner双缓冲为每个lane、kind、候选档位持有独立的pinned输入、device输入和pinned输出。当前前向执行时，owner可gather下一批；完成并分发当前结果后才启动下一次前向，始终只有一个模型前向在途。拆分请求分别记录已预留行和已完成行，所有分段结果归还后才通知worker。异常时先等待在途拷贝，再执行原有进程/共享段清理。

`shared_slots`是每个CPU worker能提交的共享请求槽，与owner缓冲数量独立。只增加owner缓冲可能让B500请求的12行后缀成为独立小批；不能从减少GPU event等待直接断言更快。`batches_prepared_while_inflight`和`overlapped_gather_seconds`记录在句柄尚未finish时准备的批次和gather主机时间，表示重叠机会，不等于测得的GPU时间或净节省。

有限GPU数值、启动数量、完整短对局和S1024/N1窗口结论见[新模型执行性能报告](../reports/entity_attention_execution_speed_zh-CN.md)。基准CLI支持`--batch-buckets 256,512 --compile-mode reduce-overhead --slots 2`；这些是试验开关，不能直接修改已有run的冻结配置后resume。
