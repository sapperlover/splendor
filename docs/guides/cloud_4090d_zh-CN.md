# 云端 4090 D 执行配置

适用机器为 RTX 4090 D 24 GiB、16 vCPU、60 GiB RAM 的整卡实例。执行预设基于 2026-11-27 的测速审计。下文的规模与容量建议标明了实测范围。[原始实验报告及数据索引](../../artifacts/cloud_4090d_speed_ablation_20261127/README.md)

## 自迭代

新建自迭代的轮末评测默认两组各 2,000 pair。Greedy 使用 GPU eager W14 和 A4000，双方 FPU S128N1 使用已测的搜索配置 A4000。下表为原 λ161924 分支的已冻结执行参数。 [256×4 新分支命令](value_outcome_zh-CN.md#2564-两轮采集对照)

| 阶段 | 执行设置 |
| --- | --- |
| 每轮采集 10,000 局 | W12、2,000 活跃局、B500、local microbatch 128、等批 5 ms、FP32/native-cudagraph。推理流水线和共享请求各 2 槽，batch 桶 `[64,128,256,500]`、候选桶 `[16,32,48,64]` |
| λ 标签、训练与验证 | 校验和 λ 打标 8 worker、解码 12 loader、训练 4 worker。训练缓存及跨轮保留上限各 16 GiB，轮内验证 batch 2,048，独立六轮留出 batch 512 |
| 每轮 greedy | CPU12、零搜索、1,000 pair |
| 每轮搜索 | 配置 A 为 W12、2,000 活跃局、B500、local microbatch 128、等批 1 ms、FP32/native-cudagraph，候选桶 `[32,48,64]`。1,000 pair 对原 R37，双方 FPU 0.3、`c_puct=1.0`、S128N1，每方总 128 |

采样与算法沿用 λ=0.8、历史 policy 比例 1.0，从第四轮起每轮 4,000 步、学习率 2e-5。采集预算为 75% S128N1（总 128）和 25% S256N4（总 1,024）。单卡编译阶段默认复用 `runtime/torchinductor_cache`，Inductor 编译线程数为 4。[λ 分支配置](../../configs/entity_attention_v1/lambda161924_fpu_p60k_iteration_20261124.json)

现行在线启动器会冻结到 `source_cloud_4090d_20261130`。先用 `--check` 核对恢复，再按在线指南启动。已准备的采集和评测按轮内冻结配置完成，训练解码进程数可用 `--loader-workers` 覆盖。[在线命令与恢复](value_outcome_zh-CN.md#λ161924-与-fpu-的-60k-分支)

## 独立评测

| Pair 数 | 局数 | 活跃局上限起点 | GPU greedy | S128N1 | `--summary-every` |
| --- | ---: | ---: | --- | --- | ---: |
| 1,000 | 2,000 | 2,000 | eager W14 | compiled W12 | 200 |
| 2,000 | 4,000 | 4,000 | eager W14 | compiled W12 | 200 |
| 4,000 | 8,000 | 4,000 | eager W14 | compiled W12 | 500 |
| 10,000 | 20,000 | 4,000 | eager W14 | compiled W12 | 1,000 |

GPU preset 沿用 B500、local microbatch 128、等批 1 ms、候选桶 `[32,48,64]`。GPU greedy 使用空的 `batch_buckets`，省略 `compile_mode`。纯 greedy 通用预设为 CPU8。表中活跃局上限适用于独立整卡评测。两组 4,000 pair 实测支持从 2,000 升到 4,000 活跃局，分别为 Greedy **1.57×**、S128N1 扣除首次编译统计后约 **1.18×**。对更大面板，可在相同编译缓存状态下对照 4,000 与 8,000 活跃局。配置值为上限，实际取该值和剩余局数的较小值。S1024N1 为每方总 1,024，吞吐按该预算另测。[批次、等待和编译数据](../reports/256x4_vs_lambda_20261201_zh-CN.md#整卡活跃局上限对照)

预设 JSON 的 `execution.total_active_games` 默认为 2,000。独立面板从预设复制完整 JSON，设置 `pairs`、双方模型与种子，按表显式填写活跃局上限，将汇总间隔传给 `scripts/run_recorded_evaluation.py`。默认单次运行整组。恢复使用原 JSON、输出路径和相邻 `.games`，加 `--resume`。若人为分片，开局种子区间应互斥，复用单面板的策略种子序列时，每片 `policy_seed_base` 加其首个 pair 下标的两倍。合并全部 pair 后重算区间。

- [CPU8 greedy](../../configs/entity_attention_v1/evaluation_greedy_r43.json)
- [GPU eager greedy](../../configs/entity_attention_v1/evaluation_greedy_cloud_eager_r43.json)
- [双方 FPU S128N1 搜索](../../configs/entity_attention_v1/evaluation_online_search_a_fpu_r37.json)
- [S1024N1 搜索](../../configs/entity_attention_v1/evaluation_search_a_r43.json)
- [记录式评测命令](evaluation_zh-CN.md#评测协议与种子)

## 离线重训

| 池 | Train／Validation | 训练缓存 MiB | 独立验证缓存 MiB |
| --- | ---: | ---: | ---: |
| [60k 归档搜索 λ](../../configs/entity_attention_v1/offline_cloud_4090d_60k_scalar_lambda.json) | 53,980／6,020 | 10,240 | 6,144 |
| [104k R37 权重起点](../../configs/entity_attention_v1/offline_cloud_4090d_104k_r37_lr2e5.json) | 93,537／10,463 | 18,432 | 10,240 |

两组均使用 4 worker 共享只读供数、12 loader、验证 batch 2,048、`compile_training=false`。训练缓存按对应池的压缩容量核算，验证缓存按 3,000 局实测外推至完整留出后留余量。重训使用新输出目录，104k 开训前需恢复已外置的 Train 局。[离线命令与容量说明](offline_execution_zh-CN.md)

## 256×4 最新 100k 离线目标

入口为 [`prepare_256x4_cloud_latest100k_20261130.py`](../../scripts/prepare_256x4_cloud_latest100k_20261130.py)、[`run_256x4_cloud_latest100k_20261130.py`](../../scripts/run_256x4_cloud_latest100k_20261130.py) 和 [`offline_256x4_cloud_latest100k_20261130.json`](../../configs/entity_attention_v1/offline_256x4_cloud_latest100k_20261130.json)，复用既有 [`model_relations_256x4.json`](../../configs/entity_attention_v1/model_relations_256x4.json)。准备阶段曾记录独立发布目录 `/home/u2023212739/splendor-releases/20261130-83a294a-large256`，2026-12-01 已在 `~/splendor-lambda-online` 核对运行产物。训练配方为从零 AdamW、lr `1e-4`、batch 256、12 次 value 曝光、4 worker，value 目标为归档搜索 `scalar_lambda=0.8`。

实际池已冻结。源为 `/home/lc/下载/splendor/runs/lambda161924_fpu_p60k_iteration_20261124` 的 `round-002…011`，覆盖 0 基 `95–104`／绝对 `96–105`，共 100,000 局。`011` 已完成采集/索引，轮末搜索未完成。`007` 缺 summary，由已提交 state 及一致的 snapshot/index 验证。manifest SHA256 为 `3b9acf5013a069b5c806e5b147ed113fb1ebd56c4246b3999c9049bfdc6717fd`。训练缓存 **16,384 MiB**、验证缓存 **3,072 MiB**，总和 **19,456 MiB**，精确需求分别为 15,191／1,694 MiB。正式 `plan.json` 的 `steps_target=337990`，Train 89,941 局／7,210,439 positions，Validation 10,059 局／805,956 positions，计划 20 个训练后验证节点。2026-12-01 在云端 `~/splendor-lambda-online` 已核实 λ 标签及 190,000 步 checkpoint。[现有完整留出选点与对战命令](../reports/256x4_vs_lambda_20261201_zh-CN.md)

当前云端 0.1 卡环境可见 **2304 MiB GPU 显存／6 GiB 主机 RAM**，**6 GiB 低于 16,384 MiB 训练共享缓存**，只用于准备、复核和有限 smoke。有限验证已确认 20 个真实样本 λ、本机模型/FPU **27 项**、云端回归 **59 项**、云端 CUDA batch2 峰值 **23.4 MiB** 和云端 native CPU S8N1 smoke 通过。旧 104k manifest／R43 缺失只影响对应旧预设，不影响本 100k 池或计划。

池准备与复核从仓库根执行；默认把池写到 `runtime/entity_attention_256x4_cloud_latest100k_20261130/pool`。`preflight` 只做来源和样本检查，`prepare` 执行 CPU census 并发布池，`check` 复核已存在的 manifest、来源、容量和样本：

```bash
conda run -n splendor env PYTHONPATH=src python scripts/prepare_256x4_cloud_latest100k_20261130.py preflight
conda run -n splendor env PYTHONPATH=src python scripts/prepare_256x4_cloud_latest100k_20261130.py prepare
conda run -n splendor env PYTHONPATH=src python scripts/prepare_256x4_cloud_latest100k_20261130.py check
```

训练启动器默认进入 `status`，只读取现状，不训练。`prepare` 只冻结训练计划，`targets` 可单独生成归档搜索 λ 标签，`train` 才启动训练，`select` 在完整留出上用 KL＋MSE 最小值选点。下面 `status`／`prepare` 可在当前环境核对：

```bash
conda run -n splendor env PYTHONPATH=src python scripts/run_256x4_cloud_latest100k_20261130.py status
conda run -n splendor env PYTHONPATH=src python scripts/run_256x4_cloud_latest100k_20261130.py prepare
```

`targets`、`train`、`select` 属后续整机流程，正式训练只在足够主机内存的环境执行 `train`：

```bash
conda run -n splendor env PYTHONPATH=src python scripts/run_256x4_cloud_latest100k_20261130.py targets
conda run -n splendor env PYTHONPATH=src python scripts/run_256x4_cloud_latest100k_20261130.py train
conda run -n splendor env PYTHONPATH=src python scripts/run_256x4_cloud_latest100k_20261130.py select
```

`train` 中断后恢复时重跑完全相同的命令，`prepare` 遇到一致池会复用，`check` 只做复核。主要产物为 `runtime/entity_attention_256x4_cloud_latest100k_20261130/pool/pool_identity.json` 和 `runs/entity_attention_256x4_cloud_latest100k_20261130/plan.json`。完整预算结束后，`train` 发布 `final.pt`，`select` 写出 `selection.json`。

搜索评测使用 [`evaluation_256x4_cloud_latest100k_fpu.json`](../../configs/entity_attention_v1/evaluation_256x4_cloud_latest100k_fpu.json)：双方 `fpu_reduction=0.3`、`c_puct=1.0`，1,000 pair，S128N1（每方总 128），目标 checkpoint 默认指向 `runs/entity_attention_256x4_cloud_latest100k_20261130/checkpoints/final.pt`，对手为原 R37。

## 实测边界

- 2,000 局采集中，新版 W12／W14 为 **276.67／310.97 秒**。旧版与新版的编译耗时和试验顺序不同，现有对照无法分离 worker 补齐和 `_gather` 各自的收益。[采集数据](../../artifacts/cloud_4090d_speed_ablation_20261127/selfplay_ablation.json)
- 1,000 pair 的 GPU greedy eager W14 为 **40.36 秒**，记录中与 CPU8 的 2,000 局终态摘要一致。新版搜索 W12 为 **168.01 秒**，对照 172.22 秒的旧版同时改变了代码与汇总频率。逐局记录未保留，搜索现有证据为汇总一致性。[评测数据](../../artifacts/cloud_4090d_speed_ablation_20261127/evaluation_ablation.json)
- 保留并行 λ、共享供数、跨轮缓存、state-only value 和单次同步批量标量回读；已回退在同版微基准中多耗时约 3.5% 的逐张量 `pin_memory()`。训练编译在测速环境失败，整轮约 25 分钟仍是阶段估算。[训练与验证数据](../../artifacts/cloud_4090d_speed_ablation_20261127/training_validation_ablation.json)
