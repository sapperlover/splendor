# 离线训练执行默认配置

2026-12-14，使用已有归档搜索 λ 配置生成[256×4 双网络、结构化 Policy、颜色 V2 和 Value Token 对照](attention_variants_zh-CN.md)，保留原池的容量设置。双网络可在训练完成后按完整留出分别选取两个分支。

2026-11-24存储更新：[旧104k训练部分与近期普通模型／冷日志已外置](../../artifacts/repository_archive_20261124/README.md)。旧104k的93537个Train需从本批恢复后才能复训／续跑，10463个validation继续在本机。MC／λ的完整验证节点、最优点及恢复点保留；未完成MC和旧104k低学习率主日志保留。近期60k和最新λ在线输入不受影响。本页参数与命令不变，运行前先满足数据恢复条件。

2026-10-27执行结果更新：采用本页优化发布的104k仅policy、双辅助及44k仅value均已完成训练、选点和原两组评测，后续policy＋得分、无辅助也已完成；见[完成汇总](../reports/auxiliary_offline_results_20261027_zh-CN.md)。下文“本次未启动”指2026-10-24发布时点，恢复命令不变。

2026-10-25存储更新：[原80000局池及四组已完成辅助实验的普通checkpoint／逐步日志已外置](../../artifacts/repository_archive_20261025/README.md)。原80k池的离线训练／全量复核需先恢复NPZ；旧普通节点／曲线复核需恢复对应模型／日志，续写前恢复为真实文件。R21–R37的104k池及当前在线初始64k／新采集数据、关键模型保持本机；本页训练执行默认不变。

2026-10-24按用户要求，新建离线训练统一采用以下默认行为。它们改变供数、传输和统计实现，不改变目标、样本顺序或优化器设置。

| 项目 | 默认行为 |
| --- | --- |
| 会话统计 | 流式累计步数、位置数、loss总和及首尾值；不在内存保留全部step字典 |
| CPU供数与并行预热 | `training_workers=4` 常驻预取，支持独立 `loader_workers`（大池默认自动用至多 12 核并发解码 `memfd`，归档搜索 λ 标签亦并行生成），共享只读压缩训练池 |
| 传输与同步 | 多张量先写入单块 pinned host buffer，再以 `non_blocking=True` 一次性 H2D，GPU 端按 view 切分（未回退逐张量 `pin_memory()`）；CPU `EncodedDecisionBatch` 的候选非空校验在 NumPy 完成；value 样本只 collate 状态、目标与权重，不再经 Pipe 传输候选字段；单步有限性检查、梯度范数与标量回读合并为单次 GPU→CPU 同步；可选执行开关 `compile_training` 启用 CUDA `torch.compile` 训练图 |
| 训练与验证缓存 | 训练池按各实验大小配置（**18GiB不是通用默认值**）；`offline_objectives` / `offline_outcome` 系列通用默认独立验证缓存 `validation_cache_mib=2048`（仅覆盖 ≤2,500 局小留出集；60k／104k 整卡重训须按完整留出调高至 `6144`/`10240 MiB` 避免重复冷解压），全量验证在 GPU 端累计后单次同步回读，恢复允许调整 `validation_batch_size` |

以上worker默认覆盖当前源码的`offline_train`、`offline_objectives`、`offline_scratch`、`offline_mixed_budget`、`offline_early_stopping`、`offline_finetune`、`offline_continuation`。支持普通共享batch、高预算policy／全预算value分离batch、PSW、旧终局辅助和continuation辅助。`training_workers=0`显式选择原串行供数，适合小型工程验证；不自动降级。流式统计与已接入的传输优化是公共训练器内建行为，无需再设开关。

当前工作区训练在解码或预取 worker 异常退出时会报告阶段与 PID，并回收进程及共享映射。恢复沿用该实验的 checkpoint 和启动入口。已冻结的历史发布以各自源码为准。

## 256×4 颜色 token 对照

[启动器](../../scripts/run_256x4_color_ablation_20261211.py) 使用 `p60k_forever` 的 R32–R41 共 100,000 局，保留原有整局 train/validation 划分。三组均从随机权重和全新 AdamW 开始，依次使用原 relations、颜色 token 加旧价值头、颜色 token 加全实体价值头。R31 final 是三组共同的评测基准。

训练复用此前 100k 的高预算 policy、全预算 value、归档搜索 λ=0.8 和学习率 `1e-4` 配方，每组固定 200,000 步，batch 256，4 个只读共享预取 worker。三个组共用缓存容量核算和同一份归档 λ 标签。每 10,000 步跑完整留出，按 policy KL 加终局 MSE 选 best。每组随即用 best 对 R31 各跑 10,000 pair 的 greedy 和双方 FPU S128N1，每方每世界 128 次、1 个世界、总 128 次。各组沿用同一开局种子，pair 内交换先后手。

```bash
conda run --no-capture-output -n splendor env PYTHONPATH=src python -u \
  scripts/run_256x4_color_ablation_20261211.py
```

使用同一 Git 发布和命令续跑。默认输出在 `runs/color_ablation_r32_r41_20261211/`，各组 `progress.json`、`selection.json` 和 `evaluation/` 分别记录进度、best 和配对结果。可用 `--prepare-only` 在 CPU 先冻结池和标签。

## 可选训练编译

最新 100k 的原训练入口与同池比较入口支持 `--compile-training`，启用现有 CUDA `torch.compile` 联合前向路径。直接调用 `splendor.offline_outcome` 时可在 JSON 设 `compile_training=true`。恢复可切换该执行参数，继续使用原 checkpoint、AdamW 和抽样 RNG。默认 eager。编译默认用 4 个 Inductor 线程及 `runtime/torchinductor_cache`，可用环境变量覆盖。云端通过 `splendor` Conda 环境运行，应使用支持 C++20 的编译器。

旧 60k 池短测仅提供热态提速信号，首次编译成本与同池留出等价性需分别对照。正式比较时应在相同阶段使用相同编译设置。

## 离线训练分段计时

最新 100k 启动器和 `python -m splendor.offline_outcome` 的训练入口支持 `--profile-steps`。默认关闭。开启后，先跳过本次启动或续训的 `--profile-warmup-steps` 步（默认 20），再记录指定数量的更新。下面的命令会实际续训至多 80 步并保存 checkpoint。

```bash
conda run --no-capture-output -n splendor env PYTHONPATH=src python \
  scripts/run_256x4_cloud_latest100k_20261130.py train \
  --max-steps-this-session 80 --profile-warmup-steps 30 --profile-steps 50
```

最后一个采样步完成后即写出 `<output>/training_profiles/<session>.json`，包含采样步号、各段中位数、均值以及逐步原始时长。如果会话在采满前正常结束，则写出已采到的部分。CPU 端将预取结果等待与下一批抽样提交分开，另记录合批、输入和标签打包与传输、前向、loss 与有限性检查、反向、梯度裁剪、标量回读和 AdamW。标量回读的主机时间可能包含等待前序 GPU 工作。CUDA 模式记录同一 stream 上阶段边界之间的间隔，其中可能含主机等待和发射间隙。这两列反映不同时间线，不能相加。

采样窗口内的事件创建与提交会带来一些开销。每阶段记录 CUDA Event，汇总时只等最后一个采样事件，不逐段强制同步。正式测速可用同一 checkpoint 和同一抽样顺序做关闭计时的热态对照。计时参数不参与 checkpoint 或训练数据身份。

## 缓存和恢复

4 worker路径先完整预热压缩训练数据和所需辅助标签，写入一个Linux memfd；worker只读映射同一份数组，不各建一份大缓存。所选容量必须容纳**整个压缩训练池、标签及64字节对齐开销**；不足时明确报错并回收进程。它是固定训练池，不是自动淘汰的LRU。验证使用独立验证缓存（通用默认2048MiB；本次4090D配置见下节），避免驱逐训练数据。

缓存不是整个进程树的内存上限。容量选择应结合预热记录中的`arena_bytes`、batch与worker私有内存以及系统可用内存。RSS会重复计入共享映射，应结合PSS观察。本次104k双辅助和44k仅value组均设18GiB；双辅助共享区的保守上界约16.76GiB，44k组在此更保守上界内。此为原完整policy池实测加新增标签／对齐的容量核算，未重新预热两份完整池。

主进程保持原抽样顺序，checkpoint仅提交已消费batch的采样RNG；中断时未消费的预取丢弃，恢复重算。`training_workers`是执行参数，不进入训练身份；现有目标训练器保留旧数据／checkpoint digest，旧`offline_train`也允许省略该字段的历史配置恢复。实际执行worker与缓存记录在会话source或运行记录中。

`offline_objectives` 和 `offline_outcome` 在收尾时从已保存的步级 checkpoint 复制到临时文件，同步文件后原子发布 `final.pt`，同步 checkpoint 目录后再记录完成。Outcome 已记录完成但最终副本缺失或损坏时，会用通过现有身份校验的终点 checkpoint 和留出验证记录重新发布。

共享回传为每个训练 worker 分配两个可复用的结果槽。训练器在获取下一批前消费当前批；诊断若要跨批保存结果，需在当前批内复制数组。关闭预取器后，仍由 NumPy 视图引用的映射随最后一个视图释放。可设置 `SPLENDOR_LEGACY_OUTPUT_JOB=1` 切回 Pipe 回传做对照，并用 `SPLENDOR_LEGACY_PREFETCH_JOB=1` 单独切换任务提交方式。

## 冻结发布与当前队列

工作区默认不会覆盖已冻结的历史执行源码。新建实验应从当前代码发布，并核对实际配置／源码中的默认；历史实验按自己的冻结版本解释。

本次已分别更新当前队列后两组的执行发布、实际配置和启动脚本，原计划、种子、模型初始化、AdamW、整局split、辅助权重、验证／早停和评测面板保持；原冻结发布作为历史原件保留。当前policy组继续使用上一次已验证的优化发布，后两组采用本次发布。[发布、原始验证与边界](../../artifacts/offline_training_defaults_20261024/README.md)。

本次未启动正式训练。仓库根目录手动恢复原串行链：

```bash
bash scripts/run_attention128_auxiliary_queue_20261024.sh
```

只运行后两组某一组的完整流程，可分别使用：

```bash
bash scripts/run_attention128_both104k_20261024.sh
bash scripts/run_attention128_value44k_20261024.sh
```

单组入口可用`prepare`核对冻结计划及实际发布，不开始训练。总队列仍在前一组训练、选点、greedy1000pair和搜索A500pair全部成功后交接；失败／中断停止。

2026-11-20新增[标量MC／归档搜索λ离线对照](value_outcome_zh-CN.md)：`offline_outcome`复用上述4 worker、流式累计和state-only传输；近期60k池全量核算共享区含对齐上界8.80GiB，容量10GiB。归档搜索λ标签与缺失mask只生成一次，由父进程另行只读映射，不写入或复制worker共享池；无需教师推理。WDL路径暂时搁置。正式训练未启动，命令与恢复边界见专题。

## 云端4090D整卡离线重训

2026-11-30新增两份独立执行配置，分别克隆现有60k标量λ与104k R37低学习率基准：

| 实验 | 新配置 | 训练缓存 | 验证缓存 | 实际整局留出 |
| --- | --- | ---: | ---: | ---: |
| 60k归档搜索标量λ | [offline_cloud_4090d_60k_scalar_lambda.json](../../configs/entity_attention_v1/offline_cloud_4090d_60k_scalar_lambda.json) | 10240MiB | 6144MiB | 6020局／481516位置 |
| 104k R37 lr2e-5 | [offline_cloud_4090d_104k_r37_lr2e5.json](../../configs/entity_attention_v1/offline_cloud_4090d_104k_r37_lr2e5.json) | 18432MiB | 10240MiB | 10463局／835367位置 |

两份配置只相对各自基准设置`training_workers=4`、`loader_workers=12`、`compile_training=false`、`learner.validation_batch_size=2048`，并加入上述`validation_cache_mib`；`cache_mib`沿用10240／18432MiB。数据清单与SHA、整局split、种子、模型结构、初始化、学习率、优化器、目标／辅助权重、抽样协议、验证节点和早停等算法或输入身份字段保持基准原值。60k仍从随机初始化和新AdamW开始；104k仍仅加载R37权重并使用全新AdamW／离线RNG，本段从step0计数。

`validation_cache_mib` 按 3,000 局／240,521 位置实测占用的 2,175.1 MiB 外推到完整留出，并预留余量。首次重训记录完整留出占用、冷缓存加载耗时与重复验证的 miss 数，据此调整验证缓存。

104k训练前必须先按[归档恢复说明](../../artifacts/repository_archive_20261124/README.md#恢复)恢复已外置的93537个Train NPZ；10463个validation仍在本机。未恢复时冻结清单的大小／mtime身份检查会明确失败。

60k使用真实`offline_outcome`模块入口。从仓库根目录执行，新输出目录与旧实验分离：

```bash
cd /home/lc/下载/splendor
conda run --no-capture-output -n splendor env \
  PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -u -m splendor.offline_outcome \
  --config configs/entity_attention_v1/offline_cloud_4090d_60k_scalar_lambda.json \
  --output runs/offline_cloud_4090d_60k_scalar_lambda_20261130
```

该入口解析为`OutcomeOfflineConfig`；首次运行会先生成归档搜索λ标签再训练，不启动棋力评测。`--prepare-only`只冻结计划，`--generate-targets-only`只生成标签，完成后另用同一配置和输出目录加`--select-only`执行选点。中断恢复使用完全相同的命令、配置与输出目录，继续该输出的checkpoint、AdamW、抽样／Torch RNG及已冻结标签。

104k使用专题内的直接训练入口。从仓库根目录执行：

```bash
cd /home/lc/下载/splendor
conda run --no-capture-output -n splendor env \
  PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -u artifacts/entity_attention_r37_104k_offline_lr_20261027/train.py \
  --config configs/entity_attention_v1/offline_cloud_4090d_104k_r37_lr2e5.json \
  --output runs/offline_cloud_4090d_104k_r37_lr2e5_20261130
```

该入口解析为专题`R37OfflineConfig`，直接复用公共训练器的供数、5%完整留出、早停和恢复；不经过历史`run.py`监督器，不自动跑评测。完成后另用同一配置和输出目录加`--select-only`选点，`--prepare-only`只准备。恢复同样使用相同命令、配置与输出目录，延续该实验自己的checkpoint、AdamW和RNG；更换输出目录会形成另一个执行身份。

这两组容量由对应的整卡重训预设提供。历史启动器继续使用各自的冻结配置，通用 `validation_cache_mib` 默认值为 2,048 MiB。
