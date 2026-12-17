# 归档搜索根价值与 λ-return 训练

2026-11-24存储更新：[MC／λ普通模型及已完成λ主日志已归档](../../artifacts/repository_archive_20261124/README.md)。74个5000步普通保存点和λ的逐步主日志使用前需恢复；λ161924、MC70842、全部完整验证节点、近期60k、标签及最新λ在线输入保持本机。MC未完成，主日志和172044步恢复点仍在原位。旧104k池的Train已外置，与本页近期60k没有交集。

## 在线混合预算自迭代

在 `splendor.random_budget_iteration` 的配置中设置 `outcome_lambda: 0.8`，启用标量 λ 训练。每一轮先用冻结教师完成采集，再为进入活动回放的 Train 整局从其原始 V3 搜索 W/N 计算标签和掩码。计算规则与下文离线实验相同。高预算访问分布继续监督 policy，低预算局面也参与 value 抽样。留出指标使用真实终局，下轮教师取本轮 final。

每个采集来源保存一份不可变标签。首轮从保留的历史局各自的原搜索记录生成标签，之后仅为新进池的局生成，历史局随回放淘汰退出抽样。带 FPU 的新局按采集时记录的 W/N 计算。另一个训练 checkpoint 也可以作为新分支起点，配置需提供原始 V3 数据及无辅助头的标量 `entity_attention_v1`、`entity_attention_v2` 或 `entity_attention_dual_v1`。省略 `outcome_lambda` 或设为 `null` 使用终局 MC。新模型的拆分与续训见[256×4 模型变体](attention_variants_zh-CN.md)。

- `lambda_targets/<来源>/manifest.json` 记录教师 SHA、采集搜索配置、训练局索引和两个 `.npy` 的 SHA。原局档案是标签来源，旧 V3 省略的 `fpu_reduction` 按关闭解释。
- `rounds/round-NNN/lambda_targets.json` 固定活动 Train 池和标签文件，记录整体及各来源覆盖率。训练 checkpoint 绑定该清单摘要，恢复时核对并复用原标签。逐步 `lambda_train_mse` 是实际 value 训练目标误差，`value_loss` 仍记录真实终局误差。

### 256×4 两轮采集对照

四组共用 101,397 步的 256×4 checkpoint 及其 AdamW／采样 RNG，起点也是两轮的固定评测对手。历史为 λ 在线最后三个完成采集的 `round-009…011`（0 基数据轮 102–104），共 30,000 局。回放容量 30,000 局，每轮淘汰最老的 10,000 局。每轮采集 10,000 局后更新 4,000 步，沿用 `lr=2e-5`、λ=0.8、policy/value 各 B256、4 个训练 worker、12 个解码 worker，以及近期的固定六轮留出。

高预算组第二轮的 2,000 步和 4,000 步节点可用 `scripts/run_256x4_high_r2_2000_vs_4000_8000pair_20261203.py` 直接对战。GPU greedy 和 FPU S128N1 各 8,000 pair，使用共同新开局种子，活跃局上限为 4,000。

| 启动脚本 | 75% 低预算 | 25% 高预算 | FP/PTP |
| --- | --- | --- | --- |
| `run_256x4_online_baseline_20261202.py` | S128N1，总 128 | S256N4，总 1,024 | 关闭 |
| `run_256x4_online_fp_ptp_20261202.py` | S128N1，总 128 | S256N4，总 1,024 | 高预算 `k=1.0`，裁剪开启 |
| `run_256x4_online_low_s256n1_20261202.py` | S256N1，总 256 | S256N4，总 1,024 | 关闭 |
| `run_256x4_online_high_s1024n4_20261202.py` | S128N1，总 128 | S1024N4，总 4,096 | 关闭 |

从云端现有仓库根执行。四条命令各完整运行两轮，重跑同一条会恢复该组。附加 `--dry-run` 打印配置，附加 `--check` 核对冻结输入，两者都不启动采集或训练。另一份现有源码可通过 `--data-root` 引用有完整输入的仓库。

```bash
conda run --no-capture-output -n splendor python scripts/run_256x4_online_baseline_20261202.py
conda run --no-capture-output -n splendor python scripts/run_256x4_online_fp_ptp_20261202.py
conda run --no-capture-output -n splendor python scripts/run_256x4_online_low_s256n1_20261202.py
conda run --no-capture-output -n splendor python scripts/run_256x4_online_high_s1024n4_20261202.py
```

每轮先跑 GPU eager W14 零搜索 Greedy，再跑双方 `fpu_reduction=0.3`、`c_puct=1.0` 的 S128N1（每方总 128），每组 2,000 pair／4,000 局，两个面板均为 4,000 活跃局上限。四组和两轮共用开局种子 61700000–61701999。训练结果与评测放在本仓库的 `runs/entity_attention_256x4_online_*_p30k_20261202/`。单卡上的四组依次执行。

新版基线首轮可从原 60k 基线 `runs/entity_attention_256x4_online_baseline_20261202/rounds/round-000/selfplay/` 接手采集。启动时核对首轮采集指纹，复制已提交的完整对局和对应重试记录到新目录，再补齐缺局。首轮保留原采集 ID，第二轮使用 30k 分支自己的 ID。训练从共同起点按 30k 回放池开始。原 60k 基线若仍在占用同一张卡，可停下该进程后再运行新版命令。

### 256×4 在线 60k 长跑

`scripts/run_256x4_online_p60k_forever_20261203.py` 从离线 101,397 步最佳 checkpoint 启动，继承小模型已完成采集的 R07–R12 共 6 万局。启动时冻结历史快照身份和路径清单，之后每轮 FIFO 换入 1 万局。采集继续使用 75% S128N1（总 128）和 25% S256N4（总 1,024），开启 FPU 0.3、关闭 FP/PTP。每轮更新 3,000 步，保留原固定留出及池内验证节点。

采集启动配置为 B768，batch 桶 `[64,128,256,500,768]`。重启时该设置用于尚未冻结采集配置的轮次。已准备的轮次继续用各自冻结的批量，轮末棋力面板沿用原 B500 配置。

第 6、12、18 等轮的 final 各和固定离线起点跑 10,000 pair GPU greedy 及 10,000 pair FPU S128N1，面板活跃局上限为 4,000。同一开局种子库用于纵向对比。常规轮次完成后直接采集下一轮。默认持续运行，同一命令和输出目录可恢复。可用 `--check` 检查冻结输入，或者用 `--rounds` 指定绝对完成轮数。

### 后续 256×4 自迭代实验的 R42 分支起点

后续这一系列实验使用 **R42 开始前**的状态。原长跑的 R42 是第一轮用 S1024N1（总 1,024）采集的轮次，因此取 R41 的 final（`round-040/checkpoints/final.pt`）、AdamW、采样 RNG 和 R36–R41 的 60,000 局快照。新分支首轮仍对应原 R42 的数据轮 146，高预算沿用切换前的 S256N4（总 1,024），低预算沿用 S128N1（总 128），采集 B768。

λ=0.6 分支从上述边界开始独立续跑，已有归档按新 λ 生成标签。每轮采集 10,000 局、更新 3,000 步，沿用 R42 的固定留出起始面板、FPU 0.3 和关闭 FP/PTP 的设置。每完成 6 个分支新轮，对原离线标尺做 GPU greedy 和双方 FPU S128N1 各 10,000 pair，活跃局上限均为 4,000。

```bash
conda run --no-capture-output -n splendor python scripts/run_256x4_online_r42_lambda06_20261207.py
```

同命令从 `runs/entity_attention_256x4_online_r42_lambda06_20261207/` 恢复。`--rounds` 限制分支累计轮数，`--check` 只检查输入。

### λ161924 与 FPU 的 60k 分支

启动器使用 [固定配置](../../configs/entity_attention_v1/lambda161924_fpu_p60k_iteration_20261124.json)，从 161924 步继承模型、AdamW 和 RNG。初始历史为近期 60k 局，每轮采 10k、回放容量 60k、学习率 `2e-5`、`historical_policy_fraction=1.0`。采集使用 `r=0.3, c_puct=1.0`、75% S128N1（总 128）、25% S256N4（总 1024）。

前三轮各训练 10,000 步，第 3 轮已完成原 S1024N1（各总 1024）500 pair 面板。从第 4 轮起每轮训练 **4,000 步**，并在 4,000 步做轮末留出。每轮对原 R37 先跑零搜索 greedy **1,000 pair**，再跑配置 A 的 **1,000 pair S128N1**（各总 128），双方均用 FPU `r=0.3, c_puct=1.0`。旧高预算面板在第 3 轮结束。

云端采集采用 W12、2,000 活跃局、B500、5 ms 合批等待、B 桶 `[64,128,256,500]`、候选桶 `[16,32,48,64]`。worker 将叶宽补齐到最小候选桶后写 shm，同宽槽段连续复制，混宽批中的窄槽段扩宽。轮末 greedy 用 CPU12，搜索用云端配置 A（W12、2,000 活跃局、B500、1 ms 等待）。轮内验证批大小为 `2048`，独立六轮留出保持自己的 batch 512。启动器默认用 4 个 Inductor 编译线程及 `runtime/torchinductor_cache`，显式环境变量可覆盖。[云端整卡配置](cloud_4090d_zh-CN.md)

`search_workers`、`max_batch_size`、`batch_buckets` 和 `pipeline_slots` 属于采集执行参数，不进入算法身份；同一输出目录恢复时，已准备的采集和评测保持各自冻结配置，尚未准备的阶段读取新配置。训练 worker 数、预热解码 worker 数（`--loader-workers`）、校验 worker 数、验证批大小、greedy／搜索评测执行参数和轮间缓存限额同样属于执行参数，不改变算法身份。可用 `--check` 只读核对当前 source 与已有 run 的轮计划；它不会采集、训练或改写 checkpoint。

从仓库根目录执行。更新 C++ 后先重编 native 扩展，构建依赖见 `pyproject.toml`。`--prepare` 冻结源码、扩展、牌池和配置，`--check` 只读核验恢复配置。省略 `--rounds` 持续执行，或用 `--rounds` 指定已提交轮数的绝对上限。

```bash
conda run -n splendor env PYTHONPATH=src python setup.py build_ext --inplace
conda run --no-capture-output -n splendor env PYTHONPATH=src python scripts/run_lambda_online_iteration_20261124.py --prepare
conda run --no-capture-output -n splendor env PYTHONPATH=src python scripts/run_lambda_online_iteration_20261124.py --check
conda run --no-capture-output -n splendor env PYTHONPATH=src python scripts/run_lambda_online_iteration_20261124.py
```

当前启动器发布到 `runtime/lambda161924_fpu_p60k_iteration_20261124/source_cloud_4090d_20261130/`。执行 `--check` 可验证目标机上的当前源码与已有轮计划，并查看实际解码 worker 数。历史 `source_cloud_panel_resume_20261127` 保留原配置。已准备的采集与轮末面板继续使用其冻结配置；尚未准备的阶段会读取新发布的执行设置。线上运行切换前先停掉同一输出目录的旧进程，再从最近已提交进度恢复。

混合预算自迭代采集遇到 400 个玩家回合的工程上限时，记录失败轨迹并自动换一个开局种子补同一 `game_id`。重试种子按轮次、局号和尝试序号确定，沿用原教师、搜索配置、先手和数据划分。达到自然终局后才归档和计算 λ 标签。失败轨迹及补采种子写入 `selfplay/turn_limit_retries/game-NNNNNN.json`，恢复从已记录的下一次尝试继续。对旧版本已保存且可核对的超限现场，恢复直接补采。采集汇总用 `turn_limit_retries` 和 `turn_limit_recovered_games` 记录失败尝试次数和补齐局数。

本分支默认 `training_workers=4` 且 `retained_cache_bytes=16 GiB`：训练局先由 loader 并发解码并压缩到只读共享 arena。当前云端预设显式使用 12 个 loader，可用 `--loader-workers` 覆盖。主进程按固定顺序抽样，由 4 个常驻 worker 并行整理 policy/value 批次并异步返回。共享 arena 以 `cache_bytes=16 GiB` 为容量、按完整活动 Train 池和解码压缩开销计；训练结束、进入评测之前，预取池终止，只读 arena 按 `retained_cache_bytes` 保留跨轮压缩局（当完整已用 arena 不超过限额时零拷贝保留；当 `0 < retained_cache_bytes < used_bytes` 时按限额压缩到紧凑 `memfd` 并立即释放旧 arena；为 `0` 时全部释放）。下一轮仅从内存拷贝保留的存活 Train 局到新 arena，关闭旧 arena 后再由 loader 增量解码新入池局。`prefetch_progress.json` 记录两类 worker PID、总局数、复用局数、增量解码局数、payload/arena 字节和预热秒数，每条训练指标记录实际 prefetch worker PID 与整理耗时。对比训练阶段墙钟时，应把预热 `warmup_seconds` 和 `training_seconds` 一并统计。内存较小的机器可用 `--retained-cache-mib 4096` 或 `--retained-cache-mib 0` 限制或关闭轮间保留，也可用 `--training-workers 0` 切回串行 LRU。全量 NPZ 校验仍使用 8 个进程。

解码和批次预取 worker 各使用独立进程连接。worker 异常退出时，主进程报告阶段和 PID，回收子进程与共享映射后退出。使用原命令从最近已提交的 checkpoint 恢复。持续运行时切到串行 LRU 或关闭保留，下一轮采集开始前释放旧共享 arena，串行训练按需重新加载。

在线采集完整校验每个 NPZ，通过后把清单身份、文件身份与建索引所需字段交给回放索引。归档发生变化时中止交接。`collection_validated` 记录采集汇总中的校验时间和建索引耗时，`training_cache_released` 记录预取 arena 或串行 LRU 的实际释放量。训练 worker 数属于执行参数，可在原 checkpoint 上调整；并行和串行路径必须产生相同的抽样 RNG、模型与优化器状态。

重启沿用原命令和输出目录。采集阶段完成时，`collection_complete.json` 绑定采集 manifest、现有 `collection_index.json` 的 SHA，以及整批 NPZ 文件身份的摘要。训练恢复核对这些信息，匹配时复用索引。档案缺失或发生变化时回到采集恢复路径；旧轮次缺少采集完成记录时先按原路径检查一次。采集中途中断仍按采集入口原有规则扫描已归档局。

训练完成后从末步 checkpoint 发布 `final.pt`，并用 `training_complete.json` 绑定训练步数、教师、final、回放快照和 λ 标签清单。恢复轮末评测时核对这些文件的身份后直接评测。旧轮次可核对已有 `final.pt` 后登记训练完成。若中断时训练汇总已经完成且末步 checkpoint 可用，则先补发 `final.pt`。整轮完成状态只在所需面板通过后写入 `state.json`。各评测面板的恢复规则见[评测指南](evaluation_zh-CN.md#执行器与在线生效边界)。

原发布的 native CPU 工程验证从 λ161924 起步，采集两轮共 8 局并更新 4 步，确认首轮中断恢复、次轮教师身份、回放淘汰后的标签复用以及旧 V3 归档读取。

## 离线标量对照

2026-11-20 的准备范围包括标量 MC 与归档搜索 λ 两组，WDL、WDL＋λ暂时搁置。离线 λ 随后完成 202404 步并选中 161924 步。固定数据、命令和原准备记录见[60k 专题](../../artifacts/value_outcome_60k_20261120/README.md)。

## 当前标量λ目标

第二个脚本`run_outcome_60k_scalar_lambda_20261120.sh`使用`outcome_lambda_source="archive_search"`：读取原Train NPZ里的搜索统计，一次性生成标签与掩码，再从随机初始化训练。无需模型教师、网络前向或重新搜索；不依赖第9轮checkpoint，也不预热或周期刷新标签。主policy沿用原历史搜索分布CE，主value沿用原标量头，λ=0.8。

每个已记录主行动根i，从原始`per_world_root_value_sums`与`per_world_root_visit_counts`还原：

```text
root_i = mean_over_valid_worlds(sum_over_actions(W_iw) / sum_over_actions(N_iw))
```

先在每个世界内求ΣW/ΣN，再对有效世界等权平均；不取最大动作Q，不用剪枝后的policy计数，不按世界访问量再次加权。复用旧短期value辅助的根值还原函数；保留归档原本的混合预算与根噪声，不声称重分析为统一预算或无噪声标签。

对玩家p当前状态i，j为轨迹中严格晚于i、同一玩家的下一次MAIN_ACTION：

```text
g_i = z_p                                # 无后续自己的主行动
g_i = (1-lambda)*root_j + lambda*g_j       # 所需统计完整时
```

支付、退币、选贵族子状态也可监督，但不增加λ时钟。只用同一玩家的信息视角，不将对手私有视角的Q简单取负。终局使用归档真实胜负z（胜1、和0、负−1）；自然终局之外的未结束片段不接受。每个玩家最后一次决策的尾部可直接用真实终局。

## 缺失统计与指标

无搜索的单候选主行动可能没有有效根值。λ目标依赖的后续根值缺失时，该位置及同一玩家更早依赖它的目标被mask；不会用0、裸V或真实终局补造一段λ监督。数组中无效位置只存放有限的终局占位值，训练权重为0。λ=0仅需下一根有效，λ=1完全退化为真实终局MC，不受缺根影响。

- λ损失使用原value权重×mask，并以有效权重归一化；整批无有效λ标签时，λ损失为0、policy梯度继续，`lambda_train_mse=null`。
- 主`value_loss`及`value_sq_sum/value_weight_sum`始终按原权重统计真实终局MSE，包括mask位置。完整6020局validation始终使用真实终局，不读取软标签或训练mask。
- `lambda_train_mse`为实际软标签误差；`outcome_train_weight_sum`、`outcome_train_coverage`记录有效监督量，`outcome_target_source="archive_search"`标识来源。
- 固定相同更新数和value抽样曝光；mask使λ有效监督量略少，不重抽、不改变抽样RNG。全池实际覆盖率由生成时的manifest报告，不能用小样本覆盖率代替。

## 生成、供数与恢复

`targets`阶段只做CPU逐局读取与标签构造，无学生、优化器或CUDA模型。生成只读取Train原始NPZ的必要数组，每次保留一局临时数据；不将W/N放入训练共享池。

`lambda_targets/archived_search/`保存唯一版本：

- `targets.npy`：float32标量，当前Train池约16.5MiB。
- `mask.npy`：bool，约4.1MiB。
- `manifest.json`：固定数据digest、game顺序、λ、世界合并／时钟／缺失规则、两个内容SHA、覆盖率、预算分布和生成耗时。

以身份文件、partial目录和原子重命名发布；只允许同身份未发布partial重建。已发布标签或mask损坏明确失败，不静默重算。恢复继续使用同一对只读mmap，不更新标签。

2026-11-20补齐终点收尾恢复：终点checkpoint已经保存时，不再把剩余0步传给训练循环，也不重新预热训练共享池或生成标签。终点全量验证已经提交时，在CPU核对checkpoint训练身份、步数、配置及验证SHA／数据digest／位置数，然后原子发布`final.pt`并写`complete`；没有验证结果时，仅恢复模型补做终点全量验证后收尾。训练权重、Adam和采样状态不再更新，随后原脚本正常自动选点。验证或checkpoint身份不符时仍明确失败。

训练复用4 worker、Linux memfd共享只读完整压缩池、流式会话累计、state-only value传输和批量标量回读。10GiB共享容量依现有逐局核算约8.80GiB含对齐上界配置；标签／mask由父进程另外映射，不复制给worker。缓存容量不是进程树RSS上限。

每组固定12次value抽样曝光／202404更新，lr1e-4、policy/value各B256；每5%完整留出，统一按policy KL＋真实终局MSE选点，不独立早停。checkpoint每5000步并额外保留5%验证点。只写主metrics、轻量引用SHA与恢复元数据，不写抽样bin或重复steps日志。

正式棋力评测仅在显式`evaluate`阶段：对固定raw R37，greedy1000pair，再双方S128N1（每世界128×1，总128）配置A500pair；同种子交换先后手、无根噪声、T0。工程smoke不作为棋力结论。

## 暂时搁置的WDL路径

`entity_attention_wdl_v1`保留胜／平／负三类logits、交叉熵和推理标量`p(win)-p(loss)`。WDL-MC与固定WDL教师的向量λ实现及脚本仍在，当前不列入执行计划、不自动接续。未完成实验不能据此判断WDL没有收益。

[Ataraxos v2](https://arxiv.org/abs/2511.07312v2)S3.4的结果标签取采集时网络θₜ对同一玩家后续状态的WDL预测与终局one-hot，λ=0.8；每批走子数据只训练1个epoch。本文当前的归档搜索标量λ是结合本项目搜索自对弈数据作的改造，并非原论文的直接复现。旧的“第9轮裸V教师”及更早的“MC预热／阶段刷新”准备方案均已替换，此前没有正式训练结果。
