# Kirameki 宝神／宝凰离线固定配对评测

## 2026-12-21 统一单 GPU Owner 多 Worker 池（`backend=torch_cuda`）

为解决原跨局 WebGPU 路径（单进程 Dawn/Vulkan + 单核 WASM + 串行交替波次）在大规模搜索对局中吞吐过低的问题，新增 `torch_cuda`／`torch_cpu` 统一加速池（[kirameki_onnx_torch.py](../../src/splendor/kirameki_onnx_torch.py)、[kirameki_pool.py](../../src/splendor/kirameki_pool.py)）。**该架构完整保留网站原版 `csplendor.wasm` 与 `worker.mjs` 的规则、编码器、确定化、对手重确定化、动态 `c_puct`、FPU、RNG 和动作映射，仅将 ONNX 前向推理与多局调度重构为原生 CUDA 多进程池**：

- **零依赖原生 PyTorch ONNX 执行器**：直接解析经 SHA-256 校验的网站 `.onnx` 文件，启动时一次性折叠常量图与 weight-only INT8 反量化权重，按静态 batch 桶特化为无图断裂的 `torch.compile(fullgraph=True)` + CUDA Graph，并在 GPU 侧直接完成 `legalIds` 索引与分段 softmax，仅通过单次合并 D2H 回传合法动作先验与 value（传输量较完整 `[B, 3049]` logits 缩小约 80×–100×）。
- **轻量 Node + 二进制 UNIX socketpair + 异步单局步进**：启用 `torch_cuda`／`torch_cpu` 后，Node Worker 跳过加载 Dawn、Vulkan 与 14 MB `ort-wasm`，只实例化 `csplendor.wasm`，并通过二进制 socketpair 与异步 `submitSlots`／`slotDone` 逐局回传，消除 `Promise.all` 尾延迟与本方／对手串行互等。
- **单 GPU Owner + 多 CPU Worker 架构**：主进程独占 CUDA 上下文同时持有本方模型（`FrozenSearchInference`，`native-cudagraph`）与宝神／宝凰模型（`KiramekiTorchEvaluator`，`inductor-cudagraph`），通过 POSIX `/dev/shm` 与 `pool_workers` 个无 CUDA 上下文的 Worker 进程通信，支持同时驱动数百局并跨 Worker 合批到 B500／B1024。同时放开 `turn_search` 对宝凰（`phoenix-v1`，`leafBatch=64`，关闭斩杀与 ponder）的支持。

| 配置（`configs/kirameki/`） | 本方 | 网站对手 | 池参数（Worker / 活跃局 / 网站最大批） |
| --- | --- | --- | --- |
| [pool_boshen_s800n1_2000pairs.json](../../configs/kirameki/pool_boshen_s800n1_2000pairs.json) | Native FPU S800N1（总 800） | 宝神 800 次，`leafBatch=8`，关斩杀／ponder | `W=12` / `A=640` / `B1024`（FP32） |
| [pool_boshen_greedy_2000pairs.json](../../configs/kirameki/pool_boshen_greedy_2000pairs.json) | greedy | 宝神 greedy | `W=10` / `A=320` / `B512`（FP32） |
| [pool_phoenix_greedy_2000pairs.json](../../configs/kirameki/pool_phoenix_greedy_2000pairs.json) | greedy | 宝凰 greedy | `W=10` / `A=320` / `B512`（FP32） |
| [pool_phoenix_s20000_500pairs.json](../../configs/kirameki/pool_phoenix_s20000_500pairs.json) | Native FPU S800N1（可按需调预算） | 宝凰 20,000 次，`leafBatch=64`，关斩杀／ponder | `W=10` / `A=160` / `B512`（FP32；可按需选 `tf32`/`bfloat16`） |

云端 RTX 4090 D（`~/splendor-kirameki-pool-20261221`）无需 `node-webgpu` 或 Vulkan ICD 包装器，直接将 Node 加入 `PATH` 即可运行并支持原 `--resume`：

```bash
ssh -p 21556 u2023212739@10.160.17.102
cd ~/splendor-kirameki-pool-20261221
export PATH="$HOME/.nvm/versions/node/v24.21.0/bin:$PATH"
PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  TORCHINDUCTOR_COMPILE_THREADS=4 TORCHINDUCTOR_CACHE_DIR="$PWD/runtime/torchinductor_cache" \
  "$HOME/miniforge3/envs/splendor/bin/python" -m splendor.evaluation \
  --config configs/kirameki/pool_boshen_s800n1_2000pairs.json \
  --output runtime/formal/pool_boshen_s800n1_2000pairs/summary.json --resume
```

### R36 对宝神 C、F、G 搜索对照

在上述云端目录执行 `tmux new-session -d -s boshen_cfg 'bash scripts/run_r36_boshen_cfg_2000.sh'`。[脚本](../../scripts/run_r36_boshen_cfg_2000.sh) 按 C、F、G 顺序运行，中断后用同一命令续跑。仅生成配置并检查模型和资产时执行 `bash scripts/run_r36_boshen_cfg_2000.sh --prepare-only`。日志在 `runtime/formal/r36_boshen_cfg_fp16_2000pairs/run.log`，各组子目录保存配置、汇总和原始对局。

三组均采用已完成的 FP16 S800N1 面板的前 2,000 个种子（2026122100–2026124099），每组 4,000 局，双方每个可搜索主行动各 800 次。固定宝神 leaf batch 8，关闭斩杀和 ponder。C 为 native S200N4（200 × 4），F 为 native_chance S800N1（我方单树 leaf batch 1），两组 FPU 0.3、c_puct 1.0。G 为 native S800N1，FPU 0.2、固定 c_puct 1.5。比较基线时取相同种子子集。

### 统一 CUDA 池实测与等价性验证（2026-12-21）

- **数值与走法等价性**：在真实开局与中局盘面上，PyTorch ONNX 执行器相对原版 `ort.wasm` 的 FP32 最大误差为宝神 `logits <= 1.91e-5` / `value <= 3.58e-7`、宝凰 `logits <= 3.43e-5` / `value <= 4.17e-7`，16/16 argmax 完全一致；本地 4 局完整 greedy 对局与原 `wasm_cpu` 逐手棋谱 100% 相同；云端 32 个宝神开局 800 模拟落子与原 `ort_cpu` **32/32 完全一致**。
- **单模型纯推理吞吐（RTX 4090 D，`inductor-cudagraph`）**：
  - 宝神（`h128l3_long100k`，FP32）：B256 **1.263 ms（202,646 rows/s）**，B512 **2.067 ms（247,720 rows/s）**，B1024 **3.954 ms（259,010 rows/s）**（原 WebGPU B256 为 44.6 ms / 5,365 rows/s，提速 **46×–48×**）。
  - 宝凰（`h384l8_v4v5`）：FP32 B256 **8.737 ms（29,302 rows/s）**；TF32 B512 **12.157 ms（42,117 rows/s）**；BF16 B256 **3.157 ms（81,082 rows/s）**。
- **32 局宝神单手 800 模拟（单 Node 对比）**：原单 WebGPU 为 5.508 秒（5.81 手/s，推理 4,772 ms），4 WebGPU 进程为 7.741 秒（16.53 手/s）；新架构单 Node + `torch_cuda` 仅 **1.134 秒（28.23 手/s，推理 267 ms）**。
- **端到端完整对局（RTX 4090 D，R36 FPU S800N1 vs 宝神 800 次，精确 FP32）**：
  - `W=10, A=128`（64 pair / 128 局，无补位）：净运行 **182.33 秒（0.70 局/秒）**。
  - `W=12, A=320`（160 pair / 320 局，无补位）：热缓存预热 36.9 秒，净运行 **316.38 秒（1.01 局/秒，0.99 秒/局）**，其中宝神 681 万次推理仅耗时 53.34 秒；相对原 WebGPU 批处理（64 局约 638 秒，约 0.10 局/秒）实测端到端提速 **~10×**。2,000 pair 正式面板在 `A=640` 持续补位满批下预计进一步缩短。
- **回归测试**：`tests/test_kirameki_pool.py`、`tests/test_kirameki_local_batch.py`、`tests/test_kirameki_engine.py` 全部通过（覆盖两档模型数值与 `legalIds` softmax 校验、greedy 与 `wasm_cpu` 逐手一致、`--resume` 日志哈希不变，以及宝神 `leafBatch=8` 与宝凰 `leafBatch=64` 的 `turn_search` 完整局）。

## 2026-12-21 跨局批处理与等预算对战（原 WebGPU 路径）

以下三组均以本方 256×4 R36 为 A，网站对手为 B。每组 2,000 pair（4,000 局），同一组种子从 2026122100 开始，每个种子交换先后手。胜率区间以 pair 为单位重采样。改用其他模型时同步修改 `policy_a.checkpoint`、`policy_a.name` 及输出目录。

| 配置（`configs/kirameki/`） | 本方 | 网站对手 | 活跃局上限 / 网站推理行数上限 |
| --- | --- | --- | --- |
| [batch_boshen_greedy_2000pairs.json](../../configs/kirameki/batch_boshen_greedy_2000pairs.json) | greedy | 宝神 greedy | 128 / 128 |
| [batch_phoenix_greedy_2000pairs.json](../../configs/kirameki/batch_phoenix_greedy_2000pairs.json) | greedy | 宝凰 greedy | 128 / 128 |
| [batch_boshen_s800n1_2000pairs.json](../../configs/kirameki/batch_boshen_s800n1_2000pairs.json) | Native FPU S800N1，总 800 | 宝神每主回合 800 次，单树 leaf batch 8 | 64 / 256 |

- `policy_b.kirameki.mode=greedy` 只借助网站 WASM 根编码器提取当前玩家特征与合法动作 ID。取首次 `collect` 的唯一根行，此时已完成模拟数必须为零。直接对原始 ONNX 的合法 logits 取最大值，不回传 value、不读访问次数、不调用网站选点。两方都为零模拟。
- `mode=turn_search` 仅支持宝神。本方单世界、`fpu_reduction=0.3`、`c_puct=1.0`，根噪声为零。宝神保留原生 Worker 的 `aiAction`、动态探索系数、FPU、确定化和对手重确定化。双方仅在有选择的主行动搜索。支付、归还、贵族等额外决策用同一模型 greedy，唯一候选可直接提交。每方每主回合最多 800 次，按各自引擎的模拟计数衡量。双方动作编码、根评估和提前终局处理不同，网络前向行数、耗时可能不同。
- 两种模式强制关闭斩杀及 ponder。配置要求 `ponder_mode=disabled` 且无额外模拟，生效参数固定为 `mateProbeMs=0`、`ponder=false`。批处理宿主若收到斩杀调用会直接报错。禁止混用 greedy 与有搜索模式、不同模拟预算或宝凰批处理搜索。
- 调度使用单个 Python 进程与常驻 Node，`workers=1`，不填顶层 `execution`。本方用共享模型与 NativeBatchRunner，搜索模板为 FP32/native-cudagraph。站点用下载的 INT8 ONNX 和 WebGPU，通过 Worker 自带的合批器跨局合并网络请求，每局独立管理裁判与树。桥接仅回传增量棋谱，在本方回合和终局传回盘面。WebGPU 仍采用固定行数填充，尾批及少量活跃局时效率偏低。可用 `active_games`、`inference_batch_size` 分别控制活跃局数与网站合批上限。搜索时调整本方活跃局上限还需覆盖 `policy_a.inference.batch_buckets` 的容量。
- 本方与网站的真实模拟数见 pair JSONL 的 `policy_a_stats.simulations` 和 `policy_b_stats.simulations`。网站另记 `search_decisions`、`greedy_decisions`、`model_positions`、`reused_visits`。汇总的 `execution_stats.site_inference` 记录跨局推理批数、有效行数、最大有效行数和推理耗时，`local_inference` 为本方实际批数与行数。同一波游戏时间有重叠，计算吞吐应取完整运行的墙钟耗时。恢复前保留首次测速结果，空恢复的耗时只代表这次检查。
- CPU 短测可改为 `device=cpu` 和 `backend=wasm_cpu`，搜索时移除仅限 CUDA 的 `policy_a.inference`。若降低模拟预算，两边必须同步修改。批处理模式与旧模式的配置、源码身份不同，使用新目录。

本地具备 CUDA、Dawn 和 Vulkan 时，按下文 GPU 依赖说明准备后，从仓库根目录执行。可替换 `panel` 为 `phoenix_greedy` 或 `boshen_s800n1`。

```bash
panel=boshen_greedy
conda run --no-capture-output -n splendor env PYTHONPATH=src \
  python scripts/run_recorded_evaluation.py \
  --config "configs/kirameki/batch_${panel}_2000pairs.json" \
  --output "runtime/kirameki_batch/${panel}/summary.json" --resume
```

云机已准备独立目录，复用原始模型和网站资源。云端配置加入了该机的 Node/glibc/Vulkan 启动器。此目录没有 Git 元数据，直接使用固定配对入口。下列命令会启动正式面板。

```bash
ssh -p 21556 u2023212739@10.160.17.102
cd ~/splendor-kirameki-batch-20261221.Peqbdo
panel=boshen_greedy
PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  TORCHINDUCTOR_COMPILE_THREADS=4 TORCHINDUCTOR_CACHE_DIR="$PWD/runtime/torchinductor_cache" \
  "$HOME/miniforge3/envs/splendor/bin/python" -m splendor.evaluation \
  --config "runtime/panels/batch_${panel}_2000pairs.json" \
  --output "runtime/formal/${panel}/summary.json" --resume
```

### 批处理验证范围

本地真实 Worker 用例覆盖两档零搜索跨局与单局选点一致、已知斩杀局面关闭探测、宝神 800 次和等待归还时零模拟、补位与恢复。云机 RTX 4090 D 的 `runtime/smoke/` 保留初版调度下的宝神 greedy、宝凰 greedy 和双方低预算 S8N1（各总 8）三组各 4 pair，24 局均自然终局，空恢复后 12 份 pair 日志哈希不变。32 个宝神开局的单手测试合计完成 25,600 次模拟，最大合批 256 行，用时约 5.41 秒。这些短测只验证工程行为。

定稿后在同一云机执行以下验证。原件位于云机 `runtime/final/`，配置位于 `runtime/panels/`，本地副本位于 `runtime/kirameki_batch_acceptance_20261221/`。远端 `runtime/acceptance.sha256` 记录实际运行源码、扩展和证据的哈希。复现时使用以上云机命令，将配置和输出替换为下表验证配置和新输出路径，去掉 `--resume`。

| 验证配置 | 完整 pair | 含初始化耗时 | 实际最大网站批次 |
| --- | ---: | ---: | ---: |
| `batch_boshen_greedy_64pairs.json` | 64 | 23.24 秒 | 128 |
| `batch_phoenix_greedy_64pairs.json` | 64 | 26.43 秒 | 128 |
| `boshen_s800n1_one.json` | 1 | 134.95 秒 | 16 |

258 局全部规则终局。两组 greedy 的双方模拟数均为 0。S800N1 换座两局双方分别各 25、28 个主回合，每方实际模拟数为 20,000、22,400。两局并行下网站推理耗时 105.86 秒，推理上限 256 行，实际最多 16 行。此样本无法估计正式搜索的满批耗时。按 64 pair 含初始化与尾批的平均速度线性折算，2,000 pair 的两组 greedy 约为 12.1 和 13.8 分钟，尚未跑正式面板。

## 原有逐局模式

以下为默认 `mode=website` 的历史模板和协议，沿用各档斩杀与原有预算。要做关闭斩杀的等预算评测，请选择上面的批处理配置。

在现有固定配对评测中，将对手设为 `kind=kirameki`，并选择宝神 `bga1000-v5` 或宝凰 `phoenix-v1`。CPU 和 GPU 各有两份 2,000 pair 配置，使用 256×4 R36 的 FPU S1024N4（每世界 1,024 次，4 世界，总 4,096 次）。更换本方 `policy_a` 即可使用其他已有策略或 checkpoint。

## 架构

- 裁判和对手使用 `runtime/kirameki_engine_20261208/` 中的网站 Worker。每个评测进程常驻一个 Node 实例。离线宿主取消网页每手补足 2 秒的显示等待，搜索、斩杀和规则仍由 Worker 执行。
- 隐藏牌、牌堆、盲留、重确定化、CPW、ponder 内部观察队列和 `rootMateProbe` 都由网站引擎持有。本地 checkpoint 只收到 `request_from_snapshot()` 生成的合规 `DecisionRequest`，不会看到对手盲留身份或完整暗牌。
- 本地策略选出的原生 `Action` 再投影回网站合法动作。主行动、真实黄金支付、逐枚归还、贵族选择、强制 pass 和终局计分都走网站 worker 的合法动作索引。
- 固定配对约定：`policy_a` 是本地 checkpoint（或现有 baseline），`policy_b` 是 Kirameki。每个 pair 使用同一个 `game_seed`，通过 `humanSeat` 交换物理座位；逻辑上 A 始终是本地一侧，B 始终是 Kirameki。
- 顶层 `device` 控制本方 checkpoint 的 PyTorch 推理。对手的 `kirameki.backend` 独立选择 `wasm_cpu` 或 `webgpu`。WebGPU 通过 Dawn 和 Vulkan 在物理 GPU 上执行原版 ONNX 网络，每个 Worker 预热自己的会话。物理设备或会话初始化失败会中止启动。搜索树、CPW、斩杀和规则仍在 CPU 的 WASM 引擎执行。

## 两档网站预设

下载 worker 中的正式参数：

| 档位 | level_id | 模型 | 模拟数 | leaf batch | rootMateProbe | CPW | ponder |
| --- | --- | --- | ---: | ---: | --- | --- | --- |
| 宝神 | `bga1000-v5` | `h128l3_long100k` | 800 | 8 | 150 ms / depth 3 | 无 | 无 |
| 宝凰 | `phoenix-v1` | `h384l8_v4v5` | 20000 | 64 | 1000 ms / depth 4 | base 1, alpha 0.5 | 网站启用 |

两档都沿用 worker 默认的 `c_puct=1.5`、`fpu_reduction=0.2`、`dynamic_cpuct`、determinization 和 opponent redeterminization。`tuning` 可以覆盖网站 play 字段；为便于配置，也接受 `leaf_batch_size`、`mate_probe_ms`、`mate_probe_depth`、`chance_widening` 这些别名并在传入 worker 前转成网站字段。

### 宝凰 ponder 的离线口径

网站宝凰会在对手思考时后台搜索，在对手落子后停止并复用搜索树。离线支持两种口径。

- `ponder_mode=disabled` 跳过对手回合的后台搜索。
- `ponder_mode=fixed_simulations` 将 `ponder_simulations` 加到本回合的搜索预算。Worker 仍处理走子历史和搜索树复用。

`phoenix-v1` 配置须指定 `ponder_mode`。生产模板的固定额外预算为 2,000 次，合计每次落子 22,000 次。此口径和网站按对手实际思考时间分配的后台搜索不同。

## 动作与规则衔接

- USI：主行动使用网站 `legal_actions[i].usi`，例如 `take:WUG`、`reserve:C72`、`buy:C29/pay:W0U1G1R0K1D1`、`noble:N3`、`return:W`、`pass`。
- 购买支付：网站 type 4 动作把真实支付包在 `pay` 中，包含黄金。本地 `_followup_action` 用本地规则计算 `Pay`，再与网站 `pay` 精确匹配；黄金代替普通宝石的多解不会按等价方案合并。
- 拿取附带归还：网站 type 0/1 的 `return_gems` 与本地拿取后的 `ReturnTokens` 精确匹配。
- 保留后的归还：网站先执行保留，再单独暴露 `waiting_return`/type 7 的单枚归还；不会错误地要求保留动作本身携带 `return_gems`。
- 贵族：网站 type 5 的 `noble_choice` 经 `SITE_NOBLE_IDS` 映射到本地 `ClaimNoble`。唯一贵族可直接提交，多贵族仍调用本地策略。
- 盲留：本地模型只看到对手盲留的等级，不看到牌号；本人盲留牌才进入 `self_private`。该边界沿用 `tests/fixtures/kirameki_public_cases.json` 的既有回归。
- 终局：网站 `termination_reason=rules` 映射为正常 `final_round`；`stalemate`、`repetition` 分别映射到新增的 `TerminalReason.STALEMATE`、`REPETITION`；`max-turns`、`timeout`、`resign` 等不当作正常规则终局，记为工程截断。得分、购买牌数和物理座位先按 `game_in_pair` 映射回逻辑 A/B，再计算胜负。
- 斩杀由 Worker 的 `aiAction` 执行。搜索后调用 `rootMateProbe`，证明必胜时优先采用该着法。

## 记录、恢复与资产身份

沿用现有固定配对存储：

- `header.json`：完整 config、catalog fingerprint、checkpoint SHA256、Kirameki 资产身份。
- `pair-XXXXXXX.jsonl` 每局一条，记录座位、种子、终局比分、胜者、购牌数、终局原因、站点状态摘要、USI 棋谱和引擎身份。WebGPU 记录另含 `kirameki.inference_device`，保存实际适配器信息及 Dawn、Node 版本。
- `summary.json`：与现有 evaluator 相同，附带 `execution_stats.backend`（`kirameki_node_wasm_cpu` 或 `kirameki_node_webgpu`）、本方 `local_device`、`checkpoint_identity` 和 `kirameki_identity`。
- `--resume`：只重跑缺失或损坏 pair；已有完整 pair 的配置、catalog fingerprint、checkpoint 和 Kirameki manifest/weights/site manifest 哈希必须一致。

启动时校验并记录 `manifest.json` 中 16 个文件的 SHA-256。恢复要求资产、适配器源码、双方配置、checkpoint 和牌表身份一致。

站点对局以 `kirameki-website-worker-v1` 标识。复盘使用 pair JSONL 的 `kirameki.site_moves`、原开局种子和同一引擎版本。最终状态摘要排除时钟和耗时字段。

## 可运行命令

全部命令从仓库根目录执行。先用短 smoke 验证资产和链路。

### GPU

Linux x86_64 上已使用 Node.js 22／24 和 Dawn `webgpu@0.6.2`。该版本的 Dawn 预编译包需要 glibc ≥ 2.34、较新的 libstdc++ 和可用的 Vulkan 驱动。在满足这些条件的机器上，只需把 Dawn 安装在项目运行目录。

```bash
npm --prefix runtime/kirameki_webgpu install --save-exact webgpu@0.6.2
```

配置缺省从 `runtime/kirameki_webgpu` 加载 Dawn，支持用 `kirameki.webgpu_package_dir` 覆盖。GPU 模板使用 `webgpu_adapter=NVIDIA` 匹配适配器名称，省略此项则由 Dawn 选择高性能适配器。PyTorch CUDA 设备选择和 Vulkan 适配器选择相互独立，多卡机器需核对两边的设备。

```bash
# 将 boshen 改为 phoenix 即可运行宝凰面板
opponent=boshen
conda run --no-capture-output -n splendor env PYTHONPATH=src \
  python scripts/run_recorded_evaluation.py \
  --config "configs/kirameki/checkpoint_vs_${opponent}_gpu_2000pairs.json" \
  --output "runtime/kirameki_${opponent}_gpu_2000pairs/summary.json" \
  --resume
```

GPU 模板的本方使用 `device=cuda`、`workers=1`，对手使用 WebGPU。若本方使用 CPU 且对手使用 WebGPU，可以在现有进程池里配置多个 worker，每个进程会独立加载模型并创建一个 GPU 会话。本入口省略 `execution`，采用固定配对调度。

本次 RTX 4090 D 云机的独立工作目录是 `~/splendor-kirameki-gpu-20261208.gAC3C7`。云机系统 glibc 为 2.31，使用配置中指定的 Node 启动器加载工作目录内的 glibc 2.35 和 NVIDIA EGL Vulkan ICD。评测环境和系统库沿用原来的安装。云机暂存目录可直接运行固定配对入口。

```bash
ssh -p 21556 u2023212739@10.160.17.102
cd ~/splendor-kirameki-gpu-20261208.gAC3C7
opponent=boshen
conda run --no-capture-output -n splendor env PYTHONPATH=src OMP_NUM_THREADS=1 \
  python -m splendor.evaluation \
  --config "runtime/kirameki_gpu_cloud/${opponent}_2000pairs.json" \
  --output "runtime/kirameki_gpu_cloud/${opponent}_2000pairs/summary.json" \
  --resume
```

### CPU

```bash
# 宝神 1 pair，R36 greedy，低搜索 16；这是工程 smoke，不是棋力结论
conda run --no-capture-output -n splendor env PYTHONPATH=src \
  python scripts/run_recorded_evaluation.py \
  --config configs/kirameki/checkpoint_vs_boshen_smoke.json \
  --output runtime/kirameki_boshen_smoke/summary.json \
  --resume

# 宝凰 1 pair，低搜索 8 + 固定替代 8；不是网站 ponder 等价
conda run --no-capture-output -n splendor env PYTHONPATH=src \
  python scripts/run_recorded_evaluation.py \
  --config configs/kirameki/checkpoint_vs_phoenix_smoke.json \
  --output runtime/kirameki_phoenix_smoke/summary.json \
  --resume

# 大规模模板：宝神 2000 pair，完整网站预设
conda run --no-capture-output -n splendor env PYTHONPATH=src \
  python scripts/run_recorded_evaluation.py \
  --config configs/kirameki/checkpoint_vs_boshen_2000pairs.json \
  --output runtime/kirameki_boshen_2000pairs/summary.json \
  --resume

# 大规模模板：宝凰 2000 pair，20000 + 固定替代 2000 模拟/回合
conda run --no-capture-output -n splendor env PYTHONPATH=src \
  python scripts/run_recorded_evaluation.py \
  --config configs/kirameki/checkpoint_vs_phoenix_2000pairs.json \
  --output runtime/kirameki_phoenix_2000pairs/summary.json \
  --resume
```

`workers` 是并行进程上限。每个进程加载一份本方 checkpoint 和一个 Node 引擎。CPU 模板分别配置宝神 8 进程、宝凰 4 进程，可按 CPU 和内存调整。

## 已验证证据

- 下载目录 `manifest.json` 的 16 个文件哈希全部通过；两档 ONNX 和站点 JSON 均被记录在 `kirameki_identity`。
- `tests/test_kirameki_engine.py` 的快速回归通过：预设、资产身份、黄金支付、逐枚归还、贵族映射、宝神／宝凰各一次真实搜索、宝凰 ponder 显式校验、proven 斩杀优先。
- `tests/fixtures/kirameki_mate_case.json` 固定了 seed=1 的 94 步局面；网站 `rootMateProbe` 返回 `proven=true`、`buy:C89/pay:W0U2G1R0K0D0`，worker `aiAction` 在该局面实际选择同一手。
- 最终双进程验收时，R36 使用 FPU S4N2（总 8 次），宝神 16 次，宝凰 8 + 8 次。两档各 2 pair，共 8 局自然终局，异常与工程截断均为 0。逐对核对了同种子和先后手交换。两档重跑 `--resume` 都跳过已完成配对，逐局日志 SHA-256 一致。原件位于 `runtime/kirameki_engine_acceptance_20261208/final_boshen/` 和 `runtime/kirameki_engine_acceptance_20261208/final_phoenix/`。
- RTX 4090 D 双方 GPU 验收使用 R36 FPU S4N2（总 8 次），宝神 16 次，宝凰 8 + 8 次。两档各 1 pair，四局均自然终局。逐对核对了同种子、先后手交换、实际 WebGPU 设备以及 `--resume` 前后的 JSONL 哈希。宝神在终局斩杀用例上走出预期着法。
- 同一云机使用正式预算各验证了一次开局落子。宝神 800 次用时 3.51 秒，宝凰 22,000 次用时 24.93 秒。单手计时从 `aiAction` 开始，模型预热在计时前完成。原件在云机的 `runtime/kirameki_gpu_cloud/`，本地副本在 `runtime/kirameki_gpu_cloud_acceptance_20261208/`。
- 本机 CPU 单手验证中，宝神 800 次返回合法着法。宝凰 22,000 次在约 3 分钟时仍在搜索，结束了本次单手探针。正式面板和整机吞吐仍待实测。
- 网站 `stalemate`/`repetition` 的映射代码已加入，但本次真实短局只观察到 `rules` 终局；这两个分支未在真实长局中验证。

## 限制

- 历史 website 模式使用逐局调度。新模式走独立跨局调度，未接入 native_cuda_pool。WASM CPU 与 WebGPU 的 ONNX 数值和搜索轨迹允许出现差异，正式结果应记录后端和设备。
- 没有实现网站墙钟 ponder 的逐位等价；`fixed_simulations` 只是可复现的额外预算，必须在报告里保留该口径。
- 网站 `max-turns`、`timeout`、`resign` 不当作正常规则终局；出现时会以工程截断记录并需要人工检查。
- 多 worker 的 Node 进程常驻和 pair 级别恢复沿用现有进程池；未做 2000 pair 级本机吞吐验收。
