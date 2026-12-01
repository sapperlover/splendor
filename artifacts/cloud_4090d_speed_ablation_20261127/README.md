# 云端 RTX 4090 D 速度优化控制变量消融报告（2026-11-27）

本目录保存 2026-11-27 在云端整卡实例 `n1` 上进行的受控速度消融实测原始数据与结论，严格区分**参数/配置优化**与**代码层优化**，并复用云端 `/home/lc/下载/splendor/runs/lambda161924_fpu_p60k_iteration_20261124/rounds/round-005..011` 已有基线，避免重复跑整轮正式实验。

> 适用范围：云端 `NVIDIA GeForce RTX 4090 D (24 GiB)` + 容器 cgroup **16 vCPU**（`1600000/100000`）+ `60 GiB RAM` + `64 GiB /dev/shm` + Ubuntu 20.04（系统 `g++` 为 GCC 9）+ PyTorch `2.14.0+cu132`。全部测试在隔离临时目录完成，未改动云端正式仓库或 runs 数据；有效结论仅代表工程吞吐，不改变算法语义。

## 文件清单

- [`manifest.json`](manifest.json)：软硬件环境、新旧代码版本（云端 `3ee6c38 + dirty` vs 本机 `83a294a + dirty`）、复用的 `round-010` 模型与种子身份、以及云端 `round-005..011` 历史基线。
- [`evaluation_ablation.json`](evaluation_ablation.json)：完整 1,000 pair（2,000 局）Greedy 与 S128N1 FPU Search 评测原始记录及一致性校验。
- [`training_validation_ablation.json`](training_validation_ablation.json)：单步训练核（含 `pin_memory` 单独剥离与 `compile_training` 报错记录）、2,048 局位在线验证、3,000 局离线全量验证缓存（`256 / 2048 / 4096 MiB`）、8,961 局在线 λ 并行、`loader_workers` 扩展性、5.4 万局 `RetainedArena` 跨轮增量加载与 500 步 `SharedReadonlyPrefetch`（`tw=2/4/6`）。
- [`selfplay_ablation.json`](selfplay_ablation.json)：云端 `round-010` 10,000 局 `gpu_owner` 基线 + 2,000 局真实混合预算（75% S128N1 + 25% S256N4）冷编与热稳态对照（`OLD W12+B4` vs `NEW W12+B4` vs `NEW W14+B4`）。

---

## 一、数据与数值正确性校验

| 验证项 | 对照对象 | 结果 |
| --- | --- | --- |
| Greedy 1,000 pair (`G_eager_W14`) | 云端 `round-010/greedy.json`（CPU8，`score_rate=0.727`） | 胜负 `2000/2000`（**100%**）、终态摘要 `2000/2000`（**100%**） |
| Greedy 1,000 pair (`G_warm_W14`) | 云端 `round-010/greedy.json`（CPU8，`score_rate=0.727`） | 胜负 `2000/2000`（**100%**）、终态摘要 `1999/2000`（**99.95%**） |
| Search S128N1 1,000 pair | `OLD W12 / NEW W12 / NEW W14` 三组互比 | 三组 `score_rate=0.6925`、`a_wins=1376`、`draws=18` **完全一致** |
| 训练单步核 & 3,000 局全量验证 | `OLD / NEW_nopin / NEW_pin` 同批前 10 步及 7 组全量验证 | 6 位小数**完全一致**（`policy_loss=1.357033`、`value_loss=0.752531`） |
| 在线 λ 标签并行（8,961 局） | `workers = 1 / 4 / 8 / 12` | `np.array_equal` **100% bit-exact 一致** |

---

## 二、收益归因：参数层 vs 代码层

### 1. 确认正收益项

| 类别 | 项目 | 实测对比 | 收益结论 |
| --- | --- | --- | --- |
| **参数层** | Search 评测 `wait: 5 -> 1 ms` + `A1000 -> A2000` | 云端 r10 `379.1s` → `OLD W12/A2000/1ms` **`172.2s`**（`deadline` 等批 `176.4s -> 33.1s`） | **2.20×（省 ~207s/轮）** |
| **参数层** | Greedy 评测切 GPU **`eager` + `W14`** | CPU8 `85～139s` → GPU `compiled` 冷启 `~220s` / 热启 `62.7s` → **GPU `eager` `40.36s`**（净 `32.31s`） | **2.1～3.4×，零编译风险** |
| **代码 + 参数** | `SharedReadonlyPrefetch(tw=4)` + `RetainedArena(16 GiB)` + `loader_workers=12` | 4.5～5.4 万局冷载 `610～629s` → `64～107s`；跨轮增量预热 `127.6s` → **`31.09s`**；`collate` `112～209s` → **`0.0s`**；步速 `8.5～8.7` → **`13.47 step/s`** | 跨轮训练 **1.3～1.9×**，冷启/离线解码 **5～7×** |
| **参数层** | 离线验证 `validation_cache_mib=4096` + `validation_batch_size=2048` | 3,000 局重复验证：`256 MiB/bs256` **`25.04s`** → `4096 MiB/bs256` **`9.07s`** → `4096 MiB/bs2048` **`5.48s`**（在线 2,048 局位 `0.119s -> 0.064s`） | **4.57×（纯参数）** |
| **参数/环境** | `TORCHINDUCTOR_CACHE_DIR` 持久化 + `COMPILE_THREADS=4` + 采集 B4 桶 | 采集编译图数 `24～25` → `13`，冷编 `105.5s` → 热启 `18.7～19.9s` | 稳省冷编 30～85s |
| **代码层** | 在线 λ 标签并行（`workers=8`） | 8,961 局：`w=1` **`23.38s`** → `w=4` `11.10s` → `w=8` **`10.16s`** → `w=12` `9.51s` | **2.30×（8 核拐点）** |
| **代码 + 参数** | `evaluation.py` 内存增量汇总 + 去 `os.fsync` + `summary_every=200` | 同参 `W12/A2000/1ms` Search：`OLD` `172.2s`（净 `165.1s`，`sidecar=13.5s`）→ `NEW` **`168.0s`**（净 **`157.4s`**，`sidecar=0.67s`） | 净省 ~7.7s（4.6%） |
| **代码层** | 全量验证 GPU 端 `float64` 累计单次同步 | 3,000 局重复验证（`4096 MiB/bs2048`）：`OLD` `5.48s` → `NEW` **`5.12s`** | 再省 6.6%（累计 **4.89×**） |

### 2. 实测持平、负优化或环境不可用项（同步上云前须修正）

| 类别 | 项目 | 实测现象与根因 | 处理建议 |
| --- | --- | --- | --- |
| **参数层（负优化）** | 采集 & Search 评测 `search_workers: 12 -> 14` | **Search**：`W12` `168.0s`（净 `157.4s`）快于 `W14` **`171.9s`**（净 `165.2s`）；<br>**Selfplay (2k 局)**：`W12` 净 `256.8s` 快于 `W14` 净 **`292.3s`**（**慢 13.8%**，`h2d` `26.5s -> 35.7s`）。16 vCPU 下单线程 GPU owner 饱和度近 97%，14 worker 挤占 owner 核。 | 采集与 Search 保持 **`search_workers=12`**；仅 GPU Greedy 用 `W14` |
| **代码层（负优化）** | `actor_critic.copy_to_device` 逐张量 `.pin_memory()` | 400 步实测：`OLD` `53.64 ms/step`、`NEW_nopin` `53.92 ms/step`、`NEW_pin` **`55.53 ms/step`**（**慢 +3.5%**）。 | 回退逐张量 `pin_memory()`，恢复 `torch.as_tensor(..., device=...)` |
| **参数层（容量不足）** | 离线 `validation_cache_mib=2048` | 60k 池 5% 留出（3,000 局）实占 **`2,175.1 MiB`**，`2048 MiB` 导致每遍 `3000/3000` 全 miss（`20.5～24.3s`）。 | 60k 池设 **`4096`**，104k 池设 **`6144`** |
| **代码层（持平）** | Worker 侧 `candidate_buckets` 预填充写 shm | `widen_rows` 由 99% 降至 39～41%，但 Search `gather_s` `32.2s -> 32.9s`、Selfplay 净耗时 `254.6s -> 256.8s`（shm 带宽增大且混宽批仍扩宽 ~40%）。 | 不作为提速依赖；未来若继续优化采集，应直击 owner 单核聚合本身 |
| **代码/环境（报错）** | `compile_training=True` | 云端 Ubuntu 20.04 系统 `g++` 为 GCC 9，PyTorch 2.14 Inductor 动态图传 `-std=c++20` 报 `CppCompileError`。 | 云端保持 **`compile_training=false`**（除非 conda 升级 `gxx >= 10`） |
| **参数层（已确认拐点）** | `training_workers = 2 / 4 / 6` | `tw=4` **`13.47 step/s`** > `tw=2` `12.65 step/s` > `tw=6` `12.21 step/s`。 | 固定 **`training_workers=4`** |

---

## 三、云端较优配置结论（RTX 4090 D / 16 vCPU / 60 GiB RAM）

1. **在线自迭代（λ161924 + FPU 60k 分支）**：
   - 环境：`OMP/MKL/OPENBLAS_NUM_THREADS=1`、`TORCHINDUCTOR_COMPILE_THREADS=4`、持久化 `TORCHINDUCTOR_CACHE_DIR`。
   - 采集：`native_cuda_pool` / `compiled` / `native-cudagraph`、**`search_workers=12`**、`total_active_games=2000`、`max_batch_size=500`、`max_batch_wait_ms=5`、`batch_buckets=[64,128,256,500]`、`candidate_buckets=[16,32,48,64]`、`pipeline_slots=2`、`shared_slots=2`。
   - 校验与 λ 标签：`validation_workers=8`。
   - 训练：`training_workers=4`、**`loader_workers=12`**、`cache_bytes=16 GiB`、`retained_cache_bytes=16 GiB`、`validation_batch_size=2048`、`compile_training=false`（回退逐张量 `pin_memory`）。
   - 轮末 Greedy（1,000 pair）：GPU **`inference_mode=eager`** + **`search_workers=14`** + `total_active_games=4000`（自动取 2,000）+ `max_batch_wait_ms=1` + `summary_every=200`（约 **40s**）。
   - 轮末 Search（1,000 pair S128N1）：**`search_workers=12`** + `total_active_games=4000`（1k pair 取 2,000）+ `max_batch_wait_ms=1` + `batch_buckets=[64,128,256,500]` + `candidate_buckets=[32,48,64]` + `summary_every=200`（约 **168s**）。
   - 预估整轮墙钟：由云端 `round-009/010` 稳态 `~1,880～1,990s`（~32 分钟）降至 **`~1,500s`（~25 分钟，省 ~6.5～8 分钟/轮）**。

2. **独立评测（`run_recorded_evaluation.py`）**：
   - **Greedy**：GPU `native_cuda_pool` + **`inference_mode=eager`** + `search_workers=14` + `total_active_games=4000` + `max_batch_wait_ms=1` + `summary_every=200`。
   - **Search**：GPU `native_cuda_pool` + `compiled`（`native-cudagraph` + 持久化缓存 + `COMPILE_THREADS=4`）+ **`search_workers=12`** + `total_active_games=4000` + `max_batch_wait_ms=1` + `batch_buckets=[64,128,256,500]` + `candidate_buckets=[32,48,64]` + `summary_every=200`。

3. **离线训练（60k～104k 池）**：
   - `training_workers=4`、**`loader_workers=12`**、`validation_batch_size=2048`、`compile_training=false`（回退逐张量 `pin_memory`）。
   - 训练池缓存按池配（60k 池 `16384 MiB`、104k 池 `24576～28672 MiB`）；**`validation_cache_mib`** 60k 池设 **`4096`**、104k 池设 **`6144`**。
