# Kirameki 宝神／宝凰离线固定配对评测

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
ssh -p 20414 u2023212739@10.160.17.102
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

- Kirameki 固定配对使用逐局调度，CUDA pool 尚未接入。WASM CPU 与 WebGPU 的 ONNX 数值和搜索轨迹允许出现差异，正式结果应记录后端和设备。
- 没有实现网站墙钟 ponder 的逐位等价；`fixed_simulations` 只是可复现的额外预算，必须在报告里保留该口径。
- 网站 `max-turns`、`timeout`、`resign` 不当作正常规则终局；出现时会以工程截断记录并需要人工检查。
- 多 worker 的 Node 进程常驻和 pair 级别恢复沿用现有进程池；未做 2000 pair 级本机吞吐验收。
