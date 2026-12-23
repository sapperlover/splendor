# 2026-12-23：本地对局数据与权重全量 T7 归档及缓存清理

状态：**流式压缩、全包逐文件校验、本机释放、历史冷链接清理与本机最小保留校验均已完成**。因后续实验主要在云端执行，本批按用户授权将本机 `runs/`（仅保留 5 个最小测试/人机文件）与 `runtime/kirameki_suite_20261031` 共 235,498 个原件归档至 T7，校验通过后直接释放本机原件，不再在原地保留冷符号链接。

| 范围类别 | 文件数 | 有效载荷 GiB | 压缩前分配空间 GiB |
| --- | ---: | ---: | ---: |
| `runs/` 对局文件（`.npz`） | 129,912 | 7.0510 | 7.2991 |
| `runs/` 权重文件（`.pt`） | 473 | 3.4450 | 3.4472 |
| `runs/` 日志、评测与其他文件 | 95,123 | 5.4333 | 5.6463 |
| `runtime/kirameki_suite_20261031` 对局记录 | 9,990 | 0.2415 | 0.2626 |
| **合计** | **235,498** | **16.1708** | **16.6552** |

## 外盘身份与释放结果

- 包：`/media/lc/T7/splendor/archive-20261223.tar.zst`。
- 大小：10,588,981,289 字节（**9.8618 GiB**），旁有同名 `.sha256` 文件。
- SHA256：`5f2b9f5556571fa31b69d737f9c9c3998a88116c94f408e196303759d8fe0ecf`。
- GNU tar POSIX PAX 保留纳秒 mtime，`zstd -T4 -3` 直接流式写入 T7；本机没有暂存完整包。
- 全流逐一校验全部 235,505 个成员（235,498 原件 + 7 份批次元数据/SHA256SUMS）的路径、大小、SHA256 与纳秒 mtime，全部通过后才释放本机原件。
- 同步清理历史批次遗留在 `runs/`（318,932 条）与 `artifacts/`（170,323 条）的冷归档符号链接（合计释放 1.8664 GiB 分配空间），以及 `ladrilho/`（872 MiB）和 `runtime/` 下 238 个非归档临时实验/pytest/编译缓存目录。
- 本机仓库总占用由 26 GiB 降至 **1.6 GiB**，本机根分区可用空间由 1.9 GiB 恢复至 **26 GiB**。

## 本机保留最小集（满足人机对战与本地回归调试）

以下文件均保持本机原位并已通过释放前后 SHA-256 核验（共 416 个保留文件，全部 Git 纳管文档、报告、索引与源码未动）：

- `runs/5c_main_seed1/checkpoints/local_005000000_lifetime_005512112.pt`（3.5 MB，搜索/批处理单测依赖）
- `runs/az_loop_seed1/config.json`（历史配置兼容单测）
- `runs/entity_attention_policy140221_r31_r37_p60k_iteration_20261025/rounds/round-007/selfplay/games/game-000000.npz`（56 KB，`test_fast_collate.py` 单局样本）
- `runs/entity_attention_policy140221_r31_r37_p60k_iteration_20261025/rounds/round-012/checkpoints/final.pt`（9.1 MB，128×2 调试/人机权重）
- `runs/lambda161924_fpu_p60k_iteration_20261124/rounds/round-003/checkpoints/final.pt`（6.8 MB，128×2 λ 调试/人机权重）
- `runtime/kirameki_256x4_r36_s1024n4_fpu_20261208/`（54 MB，含 256×4 R36 `final.pt` 44 MB，单测、配置及人机对战使用）
- `runtime/kirameki_engine_20261208/`（55 MB，宝神/宝凰 `.wasm` + `.onnx` 引擎）
- `runtime/document_archive/`、`runtime/web_replays/`
- `play_checkpoints/` 已移除失效断链并接入上述可用本地权重相对链接，供 Web 前端人机对战直接加载。

## 恢复方式

完整解压到 `archive/20261223/` 并校验：

```bash
tar --zstd -xf '/media/lc/T7/splendor/archive-20261223.tar.zst' -C '/home/lc/下载/splendor'
cd '/home/lc/下载/splendor/archive/20261223'
sha256sum -c SHA256SUMS
```

按需恢复单个目录到原路径（使用 `--strip-components=2` 去掉 `archive/20261223/` 前缀）：

```bash
tar --zstd -xf '/media/lc/T7/splendor/archive-20261223.tar.zst' -C '/home/lc/下载/splendor' \
  --strip-components=2 'archive/20261223/runs/<run_name>'
```

## 记录文件

- [manifest.json](manifest.json)、[scope_summary.json](scope_summary.json)：归档范围、数量、载荷与分配字节数及清单 SHA。
- [external_verification.json](external_verification.json)、[completion.json](completion.json)：全包流式校验与实际释放统计。
- [run.py](run.py)：本批执行脚本（已完成，勿重复覆盖外盘包）。
- `files.jsonl.gz`、`retained_files.jsonl.gz`、`package_inventory.jsonl.gz`：本地压缩明细（按 `.gitignore` 忽略，不入 Git；前两份亦随包保存在 T7）。
