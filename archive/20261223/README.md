# 2026-12-23 本地对局数据与权重全量外置归档

按用户授权将本机 `runs/`（保留 5 个最小测试/人机文件）及 `runtime/kirameki_suite_20261031` 共 235498 个原件流式归档至 `/media/lc/T7/splendor/archive-20261223.tar.zst`，逐文件核验大小、SHA256 与纳秒 mtime 后释放本机原件，不再在原地保留冷符号链接。

完整逐文件清单见 `files.jsonl.gz`；最终校验与释放结果见 `artifacts/repository_archive_20261223/completion.json`。

## 恢复方式

全量解压到 `archive/20261223/` 并校验：

```bash
tar --zstd -xf '/media/lc/T7/splendor/archive-20261223.tar.zst' -C '/home/lc/下载/splendor'
cd archive/20261223
sha256sum -c SHA256SUMS
```

如需恢复到原路径（例如按需恢复某个 run），可用 `--strip-components=2` 直接解包指定成员：

```bash
tar --zstd -xf '/media/lc/T7/splendor/archive-20261223.tar.zst' -C '/home/lc/下载/splendor' --strip-components=2 'archive/20261223/runs/<run_name>'
```
