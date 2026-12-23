"""User-approved 2026-12-23 local runs/suite archive to T7, verify, then release."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from decimal import Decimal
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import tarfile
import time
from zoneinfo import ZoneInfo

ART = Path(__file__).resolve().parent
ROOT = ART.parents[1]
STAGE = ROOT / "archive/20261223"
RUNTIME_TMP = ROOT / "runtime/repository_archive_20261223"
TARGET = Path("/media/lc/T7/splendor/archive-20261223.tar.zst")
PARTIAL = TARGET.with_name(TARGET.name + ".partial")

# Local minimal keep-set inside runs/ (unit tests + lightweight 128x2 debug/play checkpoints)
RETAINED_RUNS_PATHS = {
    "runs/5c_main_seed1/checkpoints/local_005000000_lifetime_005512112.pt",
    "runs/az_loop_seed1/config.json",
    "runs/entity_attention_policy140221_r31_r37_p60k_iteration_20261025/rounds/round-007/selfplay/games/game-000000.npz",
    "runs/entity_attention_policy140221_r31_r37_p60k_iteration_20261025/rounds/round-012/checkpoints/final.pt",
    "runs/lambda161924_fpu_p60k_iteration_20261124/rounds/round-003/checkpoints/final.pt",
}

# Local runtime paths to verify untouched (human-vs-AI, Kirameki engine, docs, replays)
RETAINED_RUNTIME_DIRS = [
    "runtime/kirameki_engine_20261208",
    "runtime/kirameki_256x4_r36_s1024n4_fpu_20261208",
    "runtime/document_archive",
    "runtime/web_replays",
]


def now() -> str:
    return datetime.now(ZoneInfo("Asia/Singapore")).isoformat()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_rows(path: Path, entries: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for row in entries:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def read_rows(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def record_one(item: tuple[Path, str]) -> dict:
    path, category = item
    st = path.lstat()
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"Expected regular file: {path}")
    if st.st_nlink != 1:
        raise ValueError(f"Unexpected hardlink count ({st.st_nlink}): {path}")
    rel = str(path.relative_to(ROOT))
    digest = sha256_file(path)
    after = path.lstat()
    if (st.st_size, st.st_mtime_ns, st.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino):
        raise ValueError(f"File changed during hashing: {path}")
    return {
        "path": rel,
        "category": category,
        "size": st.st_size,
        "allocated_bytes": st.st_blocks * 512,
        "mtime_ns": st.st_mtime_ns,
        "inode": [st.st_dev, st.st_ino],
        "sha256": digest,
        "archive_member": f"archive/20261223/{rel}",
    }


def unchanged(row: dict, *, content: bool = True) -> None:
    p = ROOT / row["path"]
    st = p.lstat()
    if (
        not stat.S_ISREG(st.st_mode)
        or (st.st_size, st.st_mtime_ns, [st.st_dev, st.st_ino])
        != (row["size"], row["mtime_ns"], row["inode"])
    ):
        raise ValueError(f"Metadata changed: {p}")
    if content and sha256_file(p) != row["sha256"]:
        raise ValueError(f"SHA256 changed: {p}")


def regular_files(root: Path):
    if not root.exists():
        return
    for dp, ds, fs in os.walk(root, followlinks=False):
        ds[:] = sorted(d for d in ds if not (Path(dp) / d).is_symlink())
        for name in sorted(fs):
            p = Path(dp) / name
            try:
                st = p.lstat()
            except FileNotFoundError:
                continue
            if stat.S_ISREG(st.st_mode):
                yield p


def git_tracked_set() -> set[str]:
    raw = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode("utf-8")
    return {x for x in raw.split("\0") if x}


def collect_candidates() -> list[tuple[Path, str]]:
    tracked = git_tracked_set()
    items: list[tuple[Path, str]] = []

    for p in regular_files(ROOT / "runs"):
        rel = str(p.relative_to(ROOT))
        if rel in RETAINED_RUNS_PATHS:
            continue
        if p.suffix == ".lock" or p.name.endswith(".lock"):
            continue
        if rel in tracked:
            raise ValueError(f"Refusing to archive git-tracked file: {rel}")
        if p.suffix == ".npz":
            cat = "runs_games_npz"
        elif p.suffix in (".pt", ".pth"):
            cat = "runs_checkpoints_pt"
        else:
            cat = "runs_logs_evals_other"
        items.append((p, cat))

    suite_dir = ROOT / "runtime/kirameki_suite_20261031"
    for p in regular_files(suite_dir):
        rel = str(p.relative_to(ROOT))
        if p.suffix == ".lock" or p.name.endswith(".lock"):
            continue
        if rel in tracked:
            raise ValueError(f"Refusing to archive git-tracked file: {rel}")
        items.append((p, "runtime_kirameki_suite"))

    items.sort(key=lambda x: str(x[0].relative_to(ROOT)))
    return items


def collect_retained() -> list[tuple[Path, str]]:
    items: list[tuple[Path, str]] = []
    for rel in sorted(RETAINED_RUNS_PATHS):
        p = ROOT / rel
        if not p.is_file() or p.is_symlink():
            raise ValueError(f"Required retained file missing or symlink: {rel}")
        items.append((p, "retained_runs_minimal"))
    for d in RETAINED_RUNTIME_DIRS:
        for p in regular_files(ROOT / d):
            items.append((p, "retained_runtime_minimal"))
    items.sort(key=lambda x: str(x[0].relative_to(ROOT)))
    return items


def plan() -> None:
    if (ART / "manifest.json").exists() or STAGE.exists():
        raise ValueError("Refusing to overwrite an existing 20261223 batch plan")

    candidates = collect_candidates()
    retained = collect_retained()
    print(f"Hashing {len(candidates)} candidate files and {len(retained)} retained files...", flush=True)

    entries: list[dict] = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, row in enumerate(pool.map(record_one, candidates, chunksize=64), 1):
            entries.append(row)
            if i % 25000 == 0:
                print(f"  hashed candidates {i}/{len(candidates)}", flush=True)

    retained_rows: list[dict] = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for row in pool.map(record_one, retained, chunksize=16):
            row.pop("archive_member", None)
            retained_rows.append(row)

    cand_set = {r["path"] for r in entries}
    ret_set = {r["path"] for r in retained_rows}
    if cand_set & ret_set:
        raise ValueError("Candidate set overlaps retained files")

    write_rows(ART / "files.jsonl.gz", entries)
    write_rows(ART / "retained_files.jsonl.gz", retained_rows)

    categories = sorted({r["category"] for r in entries})
    summary = {
        cat: {
            "files": sum(1 for r in entries if r["category"] == cat),
            "payload_bytes": sum(r["size"] for r in entries if r["category"] == cat),
            "allocated_bytes": sum(r["allocated_bytes"] for r in entries if r["category"] == cat),
        }
        for cat in categories
    }
    write_json(ART / "scope_summary.json", summary)

    manifest = {
        "status": "planned",
        "created_at": now(),
        "repository": str(ROOT),
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "runner_sha256": sha256_file(Path(__file__)),
        "external_archive": str(TARGET),
        "archive_root": "archive/20261223",
        "scope": (
            "Full local runs/ game data, checkpoints, and run logs/evals (excluding 5 minimal "
            "retained local test/play files) plus runtime/kirameki_suite_20261031. "
            "Original files removed after full SHA256/mtime stream verification without creating "
            "new cold symlinks; existing cold symlinks under runs/ and artifacts/ cleaned."
        ),
        "categories": {cat: summary[cat]["files"] for cat in categories},
        "total_files": len(entries),
        "retained_files": len(retained_rows),
        "allocated_bytes_to_release": sum(r["allocated_bytes"] for r in entries),
        "payload_bytes": sum(r["size"] for r in entries),
        "records": {
            n: {"path": n, "sha256": sha256_file(ART / n)}
            for n in ("files.jsonl.gz", "retained_files.jsonl.gz", "scope_summary.json")
        },
    }
    write_json(ART / "manifest.json", manifest)

    STAGE.mkdir(parents=True)
    for name in (*manifest["records"], "manifest.json", "run.py"):
        shutil.copy2(ART / name, STAGE / name)
    with (STAGE / "SHA256SUMS").open("w", encoding="utf-8") as f:
        for r in entries:
            f.write(f"{r['sha256']}  {r['path']}\n")
    (STAGE / "README.md").write_text(
        "# 2026-12-23 本地对局数据与权重全量外置归档\n\n"
        f"按用户授权将本机 `runs/`（保留 5 个最小测试/人机文件）及 `runtime/kirameki_suite_20261031` "
        f"共 {len(entries)} 个原件流式归档至 `{TARGET}`，逐文件核验大小、SHA256 与纳秒 mtime 后释放本机原件，"
        "不再在原地保留冷符号链接。\n\n"
        "完整逐文件清单见 `files.jsonl.gz`；最终校验与释放结果见 "
        "`artifacts/repository_archive_20261223/completion.json`。\n\n"
        "## 恢复方式\n\n"
        "全量解压到 `archive/20261223/` 并校验：\n\n"
        "```bash\n"
        f"tar --zstd -xf '{TARGET}' -C '{ROOT}'\n"
        "cd archive/20261223\n"
        "sha256sum -c SHA256SUMS\n"
        "```\n\n"
        "如需恢复到原路径（例如按需恢复某个 run），可用 `--strip-components=2` 直接解包指定成员：\n\n"
        "```bash\n"
        f"tar --zstd -xf '{TARGET}' -C '{ROOT}' --strip-components=2 "
        "'archive/20261223/runs/<run_name>'\n"
        "```\n",
        encoding="utf-8",
    )

    package = [
        {
            "path": r["archive_member"],
            "size": r["size"],
            "mtime_ns": r["mtime_ns"],
            "sha256": r["sha256"],
        }
        for r in entries
    ]
    for p in sorted(STAGE.iterdir()):
        if p.is_file():
            st = p.stat()
            package.append(
                {
                    "path": str(p.relative_to(ROOT)),
                    "size": st.st_size,
                    "mtime_ns": st.st_mtime_ns,
                    "sha256": sha256_file(p),
                }
            )
    write_rows(ART / "package_inventory.jsonl.gz", package)
    write_json(
        ART / "package_identity.json",
        {
            "manifest_sha256": sha256_file(ART / "manifest.json"),
            "inventory_sha256": sha256_file(ART / "package_inventory.jsonl.gz"),
        },
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


def validated_manifest() -> dict:
    identity = read_json(ART / "package_identity.json")
    if (
        sha256_file(ART / "manifest.json") != identity["manifest_sha256"]
        or sha256_file(ART / "package_inventory.jsonl.gz") != identity["inventory_sha256"]
    ):
        raise ValueError("Frozen manifest/inventory changed")
    m = read_json(ART / "manifest.json")
    if sha256_file(Path(__file__)) != m["runner_sha256"]:
        raise ValueError("Archive runner changed after planning")
    for row in m["records"].values():
        if sha256_file(ART / row["path"]) != row["sha256"]:
            raise ValueError(f"Frozen per-file manifest changed: {row['path']}")
    return m


def validate_retained() -> None:
    for row in read_rows(ART / "retained_files.jsonl.gz"):
        unchanged(row, content=True)


def verify_tar(path: Path) -> dict:
    expected = {r["path"]: r for r in read_rows(ART / "package_inventory.jsonl.gz")}
    seen: set[str] = set()
    proc = subprocess.Popen(["zstd", "-q", "-d", "-c", str(path)], stdout=subprocess.PIPE)
    assert proc.stdout is not None
    try:
        with tarfile.open(fileobj=proc.stdout, mode="r|") as archive:
            for member in archive:
                if not member.isfile() or member.name not in expected or member.name in seen:
                    raise ValueError(f"Unexpected archive member: {member.name}")
                row = expected[member.name]
                ns = int(Decimal(member.pax_headers.get("mtime", str(member.mtime))) * 10**9)
                if member.size != row["size"] or ns != row["mtime_ns"]:
                    raise ValueError(
                        f"Archive size/mtime mismatch for {member.name}: "
                        f"got ({member.size}, {ns}) expected ({row['size']}, {row['mtime_ns']})"
                    )
                digest = hashlib.sha256()
                handle = archive.extractfile(member)
                assert handle is not None
                for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
                    digest.update(block)
                if digest.hexdigest() != row["sha256"]:
                    raise ValueError(f"Archive SHA mismatch: {member.name}")
                seen.add(member.name)
                if len(seen) % 25000 == 0:
                    print(f"  verified external files {len(seen)}/{len(expected)}", flush=True)
        for _ in iter(lambda: proc.stdout.read(4 * 1024 * 1024), b""):
            pass
        if proc.wait() != 0 or seen != set(expected):
            raise ValueError(f"Incomplete archive: seen={len(seen)}, expected={len(expected)}")
    finally:
        proc.stdout.close()
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    return {
        "regular_files": len(seen),
        "all_sha256_match": True,
        "all_nanosecond_mtime_preserved": True,
    }


def export() -> None:
    m = validated_manifest()
    if (
        m["status"] != "planned"
        or TARGET.exists()
        or PARTIAL.exists()
        or TARGET.with_name(TARGET.name + ".sha256").exists()
    ):
        raise ValueError("Refusing to overwrite existing archive/partial/checksum")
    if not Path("/media/lc/T7").is_mount() or TARGET.parent.stat().st_dev == ROOT.stat().st_dev:
        raise ValueError("T7 must be mounted on a different filesystem")
    if shutil.disk_usage(TARGET.parent).free <= m["payload_bytes"]:
        raise ValueError("Insufficient T7 free space")

    entries = read_rows(ART / "files.jsonl.gz")
    for row in entries:
        unchanged(row, content=False)
    validate_retained()

    RUNTIME_TMP.mkdir(parents=True, exist_ok=True)
    listing = RUNTIME_TMP / "files.nul"
    paths = [r["path"] for r in entries] + [
        str(p.relative_to(ROOT)) for p in sorted(STAGE.iterdir()) if p.is_file()
    ]
    listing.write_bytes(b"".join(p.encode("utf-8") + b"\0" for p in paths))

    started = time.monotonic()
    write_json(ART / "export_state.json", {"status": "compressing", "started_at": now(), "partial": str(PARTIAL)})
    with PARTIAL.open("xb") as output:
        packer = subprocess.Popen(
            [
                "tar",
                "--format=pax",
                "--pax-option=delete=atime,delete=ctime",
                "--transform=s,^runs/,archive/20261223/runs/,",
                "--transform=s,^runtime/,archive/20261223/runtime/,",
                "-C",
                str(ROOT),
                "--null",
                "--verbatim-files-from",
                "--no-recursion",
                "-T",
                str(listing),
                "-cf",
                "-",
            ],
            stdout=subprocess.PIPE,
        )
        compressor = subprocess.Popen(["zstd", "-q", "-T4", "-3", "-c"], stdin=packer.stdout, stdout=output)
        assert packer.stdout is not None
        packer.stdout.close()
        zcode, tcode = compressor.wait(), packer.wait()
        if zcode or tcode:
            raise RuntimeError(f"tar/zstd exit codes: tar={tcode}, zstd={zcode}")
        output.flush()
        os.fsync(output.fileno())

    write_json(ART / "export_state.json", {"status": "verifying", "updated_at": now(), "partial": str(PARTIAL)})
    print(f"Compressed {PARTIAL.stat().st_size} bytes; verifying full external stream...", flush=True)
    result = verify_tar(PARTIAL)
    digest = sha256_file(PARTIAL)
    PARTIAL.rename(TARGET)
    with TARGET.with_name(TARGET.name + ".sha256").open("x", encoding="utf-8") as f:
        f.write(f"{digest}  {TARGET.name}\n")
        f.flush()
        os.fsync(f.fileno())
    result.update(
        {
            "status": "verified_external_local_originals_retained",
            "verified_at": now(),
            "target": str(TARGET),
            "size": TARGET.stat().st_size,
            "sha256": digest,
            "seconds": round(time.monotonic() - started, 2),
        }
    )
    write_json(ART / "external_verification.json", result)
    write_json(ART / "export_state.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


def prune_empty_dirs(root: Path, protected_dirs: set[Path] | None = None) -> int:
    removed = 0
    protected_dirs = protected_dirs or set()
    if not root.exists():
        return 0
    for dp, ds, fs in os.walk(root, topdown=False, followlinks=False):
        p = Path(dp)
        if p == root or p in protected_dirs:
            continue
        try:
            if not any(p.iterdir()):
                p.rmdir()
                removed += 1
        except OSError:
            pass
    return removed


def release() -> None:
    m = validated_manifest()
    v = read_json(ART / "external_verification.json")
    if m["status"] != "planned" or v["status"] != "verified_external_local_originals_retained":
        raise ValueError("No verified external archive awaiting release")

    validate_retained()
    tracked = git_tracked_set()
    entries = read_rows(ART / "files.jsonl.gz")
    for row in entries:
        unchanged(row, content=False)

    free_before = shutil.disk_usage(ROOT).free

    # 1. Remove archived regular files (no cold symlinks left behind)
    removed_regular = 0
    for i, row in enumerate(entries, 1):
        p = ROOT / row["path"]
        p.unlink()
        removed_regular += 1
        if i % 50000 == 0:
            print(f"  removed archived originals {i}/{len(entries)}", flush=True)

    # 2. Remove old cold symlinks under runs/ and artifacts/ pointing to archive/
    removed_symlinks = {"runs": 0, "artifacts": 0}
    removed_symlink_bytes = 0
    for top in ("runs", "artifacts"):
        base = ROOT / top
        for dp, ds, fs in os.walk(base, followlinks=False):
            for name in fs:
                p = Path(dp) / name
                st = p.lstat()
                if not stat.S_ISLNK(st.st_mode):
                    continue
                rel = str(p.relative_to(ROOT))
                if rel in tracked:
                    continue
                link_target = os.readlink(p)
                if "archive/" in link_target:
                    removed_symlink_bytes += st.st_blocks * 512
                    p.unlink()
                    removed_symlinks[top] += 1

    # 3. Also remove leftover .lock files in runs/ and prune empty directories
    for dp, ds, fs in os.walk(ROOT / "runs", followlinks=False):
        for name in fs:
            if name.endswith(".lock"):
                p = Path(dp) / name
                if str(p.relative_to(ROOT)) not in tracked and not p.is_symlink():
                    p.unlink()
    pruned_runs = prune_empty_dirs(ROOT / "runs")
    pruned_artifacts = prune_empty_dirs(ROOT / "artifacts")

    # 4. Remove local uncompressed staging SHA256SUMS (already inside T7 tar.zst) & temp dir
    for extra in (STAGE / "SHA256SUMS", STAGE / "files.jsonl.gz", STAGE / "retained_files.jsonl.gz"):
        if extra.exists():
            extra.unlink()
    if RUNTIME_TMP.exists():
        shutil.rmtree(RUNTIME_TMP)
    suite_dir = ROOT / "runtime/kirameki_suite_20261031"
    if suite_dir.exists():
        prune_empty_dirs(suite_dir)
        try:
            suite_dir.rmdir()
        except OSError:
            pass

    validate_retained()

    free_after = shutil.disk_usage(ROOT).free
    result = {
        "status": "complete",
        "completed_at": now(),
        "external_archive": str(TARGET),
        "external_size": v["size"],
        "external_sha256": v["sha256"],
        "externalized_regular_files": removed_regular,
        "categories": m["categories"],
        "removed_original_allocated_bytes": m["allocated_bytes_to_release"],
        "new_cold_symlinks_created": 0,
        "cleaned_old_cold_symlinks": removed_symlinks,
        "cleaned_old_cold_symlink_allocated_bytes": removed_symlink_bytes,
        "pruned_empty_dirs": {"runs": pruned_runs, "artifacts": pruned_artifacts},
        "observed_local_free_delta": free_after - free_before,
        "retained_files_verified": m["retained_files"],
    }
    write_json(ART / "completion.json", result)
    m.update(
        {
            "status": "externalized",
            "completed_at": result["completed_at"],
            "external_sha256": v["sha256"],
            "external_size": v["size"],
        }
    )
    write_json(ART / "manifest.json", m)
    shutil.copy2(ART / "completion.json", STAGE / "completion.json")
    shutil.copy2(ART / "manifest.json", STAGE / "manifest.json")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("plan", "export", "release"))
    args = parser.parse_args()
    {"plan": plan, "export": export, "release": release}[args.phase]()


if __name__ == "__main__":
    main()
