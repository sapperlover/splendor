"""Freeze the R32-R41 100k color-ablation pool and census its training cache.

The source is the cloud ``entity_attention_256x4_online_p60k_forever_20261203``
run.  Local collection rounds 031..040 correspond to zero-based data rounds
136..145.  For each round this script selects only the new 10k games from that
round's ``replay_snapshot.json`` and preserves their whole-game split, size,
mtime and snapshot identity.  It is CPU-only and never contacts the cloud.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np

from prepare_256x4_cloud_latest100k_20261130 import (
    MIB,
    REPO_ROOT,
    ROUND_GAMES,
    build_capacity,
    digest_json,
    publish,
    read_json,
    run_census,
    serialize_manifest,
    sha256_bytes,
    sha256_path,
)


RUN_ID = "entity_attention_256x4_online_p60k_forever_20261203"
DEFAULT_RUN_ROOT = Path("~/splendor-lambda-online/runs") / RUN_ID
DEFAULT_OUTPUT = REPO_ROOT / "runtime/entity_attention_256x4_color_ablation_20261211/pool"

LOCAL_ROUNDS = tuple(range(31, 41))
ROUND_OFFSET = 105
WINDOW_ZERO_BASED = tuple(local_round + ROUND_OFFSET for local_round in LOCAL_ROUNDS)
WINDOW_ABSOLUTE = tuple(round_index + 1 for round_index in WINDOW_ZERO_BASED)
POOL_GAMES = len(LOCAL_ROUNDS) * ROUND_GAMES
PROTOCOL = "color-ablation-100k-archive-pool-v1"

DEFAULT_CENSUS_WORKERS = 12
DEFAULT_PROGRESS_EVERY = 2000
DEFAULT_MARGIN_MIB = 1024
DEFAULT_ROUND_UP_MIB = 1024

REQUIRED_ROW_FIELDS = {
    "decision_count", "game_id", "mtime_ns", "path", "policy_samples",
    "round_index", "run_id", "size", "split",
}


def expected_run_id(local_round: int) -> str:
    return f"{RUN_ID}-round-{local_round:03d}"


def expected_game_path(parent: Path, local_round: int, game_id: int) -> Path:
    return parent / "rounds" / f"round-{local_round:03d}" / "selfplay" / "games" / f"game-{game_id:06d}.npz"


def validate_round_rows(parent: Path, local_round: int, round_index: int, rows) -> None:
    if len(rows) != ROUND_GAMES:
        raise ValueError(f"round {round_index} has {len(rows)} current-round rows, expected {ROUND_GAMES}")
    if {row.get("round_index") for row in rows} != {round_index}:
        raise ValueError(f"round {round_index} contains another round")
    if {row["game_id"] for row in rows} != set(range(ROUND_GAMES)):
        raise ValueError(f"round {round_index} game ids are not exactly 0..9999")
    run_id = expected_run_id(local_round)
    for row in rows:
        missing = REQUIRED_ROW_FIELDS - set(row)
        if missing:
            raise ValueError(f"round {round_index} game row is missing fields: {sorted(missing)}")
        game_id = row["game_id"]
        if row["run_id"] != run_id:
            raise ValueError(f"round {round_index} game {game_id} run_id mismatch")
        expected_path = expected_game_path(parent, local_round, game_id)
        if Path(row["path"]) != expected_path:
            raise ValueError(
                f"round {round_index} game {game_id} canonical path mismatch: "
                f"{row['path']} != {expected_path}"
            )
        if row["split"] not in ("train", "validation"):
            raise ValueError(f"round {round_index} game {game_id} split is invalid")
        if type(row["decision_count"]) is not int or row["decision_count"] <= 0:
            raise ValueError(f"round {round_index} game {game_id} decision_count is invalid")
        if type(row["policy_samples"]) is not int or not 0 <= row["policy_samples"] <= row["decision_count"]:
            raise ValueError(f"round {round_index} game {game_id} policy_samples is invalid")
        if type(row["size"]) is not int or row["size"] <= 0:
            raise ValueError(f"round {round_index} game {game_id} size is invalid")
        if type(row["mtime_ns"]) is not int or row["mtime_ns"] < 0:
            raise ValueError(f"round {round_index} game {game_id} mtime_ns is invalid")
        stat = expected_path.stat()
        if (stat.st_size, stat.st_mtime_ns) != (row["size"], row["mtime_ns"]):
            raise ValueError(f"round {round_index} game {game_id} archive size/mtime changed: {expected_path}")


def collect_pool(parent: Path):
    rows = []
    round_evidence = []
    for local_round, round_index in zip(LOCAL_ROUNDS, WINDOW_ZERO_BASED):
        round_root = parent / "rounds" / f"round-{local_round:03d}"
        snapshot_path = round_root / "replay_snapshot.json"
        if not snapshot_path.is_file():
            raise FileNotFoundError(snapshot_path)
        snapshot = read_json(snapshot_path)
        snapshot_body = dict(snapshot)
        claimed_digest = snapshot_body.pop("digest", None)
        if claimed_digest != digest_json(snapshot_body):
            raise ValueError(f"round {round_index} replay snapshot digest mismatch")
        snapshot_games = snapshot.get("games")
        if not isinstance(snapshot_games, list):
            raise ValueError(f"round {round_index} replay snapshot has no games")

        round_rows = [dict(row) for row in snapshot_games if row.get("round_index") == round_index]
        validate_round_rows(parent, local_round, round_index, round_rows)
        round_rows.sort(key=lambda row: row["game_id"])
        rows.extend(round_rows)
        round_evidence.append({
            "local_round": local_round,
            "round_index": round_index,
            "absolute_round": round_index + 1,
            "snapshot": {
                "path": str(snapshot_path),
                "sha256": sha256_path(snapshot_path),
                "digest": claimed_digest,
            },
            "snapshot_games": len(snapshot_games),
            "current_round_games": len(round_rows),
        })

    keys = [(row["round_index"], row["game_id"]) for row in rows]
    paths = [str(Path(row["path"])) for row in rows]
    if len(rows) != POOL_GAMES:
        raise ValueError(f"frozen pool has {len(rows)} games, expected {POOL_GAMES}")
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate (round_index, game_id) in frozen pool")
    if len(set(paths)) != len(paths):
        raise ValueError("duplicate archive path in frozen pool")

    round_counts = {str(round_index): 0 for round_index in WINDOW_ZERO_BASED}
    for row in rows:
        round_counts[str(row["round_index"])] += 1
    if any(count != ROUND_GAMES for count in round_counts.values()):
        raise ValueError("frozen pool round counts differ from 10000 games per round")
    expected_paths = [
        str(expected_game_path(parent, local_round, game_id))
        for local_round in LOCAL_ROUNDS
        for game_id in range(ROUND_GAMES)
    ]
    if paths != expected_paths:
        raise ValueError("frozen pool path order/content differs from the fixed R32-R41 window")

    split_stats = {}
    for split in ("train", "validation"):
        selected = [row for row in rows if row["split"] == split]
        split_stats[split] = {
            "games": len(selected),
            "positions": sum(row["decision_count"] for row in selected),
            "policy_positions": sum(row["policy_samples"] for row in selected),
        }
    core = {
        "protocol": PROTOCOL,
        "run_id": RUN_ID,
        "run_root": str(parent),
        "window": {
            "labels": [f"R{local_round + 1}" for local_round in LOCAL_ROUNDS],
            "local_rounds": list(LOCAL_ROUNDS),
            "zero_based_rounds": list(WINDOW_ZERO_BASED),
            "absolute_rounds": list(WINDOW_ABSOLUTE),
            "games_per_round": ROUND_GAMES,
            "games": POOL_GAMES,
        },
        "round_counts": round_counts,
        "rounds": round_evidence,
        "row_stats": {
            "games": len(rows),
            "archive_disk_bytes": sum(row["size"] for row in rows),
            "splits": split_stats,
        },
        "checks": {
            "rounds": len(LOCAL_ROUNDS),
            "games": len(rows),
            "snapshot_digests_verified": True,
            "round_game_ids_0_to_9999": True,
            "run_ids_verified": True,
            "canonical_paths_verified": True,
            "archive_size_mtime_verified": True,
            "whole_game_splits_preserved": True,
        },
        "source_policy": "R32-R41 current-round games from replay snapshots; no relabeling or resplit",
    }
    core["pool_core_sha256"] = digest_json(core)
    return rows, core


def capacity_args():
    return SimpleNamespace(
        margin_mib=DEFAULT_MARGIN_MIB,
        round_up_mib=DEFAULT_ROUND_UP_MIB,
        cache_mib=None,
        validation_cache_mib=None,
    )


def execution_identity():
    files = (
        "src/splendor/compact_game_cache.py",
        "src/splendor/selfplay_data.py",
        "src/splendor/offline_outcome.py",
        "src/splendor/value_outcome.py",
    )
    try:
        git_head = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, check=True, capture_output=True, text=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        git_head = None
    script = Path(__file__).resolve()
    return {
        "repo_root": str(REPO_ROOT),
        "git_head": git_head,
        "script": str(script),
        "script_sha256": sha256_path(script),
        "source_sha256": {name: sha256_path(REPO_ROOT / name) for name in files},
        "python": sys.version,
        "numpy": np.__version__,
    }


def summarize_result(result):
    return {
        "status": result["status"],
        "output": result["output"],
        "manifest": result["manifest"],
        "manifest_sha256": result["manifest_sha256"],
        "games": result["games"],
        "round_counts": result["round_counts"],
        "cache_mib": result["cache_mib"],
        "validation_cache_mib": result["validation_cache_mib"],
        "train_required_mib": result["capacity"]["train"]["required_mib"],
        "validation_required_mib": result["capacity"]["validation"]["required_mib"],
    }


def result_from_identity(identity, output: Path, *, reused: bool):
    result = dict(identity)
    result.update({
        "status": "reused" if reused else identity["status"],
        "output": str(output),
        "manifest": str(output / "pool_games.jsonl"),
        "identity": str(output / "pool_identity.json"),
    })
    return result


def verify_existing(output: Path, rows, core, expected_manifest: bytes, expected_manifest_sha256: str):
    manifest_path = output / "pool_games.jsonl"
    identity_path = output / "pool_identity.json"
    if not output.is_dir():
        raise FileNotFoundError(output)
    if not manifest_path.is_file() or not identity_path.is_file():
        raise ValueError("existing pool output is incomplete")
    actual_manifest = manifest_path.read_bytes()
    if actual_manifest != expected_manifest:
        raise ValueError(
            f"existing pool differs: manifest SHA {sha256_bytes(actual_manifest)} "
            f"!= expected {expected_manifest_sha256}"
        )
    identity = read_json(identity_path)
    if identity.get("protocol") != PROTOCOL:
        raise ValueError("existing pool protocol differs")
    if identity.get("manifest_sha256") != expected_manifest_sha256:
        raise ValueError("existing pool identity manifest_sha256 differs")
    if identity.get("pool_core_sha256") != core["pool_core_sha256"]:
        raise ValueError("existing pool identity source/window digest differs")
    if identity.get("games") != POOL_GAMES:
        raise ValueError("existing pool identity does not contain exactly 100000 games")
    if identity.get("round_counts") != core["round_counts"]:
        raise ValueError("existing pool identity round_counts differ")
    capacity = identity.get("capacity", {})
    if capacity.get("status") != "complete":
        raise ValueError("existing pool capacity census is not complete")
    if capacity.get("train", {}).get("required_bytes", float("inf")) > identity["cache_mib"] * MIB:
        raise ValueError("existing cache_mib is below the recorded exact train requirement")
    if capacity.get("validation", {}).get("required_bytes", float("inf")) > identity["validation_cache_mib"] * MIB:
        raise ValueError("existing validation_cache_mib is below the recorded exact validation requirement")
    for split, expected in core["row_stats"]["splits"].items():
        recorded = identity.get("splits", {}).get(split, {})
        for field, value in expected.items():
            if recorded.get(field) != value:
                raise ValueError(f"existing pool {split} {field} differs")
    return identity


def prepare_pool(parent: Path, output: Path, loader_workers: int) -> dict:
    if type(loader_workers) is not int or loader_workers < 1:
        raise ValueError("loader_workers must be a positive integer")
    parent = Path(parent).expanduser().resolve()
    output = Path(output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    rows, core = collect_pool(parent)
    manifest = serialize_manifest(rows)
    manifest_sha256 = sha256_bytes(manifest)
    if output.exists():
        identity = verify_existing(output, rows, core, manifest, manifest_sha256)
        return result_from_identity(identity, output, reused=True)

    census = run_census(rows, loader_workers, DEFAULT_PROGRESS_EVERY)
    args = capacity_args()
    capacity = build_capacity(census, args)
    identity = dict(core)
    identity.update({
        "status": "frozen",
        "manifest": str(output / "pool_games.jsonl"),
        "manifest_sha256": manifest_sha256,
        "manifest_bytes": len(manifest),
        "games": len(rows),
        "cache_mib": capacity["cache_mib"],
        "validation_cache_mib": capacity["validation_cache_mib"],
        "splits": census["splits"],
        "census": census,
        "capacity": capacity,
        "execution": execution_identity(),
    })
    publish(output, rows, identity)
    return result_from_identity(identity, output, reused=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", nargs="?", choices=("prepare", "check"), default="prepare")
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=DEFAULT_CENSUS_WORKERS)
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    if args.phase == "check" and not output.exists():
        raise FileNotFoundError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with (output.parent / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        result = prepare_pool(args.run_root, args.output, args.workers)
    print(json.dumps(summarize_result(result), ensure_ascii=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
