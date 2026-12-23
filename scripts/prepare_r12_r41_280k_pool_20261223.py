#!/usr/bin/env python3
"""Freeze the R12-R41 ~280k pool (270k train + original R32-R41 10k val) and census its cache.

Source: cloud ``entity_attention_256x4_online_p60k_forever_20261203`` rounds 011..040
(zero-based data rounds 116..145, absolute rounds 117..146).
- Rounds 011..030 (R12-R31): keep only the ``train`` split (~180k games).
- Rounds 031..040 (R32-R41): keep both ``train`` and ``validation`` splits (100k games),
  preserving the exact R32-R41 validation population for apple-to-apple holdout KL/MSE.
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

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from prepare_256x4_cloud_latest100k_20261130 import (
    MIB,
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
from prepare_256x4_color_ablation_20261211 import (
    ROUND_OFFSET,
    RUN_ID,
    expected_game_path,
    validate_round_rows,
)


DEFAULT_RUN_ROOT = REPO_ROOT / "runs" / RUN_ID
DEFAULT_OUTPUT = REPO_ROOT / "runs/scale_r12_r41_280k_20261223/pool"

LOCAL_ROUNDS = tuple(range(11, 41))
VALIDATION_LOCAL_ROUNDS = frozenset(range(31, 41))
WINDOW_ZERO_BASED = tuple(local_round + ROUND_OFFSET for local_round in LOCAL_ROUNDS)
WINDOW_ABSOLUTE = tuple(round_index + 1 for round_index in WINDOW_ZERO_BASED)
PROTOCOL = "scale-r12-r41-280k-archive-pool-v1"

DEFAULT_CENSUS_WORKERS = 8
DEFAULT_PROGRESS_EVERY = 5000
DEFAULT_MARGIN_MIB = 1024
DEFAULT_ROUND_UP_MIB = 512


def collect_pool(parent: Path):
    rows = []
    round_evidence = []
    round_counts: dict[str, int] = {}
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

        keep_validation = local_round in VALIDATION_LOCAL_ROUNDS
        kept_rows = round_rows if keep_validation else [row for row in round_rows if row["split"] == "train"]
        if not kept_rows:
            raise ValueError(f"round {round_index} has no kept rows")
        round_counts[str(round_index)] = len(kept_rows)
        rows.extend(kept_rows)
        round_evidence.append({
            "local_round": local_round,
            "round_index": round_index,
            "absolute_round": round_index + 1,
            "keep_validation": keep_validation,
            "snapshot": {
                "path": str(snapshot_path),
                "sha256": sha256_path(snapshot_path),
                "digest": claimed_digest,
            },
            "snapshot_games": len(snapshot_games),
            "current_round_games": len(round_rows),
            "kept_games": len(kept_rows),
        })

    keys = [(row["round_index"], row["game_id"]) for row in rows]
    paths = [str(Path(row["path"])) for row in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate (round_index, game_id) in frozen pool")
    if len(set(paths)) != len(paths):
        raise ValueError("duplicate archive path in frozen pool")

    expected_paths = [
        str(expected_game_path(parent, row["round_index"] - ROUND_OFFSET, row["game_id"]))
        for row in rows
    ]
    if paths != expected_paths:
        raise ValueError("frozen pool paths differ from canonical archive paths")

    split_stats = {}
    for split in ("train", "validation"):
        selected = [row for row in rows if row["split"] == split]
        split_stats[split] = {
            "games": len(selected),
            "positions": sum(row["decision_count"] for row in selected),
            "policy_positions": sum(row["policy_samples"] for row in selected),
        }
    if split_stats["validation"]["games"] <= 0:
        raise ValueError("frozen pool has no validation games")
    val_rounds = {row["round_index"] - ROUND_OFFSET for row in rows if row["split"] == "validation"}
    if val_rounds != VALIDATION_LOCAL_ROUNDS:
        raise ValueError(f"validation split rounds mismatch: {sorted(val_rounds)}")

    core = {
        "protocol": PROTOCOL,
        "run_id": RUN_ID,
        "run_root": str(parent),
        "window": {
            "labels": [f"R{local_round + 1}" for local_round in LOCAL_ROUNDS],
            "local_rounds": list(LOCAL_ROUNDS),
            "validation_local_rounds": sorted(VALIDATION_LOCAL_ROUNDS),
            "zero_based_rounds": list(WINDOW_ZERO_BASED),
            "absolute_rounds": list(WINDOW_ABSOLUTE),
            "source_games_per_round": ROUND_GAMES,
            "games": len(rows),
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
            "validation_restricted_to_r32_r41": True,
        },
        "source_policy": (
            "R12-R31 train split only + R32-R41 train & validation splits from p60k_forever "
            "replay snapshots; no relabeling or resplit"
        ),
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
        "train_games": result["splits"]["train"]["games"],
        "validation_games": result["splits"]["validation"]["games"],
        "train_positions": result["splits"]["train"]["positions"],
        "validation_positions": result["splits"]["validation"]["positions"],
        "cache_mib": result["cache_mib"],
        "validation_cache_mib": result["validation_cache_mib"],
        "combined_cache_mib": result["capacity"]["combined_cache_mib"],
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
    if identity.get("games") != len(rows):
        raise ValueError("existing pool identity games count differs")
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
    capacity = build_capacity(census, capacity_args())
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
