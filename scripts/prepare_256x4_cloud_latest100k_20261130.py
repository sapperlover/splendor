"""Freeze the latest complete 100k cloud self-play pool and census its cache.

The fixed window is local collection rounds round-002..011, i.e. zero-based
``round_index=95..104`` and absolute rounds 96..105.  This script only reads
archives.  It does not load a model, allocate a training arena, use CUDA, or
generate formal lambda labels.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid
from collections import Counter

import numpy as np

from splendor.compact_game_cache import DictionaryArray, compact
from splendor.selfplay_data import load_game, validate_game_arrays


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN_ROOT = Path("/home/lc/下载/splendor/runs/lambda161924_fpu_p60k_iteration_20261124")
DEFAULT_OUTPUT = REPO_ROOT / "runtime/entity_attention_256x4_cloud_latest100k_20261130/pool"

LOCAL_ROUNDS = tuple(range(2, 12))
ROUND_INDEX = {local_round: 93 + local_round for local_round in LOCAL_ROUNDS}
WINDOW_ZERO_BASED = tuple(ROUND_INDEX[local_round] for local_round in LOCAL_ROUNDS)
WINDOW_ABSOLUTE = tuple(round_index + 1 for round_index in WINDOW_ZERO_BASED)
ROUND_GAMES = 10000
POOL_GAMES = len(LOCAL_ROUNDS) * ROUND_GAMES
MIB = 1024**2
GIB = 1024 * MIB
ALIGNMENT = 64
LABEL_MASK_BYTES_PER_TRAIN_POSITION = 5

ROW_FIELDS = {
    "decision_count", "game_id", "mtime_ns", "path", "policy_samples",
    "round_index", "run_id", "size", "split",
}
ARCHIVE_SEARCH_FIELDS = (
    "global_features", "player_id", "value_target", "candidate_offsets",
    "valid_world_count", "per_world_root_visit_counts",
    "per_world_root_value_sums", "simulations",
)


def sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * MIB), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def digest_json(value) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return sha256_bytes(encoded)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def align64(value: int) -> int:
    return (value + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT


def sorted_counts(counter: Counter) -> dict[str, int]:
    return {str(key): int(counter[key]) for key in sorted(counter, key=lambda item: int(item))}


def integer_counts(values) -> dict[str, int]:
    array = np.asarray(values)
    if not array.size:
        return {}
    if not np.all(np.isfinite(array)) or not np.all(array == np.trunc(array)):
        raise ValueError("counted values must be finite integers")
    values, counts = np.unique(array.astype(np.int64), return_counts=True)
    return {str(int(value)): int(count) for value, count in zip(values, counts)}


def add_counts(destination: Counter, source: dict[str, int]) -> None:
    destination.update({str(key): int(value) for key, value in source.items()})


def serialize_manifest(rows) -> bytes:
    return "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows).encode("utf-8")


def atomic_write_bytes(path: Path, payload: bytes) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        descriptor = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_json(path: Path, value) -> None:
    payload = (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    atomic_write_bytes(path, payload)


def expected_run_id(local_round: int) -> str:
    return f"lambda161924_fpu_p60k_iteration_20261124-round-{local_round:03d}"


def expected_game_path(run_root: Path, local_round: int, game_id: int) -> Path:
    return run_root / "rounds" / f"round-{local_round:03d}" / "selfplay" / "games" / f"game-{game_id:06d}.npz"


def selected_sample_ids(games: int, count: int) -> list[int]:
    if count < 1:
        raise ValueError("sample count must be positive")
    if count == 1:
        return [0]
    ids = [round(i * (games - 1) / (count - 1)) for i in range(count)]
    return sorted(set(ids))


def census_game(row):
    path = Path(row["path"])
    stat = path.stat()
    if (stat.st_size, stat.st_mtime_ns) != (row["size"], row["mtime_ns"]):
        raise ValueError(f"archive changed before census: {path}")
    arrays, metadata = load_game(path)
    if metadata.get("status") != "natural_terminal":
        raise ValueError(f"non-natural-terminal archive in frozen pool: {path}")
    terminal = metadata.get("terminal_result")
    if not isinstance(terminal, dict) or terminal.get("winner_ids") not in ([0], [1], [0, 1]):
        raise ValueError(f"invalid natural terminal result: {path}")
    for field, expected in (
        ("game_id", row["game_id"]),
        ("round_index", row["round_index"]),
        ("run_id", row["run_id"]),
        ("split", row["split"]),
        ("decision_count", row["decision_count"]),
        ("policy_samples", row["policy_samples"]),
    ):
        if metadata.get(field) != expected:
            raise ValueError(f"archive metadata mismatch for {field}: {path}")
    missing = set(ARCHIVE_SEARCH_FIELDS) - set(arrays)
    if missing:
        raise ValueError(f"archive_search fields missing from {path}: {sorted(missing)}")

    decisions = int(row["decision_count"])
    value_targets = np.asarray(arrays["value_target"])
    if value_targets.shape != (decisions,) or not np.isin(value_targets, (-1, 0, 1)).all():
        raise ValueError(f"value labels are not exact terminal payoffs: {path}")
    policy_samples = int(np.count_nonzero(np.asarray(arrays["policy_weight"]) > 0))
    if policy_samples != row["policy_samples"]:
        raise ValueError(f"policy sample count mismatch: {path}")

    searchable = np.asarray(arrays["searchable"], dtype=np.bool_)
    simulations = np.asarray(arrays["simulations"])
    valid_worlds = np.asarray(arrays["valid_world_count"])
    if simulations.shape != (decisions,) or valid_worlds.shape != (decisions,):
        raise ValueError(f"simulation budget shape mismatch: {path}")
    if np.any(simulations < 0) or np.any(valid_worlds < 0):
        raise ValueError(f"negative simulation budget/world count: {path}")
    from splendor.features import GLOBAL_FEATURE_NAMES
    main = np.asarray(arrays["global_features"])[:, GLOBAL_FEATURE_NAMES.index("phase_main_action")] > .5
    root_rows = main & (valid_worlds > 0) & searchable

    packed, _, payload_bytes = compact(arrays, metadata)
    array_sizes = []
    for array in packed.values():
        if isinstance(array, DictionaryArray):
            array_sizes.extend((array.values.nbytes, array.codes.nbytes))
        else:
            array_sizes.append(array.nbytes)
    aligned_bytes = sum(align64(size) for size in array_sizes)
    if (path.stat().st_size, path.stat().st_mtime_ns) != (row["size"], row["mtime_ns"]):
        raise ValueError(f"archive changed during census: {path}")
    return {
        "round_index": row["round_index"],
        "game_id": row["game_id"],
        "split": row["split"],
        "decision_count": decisions,
        "policy_samples": policy_samples,
        "archive_bytes": int(row["size"]),
        "payload_bytes": int(payload_bytes),
        "aligned_bytes": int(aligned_bytes),
        "simulation_budget_counts": integer_counts(simulations[searchable]),
        "root_budget_counts": integer_counts(simulations[root_rows]),
        "valid_world_count_counts": integer_counts(valid_worlds[searchable]),
        "value_label_counts": integer_counts(value_targets),
    }


def empty_bucket():
    return {
        "games": 0,
        "positions": 0,
        "policy_positions": 0,
        "archive_bytes": 0,
        "payload_bytes": 0,
        "arena_aligned_upper_bound_bytes": 0,
        "simulation_budget_counts": Counter(),
        "root_budget_counts": Counter(),
        "valid_world_count_counts": Counter(),
        "value_label_counts": Counter(),
    }


def add_to_bucket(bucket, result) -> None:
    bucket["games"] += 1
    bucket["positions"] += result["decision_count"]
    bucket["policy_positions"] += result["policy_samples"]
    bucket["archive_bytes"] += result["archive_bytes"]
    bucket["payload_bytes"] += result["payload_bytes"]
    bucket["arena_aligned_upper_bound_bytes"] += result["aligned_bytes"]
    for name in ("simulation_budget_counts", "root_budget_counts", "valid_world_count_counts", "value_label_counts"):
        add_counts(bucket[name], result[name])


def finalize_bucket(bucket, *, train: bool):
    result = dict(bucket)
    for name in ("simulation_budget_counts", "root_budget_counts", "valid_world_count_counts", "value_label_counts"):
        result[name] = sorted_counts(result[name])
    positions = result["positions"]
    result["lambda_target_bytes"] = positions * 4 if train else 0
    result["lambda_mask_bytes"] = positions if train else 0
    result["lambda_label_mask_bytes"] = positions * LABEL_MASK_BYTES_PER_TRAIN_POSITION if train else 0
    result["required_bytes"] = result["arena_aligned_upper_bound_bytes"] + result["lambda_label_mask_bytes"]
    return result


def run_census(rows, workers: int, progress_every: int):
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    if type(progress_every) is not int or progress_every < 1:
        raise ValueError("progress-every must be a positive integer")
    total = empty_bucket()
    splits = {"train": empty_bucket(), "validation": empty_bucket()}
    rounds = {round_index: empty_bucket() for round_index in sorted({row["round_index"] for row in rows})}
    started = time.monotonic()
    if workers == 1:
        iterator = map(census_game, rows)
    else:
        pool = mp.get_context("spawn").Pool(workers)
        iterator = pool.imap(census_game, rows, chunksize=8)
    try:
        for index, result in enumerate(iterator, 1):
            add_to_bucket(total, result)
            add_to_bucket(splits[result["split"]], result)
            add_to_bucket(rounds[result["round_index"]], result)
            if index % progress_every == 0 or index == len(rows):
                elapsed = time.monotonic() - started
                print(
                    f"CENSUS {index}/{len(rows)} rounds={len(rounds)} elapsed={elapsed:.1f}s "
                    f"rate={index / max(elapsed, 1e-9):.1f}/s",
                    flush=True,
                )
    finally:
        if workers != 1:
            pool.close()
            pool.join()
    elapsed = time.monotonic() - started
    return {
        "status": "complete",
        "games": len(rows),
        "positions": total["positions"],
        "policy_positions": total["policy_positions"],
        "archive_bytes": total["archive_bytes"],
        "payload_bytes": total["payload_bytes"],
        "arena_aligned_upper_bound_bytes": total["arena_aligned_upper_bound_bytes"],
        "rounds": {str(round_index): finalize_bucket(bucket, train=False) for round_index, bucket in rounds.items()},
        "splits": {
            "train": finalize_bucket(splits["train"], train=True),
            "validation": finalize_bucket(splits["validation"], train=False),
        },
        "simulation_budget_counts": sorted_counts(total["simulation_budget_counts"]),
        "root_budget_counts": sorted_counts(total["root_budget_counts"]),
        "valid_world_count_counts": sorted_counts(total["valid_world_count_counts"]),
        "value_label_counts": sorted_counts(total["value_label_counts"]),
        "workers": workers,
        "seconds": elapsed,
        "scope": (
            f"All {len(rows)} archives decoded once with one loaded training archive per worker; "
            "exact compact dictionary/array bytes plus per-array 64-byte alignment upper bounds, "
            "train-only lambda target/mask at 5 bytes per position. No arena, model, optimizer, "
            "GPU, formal labels or training."
        ),
    }


def choose_capacity(required_bytes: int, *, margin_mib: int, round_up_mib: int, override_mib: int | None):
    if type(margin_mib) is not int or margin_mib < 0:
        raise ValueError("margin-mib must be a nonnegative integer")
    if type(round_up_mib) is not int or round_up_mib < 0:
        raise ValueError("round-up-mib must be a nonnegative integer")
    required_mib = (required_bytes + MIB - 1) // MIB
    minimum_mib = required_mib + margin_mib
    if round_up_mib:
        minimum_mib = (minimum_mib + round_up_mib - 1) // round_up_mib * round_up_mib
    if override_mib is not None:
        if type(override_mib) is not int or override_mib <= 0:
            raise ValueError("cache override must be a positive integer MiB")
        if override_mib * MIB < required_bytes:
            raise ValueError(
                f"cache override {override_mib} MiB is below exact required {required_mib} MiB"
            )
        chosen_mib = override_mib
    else:
        chosen_mib = minimum_mib
    return {
        "required_bytes": required_bytes,
        "required_mib": required_mib,
        "requested_margin_mib": margin_mib,
        "round_up_mib": round_up_mib,
        "cache_mib": chosen_mib,
        "cache_bytes": chosen_mib * MIB,
        "slack_bytes": chosen_mib * MIB - required_bytes,
        "slack_mib": chosen_mib - required_mib,
        "fits": chosen_mib * MIB >= required_bytes,
    }


def build_capacity(census, args):
    train = census["splits"]["train"]
    validation = census["splits"]["validation"]
    train_capacity = choose_capacity(
        train["required_bytes"],
        margin_mib=args.margin_mib,
        round_up_mib=args.round_up_mib,
        override_mib=args.cache_mib,
    )
    validation_capacity = choose_capacity(
        validation["required_bytes"],
        margin_mib=args.margin_mib,
        round_up_mib=args.round_up_mib,
        override_mib=args.validation_cache_mib,
    )
    return {
        "status": "complete",
        "alignment_bytes": ALIGNMENT,
        "label_mask_bytes_per_train_position": LABEL_MASK_BYTES_PER_TRAIN_POSITION,
        "train": train_capacity,
        "validation": validation_capacity,
        "combined_cache_mib": train_capacity["cache_mib"] + validation_capacity["cache_mib"],
        "cache_mib": train_capacity["cache_mib"],
        "validation_cache_mib": validation_capacity["cache_mib"],
    }


def validate_samples(rows, run_root: Path, per_round: int):
    from splendor.features import GLOBAL_FEATURE_NAMES
    from splendor.offline_outcome import _ARCHIVE_LAMBDA_FIELDS
    from splendor.selfplay_data import _manifest_search_training
    from splendor.value_outcome import archived_search_lambda_targets

    if set(_ARCHIVE_LAMBDA_FIELDS) != set(ARCHIVE_SEARCH_FIELDS):
        raise ValueError("archive_search field contract changed")
    grouped = {round_index: [] for round_index in WINDOW_ZERO_BASED}
    for row in rows:
        grouped[row["round_index"]].append(row)
    samples = []
    for round_index in WINDOW_ZERO_BASED:
        games = sorted(grouped[round_index], key=lambda row: row["game_id"])
        local_round = round_index - 93
        manifest_path = run_root / "rounds" / f"round-{local_round:03d}" / "selfplay/manifest.json"
        manifest = read_json(manifest_path)
        config_key = "semantic_config" if manifest.get("protocol") == "mcts-selfplay-v1" else "config"
        search = manifest[config_key]["search_config"]
        search_training = (
            _manifest_search_training(manifest[config_key])
            if manifest.get("versions", {}).get("data") == "splendor-mcts-selfplay-v3"
            else None
        )
        for game_id in selected_sample_ids(ROUND_GAMES, per_round):
            row = games[game_id]
            arrays, metadata = load_game(Path(row["path"]))
            validate_game_arrays(
                arrays,
                metadata,
                expected_game_id=game_id,
                fingerprint=manifest["semantic_fingerprint"],
                simulations=int(search["simulations"]),
                worlds=int(search["determinizations"]),
                split=row["split"],
                search_training=search_training,
            )
            labels, available, root_valid = archived_search_lambda_targets(arrays, metadata, 0.8)
            main = np.asarray(arrays["global_features"])[:, GLOBAL_FEATURE_NAMES.index("phase_main_action")] > .5
            sample = {
                "round_index": round_index,
                "game_id": game_id,
                "path": row["path"],
                "split": row["split"],
                "decision_count": int(row["decision_count"]),
                "policy_samples": int(row["policy_samples"]),
                "main_positions": int(main.sum()),
                "root_positions": int(np.count_nonzero(root_valid)),
                "eligible_positions": int(np.count_nonzero(available)),
                "eligible_main_positions": int(np.count_nonzero(available & main)),
                "root_budget_counts": integer_counts(np.asarray(arrays["simulations"])[root_valid]),
                "lambda_positions": int(labels.shape[0]),
            }
            samples.append(sample)
    return {
        "status": "passed",
        "per_round": per_round,
        "samples": samples,
        "scope": (
            "CPU-only representative archive validation: full v3 archive/field/budget validation, "
            "natural terminal, archive_search root-value reconstruction with lambda=0.8 in memory; "
            "no files written, no model loaded, no formal labels."
        ),
    }


def validate_round_rows(run_root: Path, local_round: int, round_index: int, rows):
    if len(rows) != ROUND_GAMES:
        raise ValueError(f"round {round_index} has {len(rows)} rows, expected {ROUND_GAMES}")
    if {row.get("round_index") for row in rows} != {round_index}:
        raise ValueError(f"round {round_index} collection index contains another round")
    if any(set(row) != ROW_FIELDS for row in rows):
        raise ValueError(f"round {round_index} rows do not match the frozen row contract")
    if {row["game_id"] for row in rows} != set(range(ROUND_GAMES)):
        raise ValueError(f"round {round_index} game ids are not exactly 0..9999")
    if len({row["game_id"] for row in rows}) != ROUND_GAMES:
        raise ValueError(f"round {round_index} has duplicate game ids")
    run_id = expected_run_id(local_round)
    for row in rows:
        game_id = row["game_id"]
        if row["run_id"] != run_id:
            raise ValueError(f"round {round_index} game {game_id} run_id mismatch")
        expected_path = expected_game_path(run_root, local_round, game_id)
        if Path(row["path"]) != expected_path:
            raise ValueError(f"round {round_index} game {game_id} path mismatch")
        if row["split"] not in ("train", "validation"):
            raise ValueError(f"round {round_index} game {game_id} split is invalid")
        if type(row["decision_count"]) is not int or row["decision_count"] <= 0:
            raise ValueError(f"round {round_index} game {game_id} decision_count is invalid")
        if type(row["policy_samples"]) is not int or not 0 <= row["policy_samples"] <= row["decision_count"]:
            raise ValueError(f"round {round_index} game {game_id} policy_samples is invalid")
        if type(row["size"]) is not int or row["size"] <= 0:
            raise ValueError(f"round {round_index} game {game_id} size is invalid")


def collect_pool(args):
    run_root = args.run_root.resolve()
    state_path = run_root / "state.json"
    if not state_path.is_file():
        raise FileNotFoundError(state_path)
    state = read_json(state_path)
    state_sha256 = sha256_path(state_path)
    state_rounds = state.get("completed_rounds")
    if not isinstance(state_rounds, list) or len(state_rounds) < 11:
        raise ValueError("state.json does not contain the fixed committed rounds 0..10")

    rows = []
    round_evidence = []
    checkpoint_sha256 = {}
    for local_round in LOCAL_ROUNDS:
        round_index = ROUND_INDEX[local_round]
        round_root = run_root / "rounds" / f"round-{local_round:03d}"
        snapshot_path = round_root / "replay_snapshot.json"
        index_path = round_root / "collection_index.json"
        summary_path = round_root / "selfplay/summary.json"
        manifest_path = round_root / "selfplay/manifest.json"
        config_path = round_root / "collection_config.json"
        for path in (snapshot_path, index_path, manifest_path, config_path):
            if not path.is_file():
                raise FileNotFoundError(path)

        snapshot = read_json(snapshot_path)
        snapshot_sha256 = sha256_path(snapshot_path)
        snapshot_body = dict(snapshot)
        claimed_digest = snapshot_body.pop("digest", None)
        if claimed_digest != digest_json(snapshot_body):
            raise ValueError(f"round {round_index} snapshot digest mismatch")
        collection_index = read_json(index_path)
        if collection_index.get("protocol") != "alphazero-replay-index-v1":
            raise ValueError(f"round {round_index} collection index protocol mismatch")
        index_rows = collection_index.get("games")
        if not isinstance(index_rows, list):
            raise ValueError(f"round {round_index} collection index has no games")
        validate_round_rows(run_root, local_round, round_index, index_rows)
        snapshot_rows = [row for row in snapshot.get("games", []) if row.get("round_index") == round_index]
        if sorted(snapshot_rows, key=lambda row: row["game_id"]) != sorted(index_rows, key=lambda row: row["game_id"]):
            raise ValueError(f"round {round_index} snapshot current-round rows differ from collection index")

        summary = read_json(summary_path) if summary_path.is_file() else None
        state_entry = state_rounds[local_round] if local_round < len(state_rounds) else None
        if local_round <= 10 and state_entry is None:
            raise ValueError(f"round {round_index} has no committed state entry")
        if state_entry is not None:
            if Path(state_entry["snapshot"]["path"]) != snapshot_path:
                raise ValueError(f"round {round_index} state snapshot path mismatch")
            if state_entry["snapshot"]["sha256"] != snapshot_sha256:
                raise ValueError(f"round {round_index} state snapshot SHA changed")

        if summary is None:
            if local_round != 7:
                raise ValueError(f"round {round_index} is missing selfplay summary")
            if state_entry is None:
                raise ValueError("round 100 has no summary and no committed state evidence")
            evidence = "state_committed_snapshot_sha_and_collection_index_equal"
            summary_missing_exception = True
        else:
            if summary.get("completed_games") != ROUND_GAMES or summary.get("expected_games") != ROUND_GAMES:
                raise ValueError(f"round {round_index} summary game count is incomplete")
            if summary.get("missing_games") != 0 or summary.get("failed_games") != 0 or summary.get("exceptions") != 0:
                raise ValueError(f"round {round_index} summary reports failures")
            if summary.get("engineering_truncations") not in (0, None):
                raise ValueError(f"round {round_index} summary reports engineering truncations")
            positions = sum(row["decision_count"] for row in index_rows)
            policy_positions = sum(row["policy_samples"] for row in index_rows)
            if summary.get("samples") != positions or summary.get("policy_samples") != policy_positions:
                raise ValueError(f"round {round_index} summary position counts disagree with archives")
            if summary.get("statistics_complete") is True:
                ids = summary.get("statistics_game_ids")
                if ids is not None and set(ids) != set(range(ROUND_GAMES)):
                    raise ValueError(f"round {round_index} summary statistics game ids are incomplete")
            evidence = "summary_complete_and_collection_index_equal"
            summary_missing_exception = False

        manifest = read_json(manifest_path)
        config = read_json(config_path)["config"]
        if config.get("run_id") != expected_run_id(local_round):
            raise ValueError(f"round {round_index} collection run id mismatch")
        if config.get("round_index") != round_index or config.get("num_games") != ROUND_GAMES:
            raise ValueError(f"round {round_index} collection config window mismatch")
        teacher = snapshot.get("teacher")
        manifest_teacher = manifest.get("checkpoint_identity")
        if not isinstance(teacher, dict) or not isinstance(manifest_teacher, dict):
            raise ValueError(f"round {round_index} has no teacher identity")
        if teacher != manifest_teacher:
            raise ValueError(f"round {round_index} snapshot/manifest teacher identity differs")
        if config.get("checkpoint") != teacher.get("path"):
            raise ValueError(f"round {round_index} collection config teacher path differs")
        teacher_path = Path(teacher["path"])
        if teacher_path not in checkpoint_sha256:
            checkpoint_sha256[teacher_path] = sha256_path(teacher_path)
        if checkpoint_sha256[teacher_path] != teacher.get("sha256"):
            raise ValueError(f"round {round_index} teacher checkpoint SHA changed")
        previous = state_rounds[local_round - 1].get("checkpoint") if local_round - 1 < len(state_rounds) else None
        if previous != teacher:
            raise ValueError(f"round {round_index} teacher does not match prior state checkpoint")

        splits = Counter(row["split"] for row in index_rows)
        round_stats = {
            "games": len(index_rows),
            "round_counts": {str(round_index): len(index_rows)},
            "splits": {
                split: {
                    "games": splits[split],
                    "positions": sum(row["decision_count"] for row in index_rows if row["split"] == split),
                    "policy_positions": sum(row["policy_samples"] for row in index_rows if row["split"] == split),
                }
                for split in ("train", "validation")
            },
            "positions": sum(row["decision_count"] for row in index_rows),
            "policy_positions": sum(row["policy_samples"] for row in index_rows),
            "archive_bytes": sum(row["size"] for row in index_rows),
        }
        evidence_record = {
            "local_round": local_round,
            "round_index": round_index,
            "absolute_round": round_index + 1,
            "run_id": expected_run_id(local_round),
            "snapshot": {"path": str(snapshot_path), "sha256": snapshot_sha256, "digest": claimed_digest},
            "collection_index": {"path": str(index_path), "sha256": sha256_path(index_path), "protocol": collection_index["protocol"]},
            "summary": None if summary is None else {
                "path": str(summary_path),
                "sha256": sha256_path(summary_path),
                "completed_games": summary.get("completed_games"),
                "expected_games": summary.get("expected_games"),
                "missing_games": summary.get("missing_games"),
                "statistics_complete": summary.get("statistics_complete"),
            },
            "manifest": {
                "path": str(manifest_path),
                "sha256": sha256_path(manifest_path),
                "protocol": manifest.get("protocol"),
                "source": manifest.get("source"),
                "versions": manifest.get("versions"),
            },
            "collection_config": {
                "path": str(config_path),
                "sha256": sha256_path(config_path),
                "seed": config.get("seed"),
                "split_seed": config.get("split_seed"),
                "checkpoint": config.get("checkpoint"),
            },
            "teacher": {"path": teacher["path"], "sha256": teacher["sha256"], "checkpoint_sha256_verified": True},
            "state_committed": state_entry is not None,
            "state_snapshot_sha256": state_entry["snapshot"]["sha256"] if state_entry is not None else None,
            "evidence": evidence,
            "summary_missing_exception": summary_missing_exception,
            "stats": round_stats,
        }
        round_evidence.append(evidence_record)
        rows.extend(dict(row) for row in index_rows)

    rows.sort(key=lambda row: (row["round_index"], row["game_id"]))
    if len(rows) != POOL_GAMES:
        raise ValueError(f"frozen pool has {len(rows)} games, expected {POOL_GAMES}")
    keys = [(row["round_index"], row["game_id"]) for row in rows]
    paths = [str(Path(row["path"])) for row in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate (round_index, game_id) in frozen pool")
    if len(set(paths)) != len(paths):
        raise ValueError("duplicate archive path in frozen pool")
    run_ids = [(row["run_id"], row["game_id"]) for row in rows]
    if len(set(run_ids)) != len(run_ids):
        raise ValueError("duplicate (run_id, game_id) in frozen pool")
    round_counts = Counter(row["round_index"] for row in rows)
    expected_counts = {round_index: ROUND_GAMES for round_index in WINDOW_ZERO_BASED}
    if dict(round_counts) != expected_counts:
        raise ValueError("frozen pool round counts differ from the fixed window")
    expected_paths = [
        expected_game_path(run_root, local_round, game_id)
        for local_round in LOCAL_ROUNDS
        for game_id in range(ROUND_GAMES)
    ]
    if paths != [str(path) for path in expected_paths]:
        raise ValueError("frozen pool path order/content differs from the fixed window")

    split_stats = {}
    for split in ("train", "validation"):
        selected = [row for row in rows if row["split"] == split]
        split_stats[split] = {
            "games": len(selected),
            "positions": sum(row["decision_count"] for row in selected),
            "policy_positions": sum(row["policy_samples"] for row in selected),
        }
    row_stats = {
        "games": len(rows),
        "archive_disk_bytes": sum(row["size"] for row in rows),
        "splits": split_stats,
    }
    core = {
        "protocol": "cloud-latest100k-archive-pool-v1",
        "run_root": str(run_root),
        "state": {
            "path": str(state_path),
            "sha256": state_sha256,
            "completed_rounds": len(state_rounds),
        },
        "window": {
            "local_rounds": list(LOCAL_ROUNDS),
            "zero_based_rounds": list(WINDOW_ZERO_BASED),
            "absolute_rounds": list(WINDOW_ABSOLUTE),
            "games_per_round": ROUND_GAMES,
            "games": POOL_GAMES,
        },
        "round_counts": {str(round_index): int(round_counts[round_index]) for round_index in WINDOW_ZERO_BASED},
        "rounds": round_evidence,
        "row_stats": row_stats,
        "checks": {
            "rounds": len(LOCAL_ROUNDS),
            "games": len(rows),
            "unique_game_identity": True,
            "unique_paths": True,
            "unique_run_game_identity": True,
            "collection_index_equals_current_snapshot_round": True,
            "snapshot_digests_verified": True,
            "state_snapshot_shas_verified": True,
            "teacher_chain_verified": True,
            "teacher_checkpoint_shas_verified": True,
            "round_007_summary_missing_but_state_committed": True,
            "round_011_optimization_uncommitted": True,
        },
        "source_policy": "latest complete collection window; no old 60k manifest and no relabeling",
    }
    stable_rounds = [
        {key: value for key, value in evidence.items() if key not in ("state_committed", "state_snapshot_sha256")}
        for evidence in round_evidence
    ]
    stable_core = {
        "protocol": core["protocol"],
        "run_root": core["run_root"],
        "window": core["window"],
        "round_counts": core["round_counts"],
        "rounds": stable_rounds,
        "row_stats": core["row_stats"],
        "checks": core["checks"],
        "source_policy": core["source_policy"],
    }
    core["pool_core_sha256"] = digest_json(stable_core)
    return rows, core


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
    return {
        "repo_root": str(REPO_ROOT),
        "git_head": git_head,
        "script": str(Path(__file__).resolve()),
        "script_sha256": sha256_path(Path(__file__).resolve()),
        "source_sha256": {name: sha256_path(REPO_ROOT / name) for name in files},
        "python": sys.version,
        "numpy": np.__version__,
    }


def summarize_identity(identity):
    capacity = identity.get("capacity", {})
    return {
        "status": identity.get("status"),
        "manifest": identity.get("manifest"),
        "manifest_sha256": identity.get("manifest_sha256"),
        "games": identity.get("games"),
        "round_counts": identity.get("round_counts"),
        "cache_mib": identity.get("cache_mib"),
        "validation_cache_mib": identity.get("validation_cache_mib"),
        "train_required_mib": capacity.get("train", {}).get("required_mib"),
        "validation_required_mib": capacity.get("validation", {}).get("required_mib"),
    }


def verify_existing(output: Path, rows, core, args):
    manifest_path = output / "pool_games.jsonl"
    identity_path = output / "pool_identity.json"
    if not output.is_dir():
        raise FileNotFoundError(output)
    if not manifest_path.is_file() or not identity_path.is_file():
        raise ValueError("existing pool output is incomplete")
    expected_manifest = serialize_manifest(rows)
    expected_manifest_sha256 = sha256_bytes(expected_manifest)
    actual_manifest = manifest_path.read_bytes()
    if actual_manifest != expected_manifest:
        raise ValueError(
            f"existing pool differs: manifest SHA {sha256_bytes(actual_manifest)} != expected {expected_manifest_sha256}"
        )
    identity = read_json(identity_path)
    if identity.get("manifest_sha256") != expected_manifest_sha256:
        raise ValueError("existing pool identity manifest_sha256 differs from the fixed window")
    if identity.get("pool_core_sha256") != core["pool_core_sha256"]:
        raise ValueError("existing pool identity source/window digest differs from the fixed window")
    if identity.get("games") != POOL_GAMES:
        raise ValueError("existing pool identity does not contain exactly 100000 games")
    if identity.get("round_counts") != core["round_counts"]:
        raise ValueError("existing pool identity round_counts differ from the fixed window")
    if args.cache_mib is not None and identity.get("cache_mib") != args.cache_mib:
        raise ValueError("existing cache_mib differs from the requested override")
    if args.validation_cache_mib is not None and identity.get("validation_cache_mib") != args.validation_cache_mib:
        raise ValueError("existing validation_cache_mib differs from the requested override")
    capacity = identity.get("capacity", {})
    if capacity.get("status") != "complete":
        raise ValueError("existing pool capacity census is not complete")
    if capacity.get("train", {}).get("required_bytes", math.inf) > identity["cache_mib"] * MIB:
        raise ValueError("existing cache_mib is below the recorded exact train requirement")
    if capacity.get("validation", {}).get("required_bytes", math.inf) > identity["validation_cache_mib"] * MIB:
        raise ValueError("existing validation_cache_mib is below the recorded exact validation requirement")
    validate_samples(rows, args.run_root.resolve(), args.samples_per_round)
    return identity


def publish(output: Path, rows, identity):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.parent / f".{output.name}.staging-{os.getpid()}-{uuid.uuid4().hex}"
    staging.mkdir()
    try:
        atomic_write_bytes(staging / "pool_games.jsonl", serialize_manifest(rows))
        atomic_json(staging / "pool_identity.json", identity)
        descriptor = os.open(staging, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        os.replace(staging, output)
        descriptor = os.open(output.parent, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def prepare(args):
    started = time.monotonic()
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    lock_path = output.parent / ".prepare.lock"
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rows, core = collect_pool(args)
        print(
            f"PREFLIGHT ok games={len(rows)} rounds={len(LOCAL_ROUNDS)} "
            f"core_sha256={core['pool_core_sha256']}",
            flush=True,
        )
        if args.phase == "preflight":
            samples = validate_samples(rows, args.run_root.resolve(), args.samples_per_round)
            print(json.dumps({
                "status": "preflight_ok",
                "games": len(rows),
                "round_counts": core["round_counts"],
                "row_stats": core["row_stats"],
                "pool_core_sha256": core["pool_core_sha256"],
                "archive_samples": len(samples["samples"]),
            }, ensure_ascii=False, sort_keys=True), flush=True)
            return
        if args.phase == "check":
            identity = verify_existing(output, rows, core, args)
            print(json.dumps(summarize_identity(identity), ensure_ascii=False, sort_keys=True), flush=True)
            return
        if output.exists():
            identity = verify_existing(output, rows, core, args)
            print("REUSE same frozen pool", flush=True)
            print(json.dumps(summarize_identity(identity), ensure_ascii=False, sort_keys=True), flush=True)
            return

        samples = validate_samples(rows, args.run_root.resolve(), args.samples_per_round)
        print(f"ARCHIVE_SAMPLES passed={len(samples['samples'])}", flush=True)
        manifest = serialize_manifest(rows)
        manifest_sha256 = sha256_bytes(manifest)
        census = run_census(rows, args.workers, args.progress_every)
        capacity = build_capacity(census, args)
        identity = dict(core)
        identity.update({
            "status": "frozen",
            "manifest": str(output / "pool_games.jsonl"),
            "manifest_sha256": manifest_sha256,
            "games": len(rows),
            "cache_mib": capacity["cache_mib"],
            "validation_cache_mib": capacity["validation_cache_mib"],
            "manifest_bytes": len(manifest),
            "splits": census["splits"],
            "census": census,
            "capacity": capacity,
            "archive_search_validation": samples,
            "execution": execution_identity(),
        })
        publish(output, rows, identity)
        print(json.dumps(summarize_identity(identity), ensure_ascii=False, sort_keys=True), flush=True)
        print(f"PUBLISHED {output} seconds={time.monotonic() - started:.3f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", nargs="?", choices=("preflight", "prepare", "check"), default="prepare")
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--progress-every", type=int, default=2000)
    parser.add_argument("--samples-per-round", type=int, default=2)
    parser.add_argument("--margin-mib", type=int, default=1024)
    parser.add_argument("--round-up-mib", type=int, default=1024)
    parser.add_argument("--cache-mib", type=int)
    parser.add_argument("--validation-cache-mib", type=int)
    args = parser.parse_args()
    prepare(args)


if __name__ == "__main__":
    main()
