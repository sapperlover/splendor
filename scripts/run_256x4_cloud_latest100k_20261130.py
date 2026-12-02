#!/usr/bin/env python3
"""Explicit-action launcher for 256x4 scratch training on the latest 100k pool."""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from splendor.alphazero_recording import read_json, sha256
from splendor.offline_outcome import OutcomeOfflineConfig, prepare_inputs, run
from splendor.offline_scratch import select_checkpoint

EXPERIMENT = "entity_attention_256x4_cloud_latest100k_20261130"
DEFAULT_CONFIG = ROOT / "configs/entity_attention_v1/offline_256x4_cloud_latest100k_20261130.json"
DEFAULT_OUTPUT = ROOT / "runs" / EXPERIMENT
DEFAULT_POOL_DIR = ROOT / "runtime" / EXPERIMENT / "pool"
MODEL_PRESET = ROOT / "configs/entity_attention_v1/model_relations_256x4.json"
POOL_KEYS = ("manifest_sha256", "games", "round_counts", "cache_mib", "validation_cache_mib")
POOL_DERIVED_KEYS = (
    "manifest", "manifest_sha256", "first_round", "last_round",
    "expected_games_per_round", "cache_mib", "validation_cache_mib",
)
EXPECTED_GAMES = 100_000
EXPECTED_ROUNDS = 10
EXPECTED_GAMES_PER_ROUND = 10_000


def _validate_model_preset(path: Path) -> dict[str, Any]:
    preset = read_json(path)
    expected = {
        "architecture": "entity_attention_v1", "hidden": 256, "heads": 8,
        "layers": 4, "ffn_hidden": 1024, "dropout": 0.0,
        "market_relations": True, "value_readout": "global_players_market",
    }
    if preset != expected:
        raise ValueError(f"model preset must be the existing 256x4 relations fragment: {path}")
    return preset


def _load_pool(pool_dir: Path) -> tuple[dict[str, Any], Path, dict[int, int]]:
    identity_path = pool_dir / "pool_identity.json"
    manifest = pool_dir / "pool_games.jsonl"
    identity = read_json(identity_path)
    missing = [key for key in POOL_KEYS if key not in identity]
    if missing:
        raise ValueError(f"pool identity lacks required keys: {missing}")
    if type(identity["games"]) is not int or identity["games"] != EXPECTED_GAMES:
        raise ValueError(f"pool identity games must be exactly {EXPECTED_GAMES}")
    for key in ("cache_mib", "validation_cache_mib"):
        if type(identity[key]) is not int or identity[key] <= 0:
            raise ValueError(f"pool identity {key} must be a positive integer")

    counts: dict[int, int] = {}
    for key, value in identity["round_counts"].items():
        if not isinstance(key, str) or not key.isdecimal() or str(int(key)) != key:
            raise ValueError("round_counts keys must be canonical zero-based decimal strings")
        if type(value) is not int or value != EXPECTED_GAMES_PER_ROUND:
            raise ValueError(f"every selected archive round must contain {EXPECTED_GAMES_PER_ROUND} games")
        counts[int(key)] = value
    rounds = sorted(counts)
    if (len(rounds) != EXPECTED_ROUNDS or rounds != list(range(rounds[0], rounds[0] + EXPECTED_ROUNDS))
            or sum(counts.values()) != EXPECTED_GAMES):
        raise ValueError("round_counts must describe exactly 10 contiguous complete 10k rounds")
    if sha256(manifest) != identity["manifest_sha256"]:
        raise ValueError("pool manifest SHA256 changed")
    return identity, manifest, counts


def _config(template_path: Path, pool_dir: Path) -> tuple[OutcomeOfflineConfig, dict[str, Any]]:
    raw = read_json(template_path)
    if "model_config" in raw:
        raise ValueError("template must not duplicate model_config; it is injected from model_relations_256x4.json")
    forbidden = [key for key in (*POOL_DERIVED_KEYS, "initial_checkpoint", "initial_checkpoint_sha256") if key in raw]
    if forbidden:
        raise ValueError(f"template contains launcher-derived or inherited-checkpoint fields: {forbidden}")
    if (raw.get("outcome_objective"), raw.get("outcome_lambda_source"), raw.get("outcome_lambda")) != (
            "scalar_lambda", "archive_search", 0.8):
        raise ValueError("template must select archived-search scalar_lambda with lambda=0.8")

    identity, manifest, counts = _load_pool(pool_dir)
    rounds = sorted(counts)
    raw.update(
        model_config=_validate_model_preset(MODEL_PRESET),
        manifest=str(manifest.resolve()),
        manifest_sha256=identity["manifest_sha256"],
        first_round=rounds[0] + 1,
        last_round=rounds[-1] + 1,
        expected_games_per_round={str(round_index + 1): counts[round_index] for round_index in rounds},
        cache_mib=identity["cache_mib"],
        validation_cache_mib=identity["validation_cache_mib"],
    )
    config = OutcomeOfflineConfig.from_dict(raw)
    binding = {
        "experiment": EXPERIMENT,
        "pool_identity": str((pool_dir / "pool_identity.json").resolve()),
        "pool_identity_sha256": sha256(pool_dir / "pool_identity.json"),
        "manifest_sha256": identity["manifest_sha256"],
        "archive_rounds": [config.first_round - 1, config.last_round - 1],
        "games": identity["games"],
        "cache_mib": config.cache_mib,
        "validation_cache_mib": config.validation_cache_mib,
        "model_preset": str(MODEL_PRESET.resolve()),
        "model_preset_sha256": sha256(MODEL_PRESET),
    }
    return config, binding


def _print(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, sort_keys=True), flush=True)


def _status(output: Path, pool_dir: Path) -> int:
    state: dict[str, Any] = {"experiment": EXPERIMENT, "output": str(output), "pool_dir": str(pool_dir)}
    for name, path in {
        "pool_identity": pool_dir / "pool_identity.json",
        "plan": output / "plan.json",
        "progress": output / "progress.json",
        "prefetch": output / "prefetch_progress.json",
        "archived_targets": output / "lambda_targets/archived_search/manifest.json",
        "selection": output / "selection.json",
    }.items():
        if path.is_file():
            state[name] = read_json(path)
    checkpoints = output / "checkpoints"
    if checkpoints.is_dir():
        state["checkpoints"] = sorted(path.name for path in checkpoints.glob("*.pt"))
    progress = state.get("progress")
    state["state"] = (progress.get("status", "unknown") if isinstance(progress, dict)
                      else "prepared_not_started" if "plan" in state else "not_started")
    print(json.dumps(state, ensure_ascii=False, indent=2, sort_keys=True), flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", nargs="?", default="status",
                        choices=("prepare", "targets", "train", "select", "status"))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--pool-dir", type=Path, default=DEFAULT_POOL_DIR)
    parser.add_argument("--max-steps-this-session", type=int)
    parser.add_argument("--compile-training", action="store_true", help="enable torch.compile for training")
    parser.add_argument("--profile-steps", type=int, default=0, help="number of training updates to time")
    parser.add_argument("--profile-warmup-steps", type=int, default=20, help="updates to skip before timing")
    args = parser.parse_args(argv)
    if args.compile_training and args.phase != "train":
        parser.error("--compile-training applies only to train")
    if args.profile_steps < 0 or args.profile_warmup_steps < 0:
        parser.error("training profile counts must be nonnegative")
    if args.profile_steps and args.phase != "train":
        parser.error("--profile-steps applies only to train")
    if args.max_steps_this_session is not None:
        if args.phase != "train":
            parser.error("--max-steps-this-session applies only to train")
        if args.max_steps_this_session <= 0:
            parser.error("--max-steps-this-session must be positive")

    config_path = args.config.expanduser().resolve()
    output = args.output.expanduser().resolve()
    pool_dir = args.pool_dir.expanduser().resolve()
    if args.phase == "status":
        return _status(output, pool_dir)

    config, binding = _config(config_path, pool_dir)
    if args.compile_training:
        config = replace(config, compile_training=True)
    _print({"phase": args.phase, "output": str(output), **binding})
    if args.phase == "prepare":
        plan = run(config, output, prepare_only=True)
        _print({key: plan[key] for key in ("absolute_rounds", "games", "splits", "steps_target", "validation_steps")})
    elif args.phase == "targets":
        _print(run(config, output, generate_targets_only=True))
    elif args.phase == "train":
        _print(run(config, output, max_steps_this_session=args.max_steps_this_session,
                   profile_steps=args.profile_steps, profile_warmup_steps=args.profile_warmup_steps))
        progress = read_json(output / "progress.json")
        _print({"status": progress["status"], "step": progress["step"], "steps_target": progress["steps_target"],
                "next": "select" if progress["status"] == "complete" else "rerun train"})
    elif args.phase == "select":
        selection = select_checkpoint(config, output, input_preparer=prepare_inputs)
        _print({key: selection[key] for key in ("selected_step", "checkpoint", "checkpoint_sha256", "selection_objective")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
