"""Shared configuration for the four two-round 256x4 online experiments."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PRESETS = ROOT / "configs/entity_attention_v1"
PARENT = "lambda161924_fpu_p60k_iteration_20261124"
ORIGIN_NAME = "256x4_latest100k_step101397"
ORIGIN_PATH = "runs/entity_attention_256x4_cloud_latest100k_20261130/checkpoints/step-000101397.pt"
ORIGIN_SHA = "7b9a69b5eb53a083fd9bcdba76dc43b5fffaa1bfd991a87864b9f2ff60687abf"
HISTORY_PATH = "runtime/entity_attention_256x4_cloud_latest100k_20261130/pool/pool_games.jsonl"
HISTORY_SHA = "3b9acf5013a069b5c806e5b147ed113fb1ebd56c4246b3999c9049bfdc6717fd"
HOLDOUT_PATH = f"runs/{PARENT}/fixed_holdout/blocks/iterations-007-012/manifest.json"
HOLDOUT_SHA = "903501eb5ef75c2091d2bd79a4fe7659bee6eef74b7ab681d2911160ab85bd59"
PREVIOUS_BASELINE = "entity_attention_256x4_online_baseline_20261202"
ROUNDS = 2
EVALUATION_PAIRS = 2000
EVALUATION_ACTIVE_GAMES = 4000
COLLECTION = {
    "baseline": (128, 1024, 0.0, False),
    "fp_ptp": (128, 1024, 1.0, True),
    "low_s256n1": (256, 1024, 0.0, False),
    "high_s1024n4": (128, 4096, 0.0, False),
}


def evaluation_template(preset: str, origin: dict, run_id: str) -> dict:
    panel = json.loads((PRESETS / preset).read_text(encoding="utf-8"))
    panel.update(pairs=EVALUATION_PAIRS, seed_start=61700000, policy_seed_base=61710000,
                 bootstrap_seed=61720000)
    panel["execution"]["total_active_games"] = EVALUATION_ACTIVE_GAMES
    panel["policy_a"].update(name=run_id, checkpoint="generated-at-runtime")
    panel["policy_b"].update(name=ORIGIN_NAME, checkpoint=origin["path"])
    for side in ("policy_a", "policy_b"):
        if "search_config" in panel[side]:
            panel[side]["search_config"]["seed"] = 61730000
    return panel


def build_config(arm: str, data_root: Path) -> dict:
    config = json.loads((PRESETS / f"{PARENT}.json").read_text(encoding="utf-8"))
    run_id = f"entity_attention_256x4_online_{arm}_p30k_20261202"
    origin = {"path": str(data_root / ORIGIN_PATH), "sha256": ORIGIN_SHA}
    config.update(
        run_id=run_id,
        initial_checkpoint=origin,
        evaluation_anchor=origin,
        # Config uses one-based round numbers to select zero-based rounds 102–104.
        first_round=103,
        last_round=105,
        replay_max_games=30000,
        history_manifest={"path": str(data_root / HISTORY_PATH), "sha256": HISTORY_SHA},
        initial_history_is_online=True,
        loader_workers=12,
        greedy_evaluation=evaluation_template("evaluation_greedy_cloud_eager_r43.json", origin, run_id),
        search_evaluation=evaluation_template("evaluation_online_search_a_fpu_r37.json", origin, run_id),
    )
    if arm == "baseline":
        config["initial_collection_run_id"] = f"{PREVIOUS_BASELINE}-round-000"
    config["six_round_holdout"]["manifest"] = {
        "path": str(data_root / HOLDOUT_PATH), "sha256": HOLDOUT_SHA,
    }
    low, high, forced, pruning = COLLECTION[arm]
    config["selfplay"]["budget_randomization"]["low_simulations"] = low
    config["selfplay"]["search_config"].update(
        simulations=high, forced_playouts=forced, policy_target_pruning=pruning,
    )
    return config


def main(arm: str) -> None:
    parser = argparse.ArgumentParser(description=f"Run two 10k-game 256x4 online rounds ({arm}).")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="print the requested configuration")
    mode.add_argument("--check", action="store_true", help="validate frozen inputs without running games")
    parser.add_argument("--data-root", type=Path, default=ROOT,
                        help="existing checkout containing the starting checkpoint and online archives")
    args = parser.parse_args()
    data_root = args.data_root.resolve()
    raw = build_config(arm, data_root)
    output = ROOT / "runs" / raw["run_id"]
    previous = data_root / "runs" / PREVIOUS_BASELINE / "rounds/round-000/selfplay"
    source = previous if arm == "baseline" and (previous / "manifest.json").is_file() else None
    if args.dry_run:
        print(json.dumps({"rounds": ROUNDS, "output": str(output), "config": raw}, indent=2))
        return

    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(variable, "1")
    os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "4")
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(ROOT / "runtime/torchinductor_cache"))
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT / "src"))
    from splendor.random_budget_iteration import Config, check, collection_request, run
    from splendor.selfplay_fast import FastSelfPlayConfig, reuse_committed_collection

    config = Config.from_dict(raw)
    if args.check:
        _, info = check(config)
        if source is not None and not (output / "rounds/round-000/selfplay").exists():
            requested = FastSelfPlayConfig.from_dict(collection_request(config, config.initial_checkpoint, 0))
            info["reusable_first_round_games"] = reuse_committed_collection(requested, source)
        print(json.dumps({"rounds": ROUNDS, "output": str(output), **info}, indent=2))
        return
    run(config, output, rounds=ROUNDS, first_collection_source=source)
