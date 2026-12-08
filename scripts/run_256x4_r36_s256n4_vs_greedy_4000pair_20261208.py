#!/usr/bin/env python3
"""Evaluate one 256x4 R36 checkpoint with S256N4 against its own greedy policy."""

import argparse
import hashlib
import json

from run_256x4_vs_lambda_best_4000pair_20261201 import PRESETS, ROOT, run_panel


PARENT = ROOT / "runs/entity_attention_256x4_online_p60k_forever_20261203"
CHECKPOINT = PARENT / "rounds/round-035/checkpoints/final.pt"
OUTPUT = ROOT / "runtime/256x4_r36_s256n4_vs_greedy_4000pair_20261208"
PANEL = "s256n4_vs_greedy"


def build_config() -> dict:
    config = json.loads((PRESETS / "evaluation_online_search_a_fpu_r37.json").read_text(encoding="utf-8"))
    checkpoint = str(CHECKPOINT)
    config.update(pairs=4000, seed_start=62200000, policy_seed_base=62210000, bootstrap_seed=62220000)
    config["execution"]["total_active_games"] = 4000
    config["policy_a"].update(name="256x4_R36_S256N4", checkpoint=checkpoint)
    config["policy_a"]["search_config"].update(simulations=1024, determinizations=4, seed=62230000)
    config["policy_b"] = {"name": "256x4_R36_greedy", "kind": "greedy_checkpoint", "checkpoint": checkpoint}
    return config


def checkpoint_sha256() -> str:
    state = json.loads((PARENT / "state.json").read_text(encoding="utf-8"))
    if len(state["completed_rounds"]) < 36:
        raise ValueError("the parent run has not completed R36")
    row = state["completed_rounds"][35]
    saved = row["checkpoint"]
    if row["iteration"] != 36 or ROOT / saved["path"] != CHECKPOINT:
        raise ValueError("the committed R36 checkpoint differs from the requested path")
    with CHECKPOINT.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if digest != saved["sha256"]:
        raise ValueError(f"checkpoint SHA-256 mismatch: {CHECKPOINT}")
    return digest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify the checkpoint and print the config")
    args = parser.parse_args()

    from splendor.evaluation import FixedEvaluationConfig

    config = build_config()
    config["metadata"] = {"checkpoint_sha256": checkpoint_sha256()}
    FixedEvaluationConfig.from_dict(config)
    if args.check:
        print(json.dumps(config, indent=2))
        return

    summary = OUTPUT / f"{PANEL}.json"
    resume = summary.exists() or summary.with_suffix(".json.games").exists()
    run_panel(PANEL, config, OUTPUT, resume=resume)


if __name__ == "__main__":
    main()
