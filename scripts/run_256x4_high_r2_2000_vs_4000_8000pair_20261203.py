#!/usr/bin/env python3
"""Compare the high-budget 256x4 R2 checkpoints at 2,000 and 4,000 steps."""

import argparse
import hashlib
import json

from run_256x4_vs_lambda_best_4000pair_20261201 import ROOT, run_panel
from splendor.evaluation import FixedEvaluationConfig


CHECKPOINTS = ROOT / (
    "runs/entity_attention_256x4_online_high_s1024n4_p30k_20261202/rounds/round-001/checkpoints"
)
OUTPUT = ROOT / "runtime/256x4_high_r2_2000_vs_4000_8000pair_20261203"
PANELS = {
    "greedy": "evaluation_greedy_cloud_eager_r43.json",
    "s128n1": "evaluation_online_search_a_fpu_r37.json",
}
STEPS = {
    "policy_a": (2000, "5e72ee76d9468d3f1ff789a8ecd6ee887294afc484b5ffe246f1f0e1a473e1f7"),
    "policy_b": (4000, "aba2b3bb80b37d7ed232836e7d39b7a27727230d0c044332230e12dd99e82a09"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify checkpoints and print configs")
    args = parser.parse_args()
    checkpoints = {}
    for side, (step, digest) in STEPS.items():
        path = CHECKPOINTS / f"step-{step:09d}.pt"
        with path.open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != digest:
                parser.error(f"checkpoint SHA-256 mismatch: {path}")
        checkpoints[side] = {"name": f"256x4_high_R2_step{step}", "checkpoint": str(path)}

    configs = {}
    for panel, template in PANELS.items():
        path = ROOT / "configs/entity_attention_v1" / template
        config = json.loads(path.read_text(encoding="utf-8"))
        config.update(pairs=8000, seed_start=62000000, policy_seed_base=62020000, bootstrap_seed=62040000)
        config["execution"]["total_active_games"] = 4000
        for side, checkpoint in checkpoints.items():
            config[side].update(checkpoint)
            if panel == "s128n1":
                config[side]["search_config"].update(
                    simulations=128, determinizations=1, fpu_reduction=0.3, c_puct=1.0, seed=62050000,
                )
        FixedEvaluationConfig.from_dict(config)
        configs[panel] = config
    if args.check:
        print(json.dumps(configs, indent=2))
        return

    for panel, config in configs.items():
        summary = OUTPUT / f"{panel}.json"
        resume = summary.exists() or summary.with_suffix(".json.games").exists()
        run_panel(panel, config, OUTPUT, resume=resume)


if __name__ == "__main__":
    main()
