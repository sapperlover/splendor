#!/usr/bin/env python3
"""Evaluate the three 256x4 ablation R2 checkpoints against baseline R2."""

import argparse
import hashlib
import json

from run_256x4_vs_lambda_best_4000pair_20261201 import ROOT, run_panel
from splendor.evaluation import FixedEvaluationConfig


OUTPUT = ROOT / "runtime/256x4_online_r2_vs_baseline_8000pair_20261203"
PANELS = {
    "greedy": "evaluation_greedy_cloud_eager_r43.json",
    "s128n1": "evaluation_online_search_a_fpu_r37.json",
}
CHECKPOINT_DIGESTS = {
    "low_s256n1": "16a269234e0b57ea72b4e66da9a8308851b8f2a8188b964cb8d92a297de55315",
    "high_s1024n4": "f754da0d3b2ad71d05b5d87cddb28f2352f148756012ef90b9d789bf9fbf9411",
    "fp_ptp": "c77d08bd0c55b13e047c8048cba0a9a8f7656b1ef264c57bb0508c41fad146a4",
    "baseline": "948646dc282a0e32684d9ea1d4289f1662fa19ab3e83233c69a0065a5ef1ce5f",
}


def checkpoint(arm):
    run = ROOT / "runs" / f"entity_attention_256x4_online_{arm}_p30k_20261202"
    return run / "rounds/round-001/checkpoints/final.pt"


def panel_config(arm, panel, template):
    path = ROOT / "configs/entity_attention_v1" / template
    config = json.loads(path.read_text(encoding="utf-8"))
    config.update(pairs=8000, seed_start=61900000, policy_seed_base=61920000, bootstrap_seed=61940000)
    config["execution"]["total_active_games"] = 4000
    for side, policy_arm in (("policy_a", arm), ("policy_b", "baseline")):
        config[side].update(name=f"256x4_{policy_arm}_R2", checkpoint=str(checkpoint(policy_arm)))
        if panel == "s128n1":
            config[side]["search_config"].update(
                simulations=128, determinizations=1, fpu_reduction=0.3, c_puct=1.0, seed=61950000,
            )
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify checkpoints and print configs")
    args = parser.parse_args()
    for arm, expected in CHECKPOINT_DIGESTS.items():
        path = checkpoint(arm)
        if not path.is_file():
            parser.error(f"checkpoint missing: {path}")
        with path.open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != expected:
                parser.error(f"checkpoint SHA-256 mismatch: {path}")

    configs = {
        arm: {panel: panel_config(arm, panel, template) for panel, template in PANELS.items()}
        for arm in CHECKPOINT_DIGESTS if arm != "baseline"
    }
    for panels in configs.values():
        for config in panels.values():
            FixedEvaluationConfig.from_dict(config)
    if args.check:
        print(json.dumps(configs, indent=2))
        return

    for arm, panels in configs.items():
        output = OUTPUT / arm
        for panel, config in panels.items():
            summary = output / f"{panel}.json"
            resume = summary.exists() or summary.with_suffix(".json.games").exists()
            run_panel(panel, config, output, resume=resume)


if __name__ == "__main__":
    main()
