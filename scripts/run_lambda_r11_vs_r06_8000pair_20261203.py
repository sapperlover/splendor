#!/usr/bin/env python3
"""Evaluate lambda R11 vs R06 with 8,000 pairs each of greedy and FPU S128N1."""

import argparse
import hashlib
import json
from pathlib import Path

from run_256x4_vs_lambda_best_4000pair_20261201 import ROOT, run_panel
from splendor.evaluation import FixedEvaluationConfig


RUN = Path("runs/lambda161924_fpu_p60k_iteration_20261124")
OUTPUT = ROOT / "runtime/lambda_r11_vs_r06_8000pair_20261203"
PANELS = {
    "greedy": "evaluation_greedy_cloud_eager_r43.json",
    "s128n1": "evaluation_online_search_a_fpu_r37.json",
}
CHECKPOINTS = {
    "policy_a": (
        "lambda_R11", RUN / "rounds/round-010/checkpoints/final.pt",
        "ad44ed379ef974300426adbcb85801d7fa45f1062c22a7945b4da10afe762177",
    ),
    "policy_b": (
        "lambda_R06", RUN / "rounds/round-005/checkpoints/final.pt",
        "a8f8f4b720491ef1cd4b72b6c8a27b20293a85fdc2330cb8af5f9292f26ee426",
    ),
}


def panel_config(panel, template):
    path = ROOT / "configs/entity_attention_v1" / template
    config = json.loads(path.read_text(encoding="utf-8"))
    config.update(pairs=8000, seed_start=61800000, policy_seed_base=61820000, bootstrap_seed=61840000)
    config["execution"]["total_active_games"] = 4000
    for side, (name, checkpoint, _) in CHECKPOINTS.items():
        config[side].update(name=name, checkpoint=str(ROOT / checkpoint))
        if panel == "s128n1":
            config[side]["search_config"].update(
                simulations=128, determinizations=1, fpu_reduction=0.3, c_puct=1.0, seed=61850000,
            )
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify checkpoints and print configs")
    args = parser.parse_args()
    for _, checkpoint, expected in CHECKPOINTS.values():
        path = ROOT / checkpoint
        if not path.is_file():
            parser.error(f"checkpoint missing: {path}")
        with path.open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != expected:
                parser.error(f"checkpoint SHA-256 mismatch: {path}")

    configs = {panel: panel_config(panel, template) for panel, template in PANELS.items()}
    for config in configs.values():
        FixedEvaluationConfig.from_dict(config)
    if args.check:
        print(json.dumps(configs, indent=2))
        return

    for panel, config in configs.items():
        result = OUTPUT / f"{panel}.json"
        resume = result.exists() or result.with_suffix(".json.games").exists()
        run_panel(panel, config, OUTPUT, resume=resume)


if __name__ == "__main__":
    main()
