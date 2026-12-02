#!/usr/bin/env python3
"""Run the fixed 256x4 vs lambda round 10 cloud evaluation panels."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PRESETS = ROOT / "configs/entity_attention_v1"
OUTPUT = ROOT / "runtime/256x4_vs_lambda_best_4000pair_20261201"
TEMPLATES = {
    "greedy": "evaluation_greedy_cloud_eager_r43.json",
    "s128n1": "evaluation_online_search_a_fpu_r37.json",
    "greedy-cpu": "evaluation_greedy_r43.json",
}
CHECKPOINTS = {
    "policy_a": (
        "256x4_latest100k_step101397",
        "runs/entity_attention_256x4_cloud_latest100k_20261130/checkpoints/step-000101397.pt",
        "7b9a69b5eb53a083fd9bcdba76dc43b5fffaa1bfd991a87864b9f2ff60687abf",
    ),
    "policy_b": (
        "lambda_online_round10_final",
        "runs/lambda161924_fpu_p60k_iteration_20261124/rounds/round-009/checkpoints/final.pt",
        "6ec5018f0bb6ec777e00e289d3ae2ca329a645237a6e559f68d3f05d34e70480",
    ),
}


def build_config(panel: str) -> dict:
    config = json.loads((PRESETS / TEMPLATES[panel]).read_text(encoding="utf-8"))
    config.update(pairs=4000, seed_start=61400000, policy_seed_base=61410000, bootstrap_seed=61420000)
    for side, (name, checkpoint, _) in CHECKPOINTS.items():
        config[side].update(name=name, checkpoint=checkpoint)
        if panel == "s128n1":
            config[side]["search_config"]["seed"] = 61430000
    return config


def run_panel(panel: str, config: dict, output: Path, *, resume: bool) -> None:
    config_path = output / "configs" / f"{panel}.json"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    if config_path.exists():
        if json.loads(config_path.read_text(encoding="utf-8")) != config:
            raise SystemExit(f"Frozen config differs: {config_path}; use a new --output-dir")
    else:
        with config_path.open("x", encoding="utf-8") as handle:
            json.dump(config, handle, indent=2, sort_keys=True)
            handle.write("\n")
    command = [
        sys.executable, "-u", str(ROOT / "scripts/run_recorded_evaluation.py"),
        "--config", str(config_path),
        "--output", str(output / f"{panel}.json"),
        "--summary-every", "500",
        "--progress-every", "100",
    ]
    if resume:
        command.append("--resume")
    subprocess.run(command, cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT / "src")}, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=("all", *TEMPLATES), help="all runs GPU greedy, then S128N1")
    parser.add_argument(
        "--also-a4000", action="store_true",
        help="repeat the selected GPU panels with 4000 active games after the baseline",
    )
    parser.add_argument("--dry-run", action="store_true", help="print the configs without running games")
    parser.add_argument("--resume", action="store_true", help="resume stored pairs for the selected panels")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.also_a4000 and args.panel == "greedy-cpu":
        parser.error("--also-a4000 requires a GPU panel")
    panels = ("greedy", "s128n1") if args.panel == "all" else (args.panel,)
    configs = {panel: build_config(panel) for panel in panels}
    if args.also_a4000:
        for panel in panels:
            baseline = configs[panel]
            configs[f"{panel}-a4000"] = {
                **baseline,
                "execution": {**baseline["execution"], "total_active_games": 4000},
            }
    if args.dry_run:
        print(json.dumps(configs, indent=2, sort_keys=True))
        return

    for _, checkpoint, expected in CHECKPOINTS.values():
        path = ROOT / checkpoint
        if not path.is_file():
            parser.error(f"checkpoint missing: {path}")
        with path.open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != expected:
                parser.error(f"checkpoint SHA-256 mismatch: {path}")
    output = args.output_dir.resolve()
    for panel, config in configs.items():
        run_panel(panel, config, output, resume=args.resume)


if __name__ == "__main__":
    main()
