#!/usr/bin/env python3
"""Compare two later 256x4 validation checkpoints with step 101397."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "runtime/256x4_later_vs_best_2000pair_20261201"
CHECKPOINT_DIR = Path("runs/entity_attention_256x4_cloud_latest100k_20261130/checkpoints")
BEST_STEP = 101397
CANDIDATE_STEPS = (135196, 168995)
TEMPLATES = {
    "greedy": "evaluation_greedy_cloud_eager_r43.json",
    "s128n1": "evaluation_online_search_a_fpu_r37.json",
}
CHECKPOINT_SHA256 = {
    BEST_STEP: "7b9a69b5eb53a083fd9bcdba76dc43b5fffaa1bfd991a87864b9f2ff60687abf",
    135196: "0a219fc02d99dcb9b14336ab3c6af6f7a3bf0224f248314c6d5adbb2f459454f",
    168995: "cf92e4d61d5f498078a824a6e8d4dc73b09f30715627078e573907447b8ab028",
}


def checkpoint_path(step: int) -> Path:
    return CHECKPOINT_DIR / f"step-{step:09d}.pt"


def build_config(mode: str, candidate_step: int) -> dict:
    template = ROOT / "configs/entity_attention_v1" / TEMPLATES[mode]
    config = json.loads(template.read_text(encoding="utf-8"))
    config.update(pairs=2000, seed_start=61500000, policy_seed_base=61510000, bootstrap_seed=61520000)
    config["execution"]["total_active_games"] = 4000
    for side, step in (("policy_a", candidate_step), ("policy_b", BEST_STEP)):
        config[side].update(name=f"256x4_latest100k_step{step}", checkpoint=str(checkpoint_path(step)))
        if mode == "s128n1":
            config[side]["search_config"]["seed"] = 61530000
    return config


def run_panel(name: str, config: dict, *, resume: bool) -> None:
    config_path = OUTPUT / "configs" / f"{name}.json"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    if config_path.exists():
        if json.loads(config_path.read_text(encoding="utf-8")) != config:
            raise SystemExit(f"Frozen config differs: {config_path}")
    else:
        with config_path.open("x", encoding="utf-8") as handle:
            json.dump(config, handle, indent=2, sort_keys=True)
            handle.write("\n")
    command = [
        sys.executable, "-u", str(ROOT / "scripts/run_recorded_evaluation.py"),
        "--config", str(config_path),
        "--output", str(OUTPUT / f"{name}.json"),
        "--summary-every", "200",
        "--progress-every", "100",
    ]
    if resume:
        command.append("--resume")
    subprocess.run(command, cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT / "src")}, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="print the configs without running games")
    parser.add_argument("--resume", action="store_true", help="resume stored pairs for all panels")
    args = parser.parse_args()
    configs = {
        f"{mode}_step{step}_vs_step{BEST_STEP}": build_config(mode, step)
        for mode in TEMPLATES
        for step in CANDIDATE_STEPS
    }
    if args.dry_run:
        print(json.dumps(configs, indent=2, sort_keys=True))
        return
    for step, expected in CHECKPOINT_SHA256.items():
        path = ROOT / checkpoint_path(step)
        if not path.is_file():
            parser.error(f"checkpoint missing: {path}")
        with path.open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != expected:
                parser.error(f"checkpoint SHA-256 mismatch: {path}")
    for name, config in configs.items():
        run_panel(name, config, resume=args.resume)


if __name__ == "__main__":
    main()
