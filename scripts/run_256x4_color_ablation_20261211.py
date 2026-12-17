#!/usr/bin/env python3
"""Fit the three 256x4 color variants on p60k R32–R41 and evaluate against R31."""

from __future__ import annotations

import argparse
import fcntl
import math
import os
from pathlib import Path
import subprocess
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prepare_256x4_color_ablation_20261211 import prepare_pool
from splendor.alphazero_recording import read_json, sha256, write_json
from splendor.offline_outcome import OutcomeOfflineConfig, prepare_inputs, run
from splendor.offline_scratch import select_checkpoint


PRESETS = ROOT / "configs/entity_attention_v1"
RECIPE = PRESETS / "offline_256x4_cloud_latest100k_20261130.json"
DEFAULT_PARENT = ROOT / "runs/entity_attention_256x4_online_p60k_forever_20261203"
DEFAULT_OUTPUT = ROOT / "runs/color_ablation_r32_r41_20261211"
STEPS = 200_000
PAIRS = 10_000
LABELS = Path("lambda_targets/archived_search")
ARMS = {
    "relations": {"color_tokens": False, "value_readout": "global_players_market"},
    "color_market": {"color_tokens": True, "value_readout": "global_players_market"},
    "color_all": {"color_tokens": True, "value_readout": "global_players_all"},
}
PANELS = {
    "greedy": "evaluation_greedy_cloud_eager_r43.json",
    "s128n1": "evaluation_online_search_a_fpu_r37.json",
}


def freeze_json(path, value):
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f"Frozen experiment definition changed: {path}")
    else:
        write_json(path, value)


def arm_config(arm, pool, pool_dir, loader_workers):
    raw = read_json(RECIPE)
    positions = pool["splits"]["train"]["positions"]
    # The existing exposure-based planner rounds up to a whole update.
    exposures = math.nextafter(STEPS * raw["learner"]["batch_size"] / positions, 0)
    rounds = sorted(map(int, pool["round_counts"]))
    model = read_json(PRESETS / "model_relations_256x4.json") | ARMS[arm]
    raw.update(
        model_config=model, manifest=str(pool_dir / "pool_games.jsonl"),
        manifest_sha256=pool["manifest_sha256"],
        first_round=rounds[0] + 1, last_round=rounds[-1] + 1,
        expected_games_per_round={str(i + 1): pool["round_counts"][str(i)] for i in rounds},
        draw_exposures=exposures, cache_mib=pool["cache_mib"],
        validation_cache_mib=pool["validation_cache_mib"], loader_workers=loader_workers,
    )
    return OutcomeOfflineConfig.from_dict(raw)


def prepare_arm(config, output):
    prepared = prepare_inputs(config, output)
    plan = prepared[-1]
    if plan["steps_target"] != STEPS or plan["games"] != 100_000:
        raise ValueError("Color comparison requires exactly 200k updates and 100k source games")
    return prepared


def panel_config(mode, arm, selected, anchor):
    config = read_json(PRESETS / PANELS[mode])
    config.update(pairs=PAIRS, seed_start=63200000, policy_seed_base=63220000, bootstrap_seed=63240000)
    config["execution"]["total_active_games"] = 4000
    config["policy_a"].update(name=f"{arm}_best_{selected['selected_step']}", checkpoint=selected["checkpoint"])
    config["policy_b"].update(name="p60k_R31_final", checkpoint=anchor["path"])
    for side in ("policy_a", "policy_b"):
        if mode == "s128n1":
            config[side]["search_config"]["seed"] = 63250000
    config["metadata"] = {"policy_a_sha256": selected["checkpoint_sha256"], "policy_b_sha256": anchor["sha256"]}
    return config


def train_and_evaluate(arm, config, output, anchor, shared_labels):
    output.mkdir(parents=True, exist_ok=True)
    labels = output / LABELS
    if labels != shared_labels:
        labels.parent.mkdir(exist_ok=True)
        if not labels.is_symlink() and not labels.exists():
            labels.symlink_to(shared_labels, target_is_directory=True)
        if labels.resolve() != shared_labels:
            raise ValueError(f"Color arms must use the same frozen archive labels: {labels}")

    result = run(config, output, input_preparer=prepare_arm)
    if result["step"] != STEPS:
        raise RuntimeError(f"Training did not reach {STEPS}: {result}")
    selected = select_checkpoint(config, output, input_preparer=prepare_arm)
    torch.cuda.empty_cache()
    for mode in PANELS:
        panel = panel_config(mode, arm, selected, anchor)
        config_path = output / "evaluation" / f"{mode}.config.json"
        freeze_json(config_path, panel)
        subprocess.run(
            [sys.executable, "-u", str(ROOT / "scripts/run_recorded_evaluation.py"),
             "--config", str(config_path), "--output", str(output / "evaluation" / f"{mode}.json"),
             "--summary-every", "500", "--progress-every", "100", "--resume"],
            cwd=ROOT, check=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, default=DEFAULT_PARENT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--loader-workers", type=int, default=12)
    parser.add_argument("--prepare-only", action="store_true", help="freeze the pool and shared labels on CPU")
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    args = parser.parse_args()
    os.chdir(ROOT)
    os.environ["PYTHONPATH"] = str(ROOT / "src")
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(variable, "1")
    os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "4")
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(ROOT / "runtime/torchinductor_cache"))

    output = args.output.resolve()
    parent = args.parent.resolve()
    if not args.prepare_only:
        torch.empty(1, device="cuda")
    anchor_path = parent / "rounds/round-030/checkpoints/final.pt"
    anchor = {"path": str(anchor_path), "sha256": sha256(anchor_path)}
    pool_dir = output / "pool"
    output.mkdir(parents=True, exist_ok=True)
    shared_labels = output / "relations" / LABELS
    with (output / ".experiment-prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        pool = prepare_pool(parent, pool_dir, args.loader_workers)
        configs = {arm: arm_config(arm, pool, pool_dir, args.loader_workers) for arm in ARMS}
        freeze_json(output / "experiment.json", {
            "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "parent": str(parent), "evaluation_anchor": anchor, "pool_manifest_sha256": pool["manifest_sha256"],
            "initialization": "random weights and fresh AdamW",
            "archive_round_indices": [136, 145], "training_steps": STEPS, "arms": ARMS,
            "pairs_per_panel": PAIRS, "panels": list(PANELS), "recipe_sha256": sha256(RECIPE),
        })
        if not (shared_labels / "manifest.json").is_file():
            run(configs["relations"], output / "relations", generate_targets_only=True,
                input_preparer=prepare_arm)
    if args.prepare_only:
        return
    for arm in args.arms:
        directory = output / arm
        directory.mkdir(exist_ok=True)
        with (directory / ".driver.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            train_and_evaluate(arm, configs[arm], directory, anchor, shared_labels)


if __name__ == "__main__":
    main()
