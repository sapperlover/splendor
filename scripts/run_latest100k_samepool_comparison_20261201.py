#!/usr/bin/env python3
"""Fit the latest-100k 128x2/256x4 controls and evaluate their selected checkpoints."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from splendor.alphazero_recording import read_json, sha256, write_json
from splendor.offline_outcome import OutcomeOfflineConfig, prepare_inputs, run
from splendor.offline_scratch import checkpoint_path, select_checkpoint


REFERENCE = ROOT / "runs/entity_attention_256x4_cloud_latest100k_20261130"
POOL = ROOT / "runtime/entity_attention_256x4_cloud_latest100k_20261130/pool"
PRESETS = ROOT / "configs/entity_attention_v1"
RUNTIME = ROOT / "runtime/latest100k_samepool_comparison_20261201"
ARMS = {
    "small": (ROOT / "runs/entity_attention_128x2_samepool_latest100k_20261201", "model_relations_128x2.json"),
    "large": (ROOT / "runs/entity_attention_256x4_samepool_latest100k_20261201", "model_relations_256x4.json"),
}
LABELS = Path("lambda_targets/archived_search")
STOP_STEP = 185895
HISTORICAL_BEST_STEP = 101397
HISTORICAL_BEST_SHA = "7b9a69b5eb53a083fd9bcdba76dc43b5fffaa1bfd991a87864b9f2ff60687abf"
CONFIG_SHA = "9855a4ee061367df766052ec1c7b041d325a5d8de4da08443ee3449732b276c5"
DATASET_DIGEST = "21a815bd2d91fce96b1fc0d974d7c8e52a55f500de07edca94261721c20666d8"
TARGET_SHA = "ff510f7d0af08196ce4c34625b54f52b1e96996b2f14a5b73b3465400581c5aa"
MASK_SHA = "32fcdccd11644c5cda11a4f62c954e89b497a177e9fbc74de43ce5c410d40a74"
TEMPLATES = {
    "greedy": "evaluation_greedy_cloud_eager_r43.json",
    "s128n1": "evaluation_online_search_a_fpu_r37.json",
}


def load_reference(pool_dir: Path) -> tuple[OutcomeOfflineConfig, dict]:
    path = REFERENCE / "config.json"
    if sha256(path) != CONFIG_SHA:
        raise ValueError(f"Original 256x4 recipe changed: {path}")
    raw = read_json(path)
    manifest = pool_dir / "pool_games.jsonl"
    if sha256(manifest) != raw["manifest_sha256"]:
        raise ValueError(f"Frozen 100k pool manifest changed: {manifest}")
    if raw["model_config"] != read_json(PRESETS / ARMS["large"][1]):
        raise ValueError("256x4 model preset differs from the original run")
    raw["manifest"] = str(manifest)
    config = OutcomeOfflineConfig.from_dict(raw)
    plan = read_json(REFERENCE / "plan.json")
    if STOP_STEP not in plan["validation_steps"] or read_json(REFERENCE / "dataset.json")["digest"] != DATASET_DIGEST:
        raise ValueError("Reference training horizon or dataset differs")
    labels = REFERENCE / LABELS
    identity = read_json(labels / "manifest.json")
    if (identity["identity"]["dataset_digest"] != DATASET_DIGEST
            or identity["target_sha256"] != TARGET_SHA or identity["mask_sha256"] != MASK_SHA
            or sha256(labels / "targets.npy") != TARGET_SHA or sha256(labels / "mask.npy") != MASK_SHA):
        raise ValueError("Reference archived-search lambda targets changed")
    return config, plan


def historical_best() -> dict:
    path = checkpoint_path(REFERENCE, HISTORICAL_BEST_STEP)
    if sha256(path) != HISTORICAL_BEST_SHA:
        raise ValueError(f"Original 256x4 best checkpoint changed: {path}")
    return {"selected_step": HISTORICAL_BEST_STEP, "checkpoint": str(path),
            "checkpoint_sha256": HISTORICAL_BEST_SHA}


def train_and_select(config: OutcomeOfflineConfig, output: Path, reference_plan: dict, *,
                     profile_steps: int, profile_warmup_steps: int) -> dict:
    target_dir = output / LABELS
    source_dir = REFERENCE / LABELS
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    if not target_dir.exists():
        target_dir.symlink_to(source_dir, target_is_directory=True)
    if target_dir.resolve() != source_dir.resolve():
        raise ValueError(f"Run must use the original archived-search lambda files: {target_dir}")
    progress_path = output / "progress.json"
    step = read_json(progress_path)["step"] if progress_path.exists() else 0
    if step > STOP_STEP:
        raise ValueError(f"{output} is already beyond step {STOP_STEP}")
    cap_validation = output / "full_validation" / f"step-{STOP_STEP:09d}.json"
    if step < STOP_STEP or not cap_validation.is_file():
        result = run(config, output, stop_at_step=STOP_STEP,
                     profile_steps=profile_steps, profile_warmup_steps=profile_warmup_steps)
        if result["step"] != STOP_STEP:
            raise RuntimeError(f"Training stopped before step {STOP_STEP}: {result}")
        torch.cuda.empty_cache()

    def prepare_for_selection(requested_config, run_dir):
        prepared = prepare_inputs(requested_config, run_dir)
        plan = prepared[-1]
        for field in ("steps_target", "validation_steps", "fixed_validation_digest", "splits", "sampling"):
            if plan[field] != reference_plan[field]:
                raise ValueError(f"Same-pool run differs in {field}: {run_dir}")
        if read_json(run_dir / "dataset.json")["digest"] != DATASET_DIGEST:
            raise ValueError(f"Same-pool run has a different dataset: {run_dir}")
        return prepared

    selected = select_checkpoint(config, output, input_preparer=prepare_for_selection, through_step=STOP_STEP)
    return {
        "selected_step": selected["selected_step"],
        "checkpoint": selected["checkpoint"],
        "checkpoint_sha256": selected["checkpoint_sha256"],
        "selection_objective": selected["selection_objective"],
    }


def evaluation_config(mode: str, small: dict, large: dict) -> dict:
    config = read_json(PRESETS / TEMPLATES[mode])
    config.update(pairs=4000, seed_start=61600000, policy_seed_base=61610000, bootstrap_seed=61620000)
    config["execution"]["total_active_games"] = 4000
    for side, model, selected in (("policy_a", "128x2", small), ("policy_b", "256x4", large)):
        config[side].update(name=f"{model}_samepool_step{selected['selected_step']}",
                            checkpoint=selected["checkpoint"])
        if mode == "s128n1":
            config[side]["search_config"]["seed"] = 61630000
    config["metadata"] = {"policy_a_sha256": small["checkpoint_sha256"],
                          "policy_b_sha256": large["checkpoint_sha256"]}
    return config


def evaluate(output: Path, small: dict, large: dict) -> None:
    for mode in TEMPLATES:
        config = evaluation_config(mode, small, large)
        config_path = output / "configs" / f"{mode}.json"
        if config_path.exists():
            if read_json(config_path) != config:
                raise ValueError(f"Frozen evaluation differs: {config_path}")
        else:
            write_json(config_path, config)
        subprocess.run(
            [sys.executable, "-u", str(ROOT / "scripts/run_recorded_evaluation.py"),
             "--config", str(config_path), "--output", str(output / f"{mode}.json"),
             "--summary-every", "500", "--progress-every", "100", "--resume"],
            cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT / "src")}, check=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("small", "large", "both"),
                        help="small uses the original 256x4 best; both trains a fresh 256x4 reference")
    parser.add_argument("--pool-dir", type=Path, default=POOL)
    parser.add_argument("--compile-training", action="store_true", help="enable torch.compile for new training steps")
    parser.add_argument("--profile-steps", type=int, default=0, help="training updates to time per arm")
    parser.add_argument("--profile-warmup-steps", type=int, default=20, help="updates to skip before timing")
    parser.add_argument("--check", action="store_true", help="check inputs and print the plan without training")
    args = parser.parse_args()
    if args.profile_steps < 0 or args.profile_warmup_steps < 0:
        parser.error("training profile counts must be nonnegative")
    base, reference_plan = load_reference(args.pool_dir.resolve())
    if args.compile_training:
        base = replace(base, compile_training=True)
    reference = historical_best() if args.arm == "small" else None
    arms = tuple(ARMS) if args.arm == "both" else (args.arm,)
    configs = {arm: replace(base, model_config=read_json(PRESETS / ARMS[arm][1])) for arm in arms}
    print(json.dumps({
        "arm": args.arm,
        "initialization": "random weights and fresh AdamW",
        "stop_at_step": STOP_STEP,
        "timing": {"warmup_steps": args.profile_warmup_steps, "sample_steps": args.profile_steps},
        "validation_steps": [step for step in reference_plan["validation_steps"] if step <= STOP_STEP],
        "training": {arm: {"output": str(ARMS[arm][0]), "config": asdict(configs[arm])} for arm in arms},
        "reference": reference,
        "evaluation": None if args.arm == "large" else {"pairs_per_mode": 4000, "modes": list(TEMPLATES)},
    }, ensure_ascii=False, indent=2), flush=True)
    if args.check:
        return

    RUNTIME.mkdir(parents=True, exist_ok=True)
    with (RUNTIME / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        selected = {
            arm: train_and_select(configs[arm], ARMS[arm][0], reference_plan,
                                  profile_steps=args.profile_steps, profile_warmup_steps=args.profile_warmup_steps)
            for arm in arms
        }
        print(json.dumps({"selected": selected}, ensure_ascii=False, indent=2), flush=True)
        if args.arm == "small":
            evaluate(RUNTIME / "original_large", selected["small"], reference)
        elif args.arm == "both":
            evaluate(RUNTIME / "fresh_large", selected["small"], selected["large"])


if __name__ == "__main__":
    main()
