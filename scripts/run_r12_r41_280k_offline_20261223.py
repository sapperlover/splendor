#!/usr/bin/env python3
"""Train color_v2 (384x8 or 256x4) on the frozen R12-R41 ~280k pool (200k steps, val every 2.5k)."""

from __future__ import annotations

import argparse
import fcntl
import math
import os
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from offline_256x4_variants_20261214 import (
    LABELS,
    PAIRS,
    PANELS,
    freeze_json,
    latest_reached_validation_step,
    link_shared_labels,
    panel_config,
    run_panel,
)
from prepare_r12_r41_280k_pool_20261223 import DEFAULT_RUN_ROOT, prepare_pool
from splendor.alphazero_recording import read_json, sha256, write_json
from splendor.offline_outcome import OutcomeOfflineConfig, prepare_inputs, run
from splendor.offline_scratch import select_checkpoint


PRESETS = ROOT / "configs/entity_attention_v1"
RECIPE = PRESETS / "offline_256x4_cloud_latest100k_20261130.json"
DEFAULT_OUTPUT = ROOT / "runs/scale_r12_r41_280k_20261223"
STEPS = 200_000
VALIDATION_INTERVAL = 2_500
DEFAULT_LOADER_WORKERS = 8
PRIMARY_ARM = "color_v2_384x8"
ARMS = ("color_v2_384x8", "color_v2_256x4")


def model_config_for_arm(arm: str) -> dict:
    if arm == "color_v2_384x8":
        return read_json(PRESETS / "model_relations_color_v2_384x8.json")
    if arm == "color_v2_256x4":
        base = read_json(PRESETS / "model_relations_256x4.json")
        return base | {
            "architecture": "entity_attention_v2",
            "color_tokens": True,
            "color_v2": True,
        }
    raise ValueError(f"Unknown arm: {arm}")


def load_r31_anchor(parent: Path) -> dict:
    anchor_path = (parent / "rounds/round-030/checkpoints/final.pt").resolve()
    if not anchor_path.is_file():
        raise FileNotFoundError(anchor_path)
    return {"name": "p60k_R31_final", "path": str(anchor_path), "sha256": sha256(anchor_path)}


def arm_config(
    arm: str,
    pool: dict,
    pool_dir: Path,
    *,
    loader_workers: int = DEFAULT_LOADER_WORKERS,
) -> OutcomeOfflineConfig:
    raw = read_json(RECIPE)
    positions = pool["splits"]["train"]["positions"]
    batch_size = raw["learner"]["batch_size"]
    # Choose draw_exposures so math.ceil(draw_exposures * positions / batch_size) == STEPS.
    exposures = math.nextafter(STEPS * batch_size / positions, 0)
    if math.ceil(exposures * positions / batch_size) != STEPS:
        exposures = (STEPS - 0.5) * batch_size / positions
        if math.ceil(exposures * positions / batch_size) != STEPS:
            raise ValueError(f"Cannot hit exact steps_target={STEPS} for train positions={positions}")
    rounds = sorted(map(int, pool["round_counts"]))
    learner = dict(raw["learner"])
    learner["checkpoint_every_steps"] = VALIDATION_INTERVAL
    raw.update(
        model_config=model_config_for_arm(arm),
        learner=learner,
        manifest=str(pool_dir / "pool_games.jsonl"),
        manifest_sha256=pool["manifest_sha256"],
        first_round=rounds[0] + 1,
        last_round=rounds[-1] + 1,
        expected_games_per_round={str(i + 1): pool["round_counts"][str(i)] for i in rounds},
        draw_exposures=exposures,
        cache_mib=pool["cache_mib"],
        validation_cache_mib=pool["validation_cache_mib"],
        loader_workers=loader_workers,
        training_workers=4,
    )
    return OutcomeOfflineConfig.from_dict(raw)


def validation_steps_schedule(steps: int = STEPS, interval: int = VALIDATION_INTERVAL) -> list[int]:
    if interval <= 0 or steps <= 0:
        raise ValueError("steps and interval must be positive")
    schedule = list(range(interval, steps, interval))
    if not schedule or schedule[-1] != steps:
        schedule.append(steps)
    return schedule


def make_arm_preparer(expected_games: int):
    def prepare_arm(config: OutcomeOfflineConfig, output: Path):
        prepared = prepare_inputs(config, output)
        plan = prepared[-1]
        if plan["steps_target"] != STEPS or plan["games"] != expected_games:
            raise ValueError(
                f"Expected steps_target={STEPS} and games={expected_games}, "
                f"got steps_target={plan['steps_target']}, games={plan['games']}"
            )
        plan["validation_interval_steps"] = VALIDATION_INTERVAL
        plan["validation_steps"] = validation_steps_schedule(STEPS, VALIDATION_INTERVAL)
        write_json(output / "plan.json", plan)
        return prepared

    return prepare_arm


def train_and_evaluate(
    arm: str,
    config: OutcomeOfflineConfig,
    output: Path,
    anchor: dict,
    expected_games: int,
    *,
    shared_labels: Path | None = None,
    prepare_only: bool = False,
    generate_targets_only: bool = False,
    skip_eval: bool = False,
    eval_reached: bool = False,
    eval_pairs: int = PAIRS,
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    if shared_labels is not None:
        link_shared_labels(output, shared_labels)

    preparer = make_arm_preparer(expected_games)
    if prepare_only:
        run(config, output, prepare_only=True, input_preparer=preparer)
        return
    if generate_targets_only:
        run(config, output, generate_targets_only=True, input_preparer=preparer)
        return

    through_step = None
    if eval_reached:
        through_step = latest_reached_validation_step(output)
        print(f"Evaluating reached checkpoints through step {through_step} (skipping training).", flush=True)
    else:
        result = run(config, output, input_preparer=preparer)
        if result["step"] != STEPS:
            raise RuntimeError(f"Training did not reach {STEPS}: {result}")

    selected = select_checkpoint(config, output, input_preparer=preparer, through_step=through_step)
    if skip_eval:
        return

    torch.cuda.empty_cache()
    s_step = selected["selected_step"]
    for mode in PANELS:
        panel = panel_config(
            mode,
            f"{arm}_280k_best_{s_step}",
            selected["checkpoint"],
            selected["checkpoint_sha256"],
            anchor,
            pairs=eval_pairs,
        )
        run_panel(output, mode, panel)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, default=PRIMARY_ARM)
    parser.add_argument("--parent", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--loader-workers", type=int, default=DEFAULT_LOADER_WORKERS)
    parser.add_argument("--census-workers", type=int, default=DEFAULT_LOADER_WORKERS)
    parser.add_argument("--eval-pairs", type=int, default=PAIRS)
    parser.add_argument("--prepare-only", action="store_true", help="freeze pool/dataset/plan on CPU without training")
    parser.add_argument(
        "--generate-targets-only",
        action="store_true",
        help="prepare pool and generate archived search lambda targets on CPU without training",
    )
    parser.add_argument("--skip-eval", action="store_true", help="stop after training and checkpoint selection")
    parser.add_argument(
        "--eval-reached",
        action="store_true",
        help="skip training and evaluate the best full-validation checkpoint reached so far",
    )
    args = parser.parse_args()

    os.chdir(ROOT)
    os.environ["PYTHONPATH"] = str(ROOT / "src")
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(variable, "1")
    os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "4")
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(ROOT / "runtime/torchinductor_cache"))

    parent = args.parent.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if not args.prepare_only and not args.generate_targets_only:
        torch.empty(1, device="cuda")

    output.mkdir(parents=True, exist_ok=True)
    pool_dir = output / "pool"
    with (output / ".pool.lock").open("a") as pool_lock:
        fcntl.flock(pool_lock, fcntl.LOCK_EX)
        pool = prepare_pool(parent, pool_dir, args.census_workers)

    anchor = load_r31_anchor(parent)
    config = arm_config(args.arm, pool, pool_dir, loader_workers=args.loader_workers)
    arm_dir = output / args.arm
    arm_dir.mkdir(parents=True, exist_ok=True)

    shared_labels = None
    if args.arm != PRIMARY_ARM:
        candidate = (output / PRIMARY_ARM / LABELS).resolve()
        if (candidate / "manifest.json").is_file():
            shared_labels = candidate

    with (arm_dir / ".driver.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not args.eval_reached:
            freeze_json(
                arm_dir / "arm_experiment.json",
                {
                    "arm": args.arm,
                    "pool_manifest": str(pool_dir / "pool_games.jsonl"),
                    "pool_manifest_sha256": pool["manifest_sha256"],
                    "pool_games": pool["games"],
                    "splits": pool["splits"],
                    "cache_mib": config.cache_mib,
                    "validation_cache_mib": config.validation_cache_mib,
                    "evaluation_anchor": anchor,
                    "initialization": "random weights and fresh AdamW",
                    "training_steps": STEPS,
                    "validation_interval_steps": VALIDATION_INTERVAL,
                    "validation_checkpoints": len(validation_steps_schedule(STEPS, VALIDATION_INTERVAL)),
                    "model_config": config.model_config,
                    "learner": {
                        "learning_rate": config.learner.learning_rate,
                        "weight_decay": config.learner.weight_decay,
                        "batch_size": config.learner.batch_size,
                        "checkpoint_every_steps": config.learner.checkpoint_every_steps,
                    },
                    "training_workers": config.training_workers,
                    "loader_workers": config.loader_workers,
                    "pairs_per_panel": args.eval_pairs,
                    "panels": list(PANELS),
                },
            )
        train_and_evaluate(
            args.arm,
            config,
            arm_dir,
            anchor,
            pool["games"],
            shared_labels=shared_labels,
            prepare_only=args.prepare_only,
            generate_targets_only=args.generate_targets_only,
            skip_eval=args.skip_eval,
            eval_reached=args.eval_reached,
            eval_pairs=args.eval_pairs,
        )


if __name__ == "__main__":
    main()
