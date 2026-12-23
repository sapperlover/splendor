#!/usr/bin/env python3
"""Train 384x8 color_v2 from scratch on the frozen R32-R41 100k pool and evaluate against R31."""

from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from offline_256x4_variants_20261214 import (
    DEFAULT_BASE_RUN,
    LABELS,
    PAIRS,
    PANELS,
    STEPS,
    freeze_json,
    latest_reached_validation_step,
    link_shared_labels,
    load_anchor,
    panel_config,
    prepare_arm,
    run_panel,
)
from splendor.alphazero_recording import read_json, sha256
from splendor.offline_outcome import OutcomeOfflineConfig, run
from splendor.offline_scratch import select_checkpoint


MODEL_PRESET = ROOT / "configs/entity_attention_v1/model_relations_color_v2_384x8.json"
ARM_NAME = "color_v2_384x8"
DEFAULT_OUTPUT = ROOT / "runs/scale_384x8_r32_r41_20261222" / ARM_NAME


def build_config(
    base_run: Path,
    *,
    loader_workers: int | None = None,
    learning_rate: float | None = None,
    weight_decay: float | None = None,
    compile_training: bool | None = None,
) -> tuple[OutcomeOfflineConfig, Path]:
    base_config_path = (base_run / "relations" / "config.json").resolve()
    raw = read_json(base_config_path)
    if raw["outcome_objective"] != "scalar_lambda" or raw["outcome_lambda_source"] != "archive_search":
        raise ValueError(f"Expected archived scalar lambda recipe: {base_config_path}")
    model_config = read_json(MODEL_PRESET)
    learner = dict(raw["learner"])
    if learning_rate is not None:
        learner["learning_rate"] = learning_rate
    if weight_decay is not None:
        learner["weight_decay"] = weight_decay
    raw.update(model_config=model_config, learner=learner, training_workers=4)
    if loader_workers is not None:
        raw["loader_workers"] = loader_workers
    if compile_training is not None:
        raw["compile_training"] = compile_training
    return OutcomeOfflineConfig.from_dict(raw), base_config_path


def train_and_evaluate(
    config: OutcomeOfflineConfig,
    output: Path,
    anchor: dict,
    shared_labels: Path,
    *,
    prepare_only: bool = False,
    skip_eval: bool = False,
    eval_reached: bool = False,
    eval_pairs: int = PAIRS,
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    link_shared_labels(output, shared_labels)

    if prepare_only:
        run(config, output, prepare_only=True, input_preparer=prepare_arm)
        return

    through_step = None
    if eval_reached:
        through_step = latest_reached_validation_step(output)
        print(f"Evaluating reached checkpoints through step {through_step} (skipping training).", flush=True)
    else:
        result = run(config, output, input_preparer=prepare_arm)
        if result["step"] != STEPS:
            raise RuntimeError(f"Training did not reach {STEPS}: {result}")

    selected = select_checkpoint(config, output, input_preparer=prepare_arm, through_step=through_step)
    if skip_eval:
        return

    torch.cuda.empty_cache()
    s_step = selected["selected_step"]
    for mode in PANELS:
        panel = panel_config(
            mode,
            f"{ARM_NAME}_best_{s_step}",
            selected["checkpoint"],
            selected["checkpoint_sha256"],
            anchor,
            pairs=eval_pairs,
        )
        run_panel(output, mode, panel)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-run", type=Path, default=DEFAULT_BASE_RUN)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--loader-workers", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None, help="override learner.learning_rate (default: base 1e-4)")
    parser.add_argument(
        "--weight-decay", type=float, default=None, help="override learner.weight_decay (default: base 1e-4)"
    )
    parser.add_argument("--compile-training", action="store_true", help="enable torch.compile during training")
    parser.add_argument("--eval-pairs", type=int, default=PAIRS)
    parser.add_argument("--prepare-only", action="store_true", help="freeze dataset/plan on CPU without training")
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

    base_run = args.base_run.resolve()
    output = args.output.resolve()
    if not args.prepare_only:
        torch.empty(1, device="cuda")

    config, base_config_path = build_config(
        base_run,
        loader_workers=args.loader_workers,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        compile_training=True if args.compile_training else None,
    )
    anchor = load_anchor(base_run)
    shared_labels = (base_run / "relations" / LABELS).resolve()
    labels_manifest = shared_labels / "manifest.json"
    if not labels_manifest.is_file():
        raise FileNotFoundError(labels_manifest)

    output.mkdir(parents=True, exist_ok=True)
    with (output / ".driver.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not args.eval_reached:
            freeze_json(
                output / "arm_experiment.json",
                {
                    "arm": ARM_NAME,
                    "model_preset": str(MODEL_PRESET.relative_to(ROOT)),
                    "model_preset_sha256": sha256(MODEL_PRESET),
                    "base_run": str(base_run),
                    "base_config": str(base_config_path),
                    "base_config_sha256": sha256(base_config_path),
                    "shared_labels": str(shared_labels),
                    "shared_labels_manifest_sha256": sha256(labels_manifest),
                    "evaluation_anchor": anchor,
                    "initialization": "random weights and fresh AdamW",
                    "training_steps": STEPS,
                    "model_config": config.model_config,
                    "learner": {
                        "learning_rate": config.learner.learning_rate,
                        "weight_decay": config.learner.weight_decay,
                        "batch_size": config.learner.batch_size,
                    },
                    "compile_training": config.compile_training,
                    "training_workers": config.training_workers,
                    "pairs_per_panel": args.eval_pairs,
                    "panels": list(PANELS),
                },
            )
        train_and_evaluate(
            config,
            output,
            anchor,
            shared_labels,
            prepare_only=args.prepare_only,
            skip_eval=args.skip_eval,
            eval_reached=args.eval_reached,
            eval_pairs=args.eval_pairs,
        )


if __name__ == "__main__":
    main()
