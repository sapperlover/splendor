#!/usr/bin/env python3
"""Shared offline R32-R41 100k runner for the 2026-12-14 256x4 attention variants."""

from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from prepare_256x4_variants_20261214 import MODELS
from splendor.alphazero_recording import read_json, sha256, write_json
from splendor.attention_variants import export_dual_selection
from splendor.offline_outcome import OutcomeOfflineConfig, prepare_inputs, run
from splendor.offline_scratch import select_checkpoint


PRESETS = ROOT / "configs/entity_attention_v1"
DEFAULT_BASE_RUN = ROOT / "runs/color_ablation_r32_r41_20261211"
DEFAULT_OUTPUT = ROOT / "runs/variants_r32_r41_20261214"
STEPS = 200_000
PAIRS = 10_000
LABELS = Path("lambda_targets/archived_search")
PANELS = {
    "greedy": "evaluation_greedy_cloud_eager_r43.json",
    "s128n1": "evaluation_online_search_a_fpu_r37.json",
}


def freeze_json(path: Path, value: dict) -> None:
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f"Frozen experiment definition changed: {path}")
    else:
        write_json(path, value)


def arm_config(arm: str, base_run: Path, loader_workers: int | None) -> tuple[OutcomeOfflineConfig, Path]:
    if arm not in MODELS:
        raise ValueError(f"Unknown variant arm: {arm}")
    base_config_path = (base_run / "relations" / "config.json").resolve()
    raw = read_json(base_config_path)
    if raw["outcome_objective"] != "scalar_lambda" or raw["outcome_lambda_source"] != "archive_search":
        raise ValueError(f"Expected archived scalar lambda recipe: {base_config_path}")
    raw.update(model_config=MODELS[arm], training_workers=4)
    if loader_workers is not None:
        raw["loader_workers"] = loader_workers
    return OutcomeOfflineConfig.from_dict(raw), base_config_path


def load_anchor(base_run: Path) -> dict:
    experiment_path = (base_run / "experiment.json").resolve()
    experiment = read_json(experiment_path)
    anchor = dict(experiment["evaluation_anchor"])
    anchor_path = Path(anchor["path"]).resolve()
    if not anchor_path.is_file():
        raise FileNotFoundError(anchor_path)
    if sha256(anchor_path) != anchor["sha256"]:
        raise ValueError(f"Evaluation anchor SHA-256 mismatch: {anchor_path}")
    anchor["path"] = str(anchor_path)
    return anchor


def prepare_arm(config: OutcomeOfflineConfig, output: Path):
    prepared = prepare_inputs(config, output)
    plan = prepared[-1]
    if plan["steps_target"] != STEPS or plan["games"] != 100_000:
        raise ValueError("R32-R41 offline comparison requires exactly 200k updates and 100k source games")
    return prepared


def panel_config(
    mode: str,
    policy_name: str,
    checkpoint_path: str,
    checkpoint_sha256: str,
    anchor: dict,
    *,
    pairs: int = PAIRS,
) -> dict:
    config = read_json(PRESETS / PANELS[mode])
    config.update(pairs=pairs, seed_start=63200000, policy_seed_base=63220000, bootstrap_seed=63240000)
    config["execution"]["total_active_games"] = 4000
    config["execution"]["actor_projection"] = False
    config["policy_a"].update(name=policy_name, checkpoint=str(Path(checkpoint_path).resolve()))
    config["policy_b"].update(name="p60k_R31_final", checkpoint=anchor["path"])
    for side in ("policy_a", "policy_b"):
        if mode == "s128n1":
            config[side]["search_config"]["seed"] = 63250000
    config["metadata"] = {"policy_a_sha256": checkpoint_sha256, "policy_b_sha256": anchor["sha256"]}
    return config


def run_panel(output: Path, stem: str, panel: dict) -> None:
    config_path = output / "evaluation" / f"{stem}.config.json"
    freeze_json(config_path, panel)
    subprocess.run(
        [
            sys.executable,
            "-u",
            str(ROOT / "scripts/run_recorded_evaluation.py"),
            "--config",
            str(config_path),
            "--output",
            str(output / "evaluation" / f"{stem}.json"),
            "--summary-every",
            "500",
            "--progress-every",
            "100",
            "--resume",
        ],
        cwd=ROOT,
        check=True,
    )


def link_shared_labels(output: Path, shared_labels: Path) -> None:
    if not (shared_labels / "manifest.json").is_file():
        raise FileNotFoundError(shared_labels / "manifest.json")
    labels = output / LABELS
    labels.parent.mkdir(parents=True, exist_ok=True)
    if not labels.is_symlink() and not labels.exists():
        labels.symlink_to(shared_labels, target_is_directory=True)
    if labels.resolve() != shared_labels:
        raise ValueError(f"Offline arms must share the frozen R32-R41 archive labels: {labels}")


def latest_reached_validation_step(output: Path) -> int:
    progress = read_json(output / "progress.json")
    plan = read_json(output / "plan.json")
    reached = [
        step
        for step in plan["validation_steps"]
        if step <= progress["step"]
        and (output / "full_validation" / f"step-{step:09d}.json").is_file()
        and (output / "checkpoints" / f"step-{step:09d}.pt").is_file()
    ]
    if not reached:
        raise ValueError(f"No completed full-validation step found in {output}")
    return max(reached)


def train_and_evaluate(
    arm: str,
    config: OutcomeOfflineConfig,
    output: Path,
    anchor: dict,
    shared_labels: Path,
    *,
    prepare_only: bool = False,
    skip_eval: bool = False,
    eval_reached: bool = False,
    best_dual_only: bool = False,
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
    dual_selected = None
    if config.model_config["architecture"] == "entity_attention_dual_v1":
        dual_selected = export_dual_selection(output, selected)

    if skip_eval:
        return

    torch.cuda.empty_cache()
    s_step = selected["selected_step"]
    if not best_dual_only:
        for mode in PANELS:
            panel = panel_config(
                mode,
                f"{arm}_best_{s_step}",
                selected["checkpoint"],
                selected["checkpoint_sha256"],
                anchor,
                pairs=eval_pairs,
            )
            run_panel(output, mode, panel)

    if dual_selected is not None:
        p_step = dual_selected["branches"]["policy"]["step"]
        v_step = dual_selected["branches"]["value"]["step"]
        dual_name = f"{arm}_best_dual_p{p_step}_v{v_step}"
        if best_dual_only or p_step != s_step:
            panel = panel_config(
                "greedy",
                dual_name,
                dual_selected["checkpoint"],
                dual_selected["checkpoint_sha256"],
                anchor,
                pairs=eval_pairs,
            )
            run_panel(output, "greedy_best_dual", panel)
        else:
            print(
                f"Skip duplicate greedy_best_dual: policy branch step ({p_step}) matches single-step selection ({s_step}).",
                flush=True,
            )
        if best_dual_only or (p_step, v_step) != (s_step, s_step):
            panel = panel_config(
                "s128n1",
                dual_name,
                dual_selected["checkpoint"],
                dual_selected["checkpoint_sha256"],
                anchor,
                pairs=eval_pairs,
            )
            run_panel(output, "s128n1_best_dual", panel)
        else:
            print(
                f"Skip duplicate s128n1_best_dual: both branches match single-step selection ({s_step}).",
                flush=True,
            )


def main(default_arm: str | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    if default_arm is None:
        parser.add_argument("--arm", choices=tuple(MODELS), required=True)
    parser.add_argument("--base-run", type=Path, default=DEFAULT_BASE_RUN)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--loader-workers", type=int, default=None)
    parser.add_argument("--eval-pairs", type=int, default=PAIRS)
    parser.add_argument("--prepare-only", action="store_true", help="freeze dataset/plan on CPU without training")
    parser.add_argument("--skip-eval", action="store_true", help="stop after training and checkpoint selection")
    parser.add_argument(
        "--eval-reached",
        action="store_true",
        help="skip training and evaluate the best checkpoints reached so far",
    )
    parser.add_argument(
        "--best-dual-only",
        action="store_true",
        help="for dual models, evaluate only best_dual.pt (skip single-step panels)",
    )
    args = parser.parse_args()
    arm = default_arm if default_arm is not None else args.arm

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

    config, base_config_path = arm_config(arm, base_run, args.loader_workers)
    anchor = load_anchor(base_run)
    shared_labels = (base_run / "relations" / LABELS).resolve()
    labels_manifest = shared_labels / "manifest.json"
    if not labels_manifest.is_file():
        raise FileNotFoundError(labels_manifest)

    arm_dir = output / arm
    arm_dir.mkdir(parents=True, exist_ok=True)
    with (arm_dir / ".driver.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not args.eval_reached:
            freeze_json(
                arm_dir / "arm_experiment.json",
                {
                    "arm": arm,
                    "base_run": str(base_run),
                    "base_config": str(base_config_path),
                    "base_config_sha256": sha256(base_config_path),
                    "shared_labels": str(shared_labels),
                    "shared_labels_manifest_sha256": sha256(labels_manifest),
                    "evaluation_anchor": anchor,
                    "initialization": "random weights and fresh AdamW",
                    "training_steps": STEPS,
                    "model_config": config.model_config,
                    "training_workers": config.training_workers,
                    "pairs_per_panel": args.eval_pairs,
                    "panels": list(PANELS),
                },
            )
        train_and_evaluate(
            arm,
            config,
            arm_dir,
            anchor,
            shared_labels,
            prepare_only=args.prepare_only,
            skip_eval=args.skip_eval,
            eval_reached=args.eval_reached,
            best_dual_only=args.best_dual_only,
            eval_pairs=args.eval_pairs,
        )


if __name__ == "__main__":
    main()
