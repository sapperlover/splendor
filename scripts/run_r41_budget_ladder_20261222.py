#!/usr/bin/env python3
"""Same-checkpoint R41 search budget ladder: S256N8, S768N4, S384N8 vs S256N4."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from splendor.alphazero_recording import read_json, sha256, write_json
from splendor.evaluation import (
    FixedEvaluationConfig,
    read_completed_fixed_summary,
    run_fixed_evaluation,
)


TEMPLATE = ROOT / "configs/entity_attention_v1/evaluation_online_search_a_fpu_r37.json"
DEFAULT_CHECKPOINT = (
    ROOT / "runs/entity_attention_256x4_online_p60k_forever_20261203/rounds/round-040/checkpoints/final.pt"
)
DEFAULT_R41_SHA256 = "210c02dbc9a3883f4189bbfa60aa45bb561ef059a6e7c95bd6ddcc089f2ad6a1"
DEFAULT_OUTPUT = ROOT / "runs/r41_budget_ladder_20261222"
DEFAULT_PAIRS = 4000

SEEDS = {
    "seed_start": 66400000,
    "policy_seed_base": 66420000,
    "bootstrap_seed": 66440000,
    "search_seed": 66450000,
}

SUMMARY_FIELDS = (
    "passed",
    "completed_pairs",
    "total_pairs",
    "total_games",
    "valid_games",
    "a_wins",
    "draws",
    "a_losses",
    "win_rate_score",
    "a_first",
    "a_second",
    "paired_bootstrap",
    "mean_completed_player_turns",
    "mean_decisions",
    "policy_cycle_draws",
    "engineering_truncations",
    "exceptions",
    "illegal_actions",
    "invariant_failures",
)


@dataclass(frozen=True, slots=True)
class BudgetSpec:
    name: str
    a_label: str
    a_per_world: int
    a_worlds: int
    b_label: str
    b_per_world: int
    b_worlds: int

    @property
    def a_total(self) -> int:
        return self.a_per_world * self.a_worlds

    @property
    def b_total(self) -> int:
        return self.b_per_world * self.b_worlds


ARMS: dict[str, BudgetSpec] = {
    "s256n8_vs_s256n4": BudgetSpec("s256n8_vs_s256n4", "S256N8", 256, 8, "S256N4", 256, 4),
    "s768n4_vs_s256n4": BudgetSpec("s768n4_vs_s256n4", "S768N4", 768, 4, "S256N4", 256, 4),
    "s384n8_vs_s256n4": BudgetSpec("s384n8_vs_s256n4", "S384N8", 384, 8, "S256N4", 256, 4),
}
DEFAULT_ORDER = tuple(ARMS)


def build_panel_config(
    spec: BudgetSpec,
    checkpoint: Path,
    pairs: int,
    *,
    precision: str = "float32",
    total_active_games: int = 2000,
) -> dict[str, Any]:
    if type(pairs) is not int or pairs <= 0:
        raise ValueError("pairs must be a positive integer")
    checkpoint = Path(checkpoint).resolve()
    raw = read_json(TEMPLATE)
    raw.update(
        pairs=pairs,
        seed_start=SEEDS["seed_start"],
        policy_seed_base=SEEDS["policy_seed_base"],
        bootstrap_seed=SEEDS["bootstrap_seed"],
    )
    raw["execution"].update(
        total_active_games=total_active_games,
        precision=precision,
        actor_projection=False,
    )

    for side, label, total_sims, worlds in (
        ("policy_a", spec.a_label, spec.a_total, spec.a_worlds),
        ("policy_b", spec.b_label, spec.b_total, spec.b_worlds),
    ):
        raw[side].update(
            name=label,
            checkpoint=str(checkpoint),
            search_backend="native",
            search_config={
                **raw[side]["search_config"],
                "simulations": total_sims,
                "determinizations": worlds,
                "c_puct": 1.0,
                "fpu_reduction": 0.3,
                "root_noise_fraction": 0.0,
                "seed": SEEDS["search_seed"],
            },
        )
        raw[side].pop("chance_widening", None)

    raw["metadata"] = {
        "experiment": "r41_budget_ladder_20261222",
        "arm": spec.name,
        "pairs": pairs,
        "precision": precision,
        "policy_a_budget": {
            "notation": spec.a_label,
            "simulations_per_world": spec.a_per_world,
            "worlds": spec.a_worlds,
            "total_simulations": spec.a_total,
        },
        "policy_b_budget": {
            "notation": spec.b_label,
            "simulations_per_world": spec.b_per_world,
            "worlds": spec.b_worlds,
            "total_simulations": spec.b_total,
        },
        "temperature": 0.0,
    }
    FixedEvaluationConfig.from_dict(raw)
    return raw


def _format_ci(summary: dict[str, Any]) -> str:
    boot = summary.get("paired_bootstrap") or {}
    low = boot.get("ci_low")
    high = boot.get("ci_high")
    if isinstance(low, (int, float)) and isinstance(high, (int, float)):
        return f"[{100.0 * low:.2f}%, {100.0 * high:.2f}%]"
    return "n/a"


def _panel_summary_row(
    spec: BudgetSpec,
    config_path: Path,
    result_path: Path,
    summary: dict[str, Any],
    elapsed_sec: float | None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "arm": spec.name,
        "policy_a": f"{spec.a_label} (total {spec.a_total})",
        "policy_b": f"{spec.b_label} (total {spec.b_total})",
        "config": str(config_path),
        "result": str(result_path),
        "elapsed_sec": elapsed_sec,
    }
    row.update({field: summary.get(field) for field in SUMMARY_FIELDS})
    return row


def run_ladder(
    *,
    checkpoint: Path,
    expected_sha256: str | None,
    output: Path,
    arms: list[str],
    pairs: int,
    precision: str,
    total_active_games: int,
    dry_run: bool,
) -> dict[str, Any]:
    checkpoint = Path(checkpoint).resolve()
    output = Path(output).resolve()
    unknown = [arm for arm in arms if arm not in ARMS]
    if unknown:
        raise ValueError(f"unknown arm(s): {unknown}; expected subset of {list(DEFAULT_ORDER)}")
    if len(set(arms)) != len(arms):
        raise ValueError("arms must be unique")

    specs = [ARMS[name] for name in arms]
    configs = {
        spec.name: build_panel_config(
            spec,
            checkpoint,
            pairs,
            precision=precision,
            total_active_games=total_active_games,
        )
        for spec in specs
    }
    config_dir = output / "configs"
    plan = {
        "experiment": "r41_budget_ladder_20261222",
        "checkpoint": str(checkpoint),
        "expected_sha256": expected_sha256,
        "output": str(output),
        "pairs": pairs,
        "precision": precision,
        "total_active_games": total_active_games,
        "arms": arms,
        "seeds": dict(SEEDS),
        "configs": configs,
    }
    if dry_run:
        print(json.dumps(plan, ensure_ascii=False, indent=2, sort_keys=True), flush=True)
        return plan

    if not checkpoint.is_file():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint}")
    actual_sha256 = sha256(checkpoint)
    if expected_sha256 is not None and actual_sha256 != expected_sha256:
        raise ValueError(
            f"checkpoint sha256 mismatch for {checkpoint}: got {actual_sha256}, expected {expected_sha256}"
        )

    for spec in specs:
        config_path = config_dir / f"{spec.name}.json"
        result_path = output / f"{spec.name}.json"
        store_path = Path(f"{result_path}.games")
        if config_path.exists():
            if read_json(config_path) != configs[spec.name]:
                raise ValueError(f"frozen config differs: {config_path}")
        elif result_path.exists() or store_path.exists():
            raise ValueError(f"output exists without frozen config: {result_path}")

    os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "4")
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(ROOT / "runtime/torchinductor_cache"))

    for spec in specs:
        config_path = config_dir / f"{spec.name}.json"
        if not config_path.exists():
            write_json(config_path, configs[spec.name])

    panel_summaries: dict[str, dict[str, Any]] = {}
    elapsed_by_arm: dict[str, float | None] = {}
    for spec in specs:
        config_path = config_dir / f"{spec.name}.json"
        result_path = output / f"{spec.name}.json"
        store_path = Path(f"{result_path}.games")
        eval_config = FixedEvaluationConfig.from_dict(configs[spec.name])
        summary = read_completed_fixed_summary(eval_config, result_path)
        reused = summary is not None
        resume = False
        elapsed_sec: float | None = 0.0 if reused else None
        if summary is None:
            resume = result_path.exists() or store_path.exists()
            action = "resuming" if resume else "starting"
            print(
                f"[{spec.name}] {action}: {spec.a_label} (total {spec.a_total}) vs "
                f"{spec.b_label} (total {spec.b_total}), {pairs} pairs, precision={precision}",
                flush=True,
            )
            t0 = time.monotonic()
            run = run_fixed_evaluation(
                eval_config,
                result_path,
                resume=resume,
                require_scored_pairs=True,
                record_completion=True,
                progress_every=100,
                summary_every=200,
                progress_callback=lambda done, total, arm=spec.name: print(
                    f"[{arm}] {done}/{total} pairs", flush=True
                ),
            )
            elapsed_sec = round(time.monotonic() - t0, 2)
            summary = run.summary
        if not summary.get("passed"):
            raise RuntimeError(f"evaluation failed: {result_path}")
        panel_summaries[spec.name] = summary
        elapsed_by_arm[spec.name] = elapsed_sec
        status = "reused" if reused else ("resumed" if resume else "completed")
        score = 100.0 * float(summary["win_rate_score"])
        print(
            f"[{spec.name}] {status}: {score:.2f}% 95%CI {_format_ci(summary)} "
            f"({summary['a_wins']}-{summary['a_losses']}-{summary['draws']}, "
            f"{summary['completed_pairs']}/{summary['total_pairs']} pairs, elapsed={elapsed_sec}s)",
            flush=True,
        )

    summary_doc = {
        "experiment": "r41_budget_ladder_20261222",
        "checkpoint": {"path": str(checkpoint), "sha256": actual_sha256},
        "pairs": pairs,
        "precision": precision,
        "total_active_games": total_active_games,
        "seeds": dict(SEEDS),
        "arms": arms,
        "panels": {
            spec.name: _panel_summary_row(
                spec,
                config_dir / f"{spec.name}.json",
                output / f"{spec.name}.json",
                panel_summaries[spec.name],
                elapsed_by_arm[spec.name],
            )
            for spec in specs
        },
    }
    write_json(output / "summary.json", summary_doc)
    print(f"Summary written to {output / 'summary.json'}", flush=True)
    return summary_doc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--arms",
        nargs="+",
        choices=list(DEFAULT_ORDER),
        default=list(DEFAULT_ORDER),
        help="Matchups to run in order (default: all three).",
    )
    parser.add_argument("--pairs", type=int, default=DEFAULT_PAIRS)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument(
        "--expected-sha256",
        type=str,
        default=None,
        help="Optional SHA-256 verification. Defaults to R41 SHA when using the default checkpoint.",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--precision", choices=("float32", "float16", "bfloat16"), default="float32")
    parser.add_argument("--total-active-games", type=int, default=2000)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    expected_sha = args.expected_sha256
    if expected_sha is None and args.checkpoint.resolve() == DEFAULT_CHECKPOINT.resolve():
        expected_sha = DEFAULT_R41_SHA256

    run_ladder(
        checkpoint=args.checkpoint,
        expected_sha256=expected_sha,
        output=args.output,
        arms=args.arms,
        pairs=args.pairs,
        precision=args.precision,
        total_active_games=args.total_active_games,
        dry_run=args.dry_run,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
