"""R41 P3.2 same-checkpoint native N4 versus native_chance/CPW arenas."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from splendor.alphazero_recording import read_json, write_json
from splendor.evaluation import (
    FixedEvaluationConfig,
    read_completed_fixed_summary,
    run_fixed_evaluation,
)


ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "configs/entity_attention_v1/evaluation_online_search_a_fpu_r37.json"
OPPONENT_NAME = "native_n4"
CANDIDATES: dict[str, dict[str, float] | None] = {
    "chance": None,
    "cpw025": {"k": 0.25, "alpha": 0.5},
    "cpw05": {"k": 0.5, "alpha": 0.5},
    "cpw1": {"k": 1.0, "alpha": 0.5},
}
SEEDS = {
    1024: {
        "seed_start": 66200000,
        "policy_seed_base": 66220000,
        "bootstrap_seed": 66240000,
        "search_seed": 66250000,
    },
    3072: {
        "seed_start": 66300000,
        "policy_seed_base": 66320000,
        "bootstrap_seed": 66340000,
        "search_seed": 66350000,
    },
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


def _candidate_names(candidates: list[str]) -> list[str]:
    names = list(candidates)
    if not names:
        raise ValueError("candidates must not be empty")
    unknown = [name for name in names if name not in CANDIDATES]
    if unknown:
        raise ValueError(f"unknown arena candidate(s): {unknown}")
    if len(set(names)) != len(names):
        raise ValueError("candidates must be unique")
    return names


def panel_config(candidate: str, checkpoint: Path, budget: int, pairs: int) -> dict[str, Any]:
    """Build and validate one candidate-versus-native-N4 fixed evaluation config."""
    if candidate not in CANDIDATES:
        raise ValueError(f"unknown arena candidate: {candidate!r}")
    if type(budget) is not int or budget not in SEEDS:
        raise ValueError(f"budget must be one of {sorted(SEEDS)}")
    if type(pairs) is not int or pairs <= 0:
        raise ValueError("pairs must be a positive integer")

    checkpoint = Path(checkpoint).resolve()
    seeds = SEEDS[budget]
    widening = CANDIDATES[candidate]
    raw = read_json(TEMPLATE)
    raw.update(
        pairs=pairs,
        seed_start=seeds["seed_start"],
        policy_seed_base=seeds["policy_seed_base"],
        bootstrap_seed=seeds["bootstrap_seed"],
    )
    raw["execution"].update(total_active_games=2000, precision="float32")

    raw["policy_a"].update(
        name=candidate,
        checkpoint=str(checkpoint),
        search_backend="native_chance",
        search_config={
            **raw["policy_a"]["search_config"],
            "simulations": budget,
            "determinizations": 1,
            "c_puct": 1.0,
            "fpu_reduction": 0.3,
            "root_noise_fraction": 0.0,
            "seed": seeds["search_seed"],
        },
    )
    raw["policy_a"].pop("chance_widening", None)
    if widening is not None:
        raw["policy_a"]["chance_widening"] = dict(widening)

    raw["policy_b"].update(
        name=OPPONENT_NAME,
        checkpoint=str(checkpoint),
        search_backend="native",
        search_config={
            **raw["policy_b"]["search_config"],
            "simulations": budget,
            "determinizations": 4,
            "c_puct": 1.0,
            "fpu_reduction": 0.3,
            "root_noise_fraction": 0.0,
            "seed": seeds["search_seed"],
        },
    )
    raw["policy_b"].pop("chance_widening", None)
    raw["metadata"] = {
        "experiment": "r41_p3_arena",
        "candidate": candidate,
        "budget": budget,
        "pairs": pairs,
        "chance_widening": None if widening is None else dict(widening),
        "opponent": {
            "name": OPPONENT_NAME,
            "search_backend": "native",
            "determinizations": 4,
        },
        "temperature": 0.0,
    }
    FixedEvaluationConfig.from_dict(raw)
    return raw


def _panel_summary(candidate: str, config_path: Path, result_path: Path,
                   summary: dict[str, Any]) -> dict[str, Any]:
    widening = CANDIDATES[candidate]
    row = {
        "candidate": candidate,
        "config": str(config_path),
        "result": str(result_path),
        "chance_widening": None if widening is None else dict(widening),
    }
    row.update({field: summary.get(field) for field in SUMMARY_FIELDS})
    return row


def arena(checkpoint: Path, output: Path, candidates: list[str], budget: int,
          pairs: int, dry_run: bool):
    """Run or resume same-checkpoint P3.2 arenas for one budget."""
    checkpoint = Path(checkpoint).resolve()
    output = Path(output).resolve()
    names = _candidate_names(candidates)
    if type(budget) is not int or budget not in SEEDS:
        raise ValueError(f"budget must be one of {sorted(SEEDS)}")
    if type(pairs) is not int or pairs <= 0:
        raise ValueError("pairs must be a positive integer")

    configs = {
        name: panel_config(name, checkpoint, budget, pairs)
        for name in names
    }
    budget_dir = output / "arena" / f"s{budget}"
    config_dir = budget_dir / "configs"
    plan = {
        "experiment": "r41_p3_arena",
        "checkpoint": str(checkpoint),
        "output": str(budget_dir),
        "budget": budget,
        "pairs": pairs,
        "candidates": names,
        "configs": configs,
    }
    if dry_run:
        print(json.dumps(plan, ensure_ascii=False, indent=2, sort_keys=True), flush=True)
        return plan

    for name in names:
        config_path = config_dir / f"{name}.json"
        result_path = budget_dir / f"{name}.json"
        store_path = Path(str(result_path) + ".games")
        if config_path.exists():
            if read_json(config_path) != configs[name]:
                raise ValueError(f"frozen arena config differs: {config_path}")
        elif result_path.exists() or store_path.exists():
            raise ValueError(f"arena output exists without frozen config: {result_path}")

    os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "4")
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(ROOT / "runtime/torchinductor_cache"))

    for name in names:
        config_path = config_dir / f"{name}.json"
        if not config_path.exists():
            write_json(config_path, configs[name])

    panel_summaries: dict[str, dict[str, Any]] = {}
    for name in names:
        config_path = config_dir / f"{name}.json"
        result_path = budget_dir / f"{name}.json"
        store_path = Path(str(result_path) + ".games")
        config = FixedEvaluationConfig.from_dict(configs[name])
        summary = read_completed_fixed_summary(config, result_path)
        reused = summary is not None
        resume = False
        if summary is None:
            resume = result_path.exists() or store_path.exists()
            print(f"{name}: starting S{budget // 4}N4 baseline, {budget} simulations per side", flush=True)
            run = run_fixed_evaluation(
                config,
                result_path,
                resume=resume,
                require_scored_pairs=True,
                record_completion=True,
                progress_every=100,
                summary_every=100,
                progress_callback=lambda done, total: print(f"{name}: {done}/{total} pairs", flush=True),
            )
            summary = run.summary
        if not summary.get("passed"):
            raise RuntimeError(f"arena evaluation failed: {result_path}")
        panel_summaries[name] = summary
        status = "reused" if reused else ("resumed" if resume else "completed")
        print(
            f"{name}: {status} {summary.get('completed_pairs')}/{summary.get('total_pairs')} pairs, "
            f"score={summary.get('win_rate_score')}",
            flush=True,
        )

    checkpoint_sha256 = None
    for summary in panel_summaries.values():
        identity = (summary.get("checkpoint_identity") or {}).get("policy_a") or {}
        if identity.get("sha256"):
            checkpoint_sha256 = identity["sha256"]
            break
    summary_doc = {
        "experiment": "r41_p3_arena",
        "budget": budget,
        "pairs": pairs,
        "checkpoint": {"path": str(checkpoint), "sha256": checkpoint_sha256},
        "seeds": dict(SEEDS[budget]),
        "search": {
            "candidate_backend": "native_chance",
            "candidate_determinizations": 1,
            "opponent_backend": "native",
            "opponent_determinizations": 4,
            "simulations": budget,
            "c_puct": 1.0,
            "fpu_reduction": 0.3,
            "root_noise_fraction": 0.0,
            "temperature": 0.0,
        },
        "candidates": names,
        "panels": {
            name: _panel_summary(
                name, config_dir / f"{name}.json", budget_dir / f"{name}.json", panel_summaries[name]
            )
            for name in names
        },
    }
    write_json(budget_dir / "summary.json", summary_doc)
    return summary_doc
