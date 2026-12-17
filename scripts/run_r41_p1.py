"""One fixed-pool dual trajectory, explicit P/V screens and held-out confirmation."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import fcntl
import json
import os
from pathlib import Path
import sys
import uuid

import torch

from splendor import random_budget_iteration as iteration
from splendor.alphazero_checkpoint import load_alphazero_checkpoint
from splendor.alphazero_recording import read_json, sha256, source_identity, write_json
from splendor.attention_variants import export_dual_weights, fork_checkpoint
from splendor.compact_game_cache import CompactGameCache
from splendor.evaluation import FixedEvaluationConfig
from splendor.offline_train import _digest
from splendor.pool_iteration import panel_summary
from splendor.value_outcome import OutcomeLearner


ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT / "runs/entity_attention_256x4_online_p60k_forever_20261203"
STEPS = (0, 1000, 3000, 6000, 12000)
BASE = (3000, 3000)
PRIORITY = ((1000, 3000), (3000, 6000), (3000, 12000))
SCREEN = PRIORITY + ((0, 3000), (6000, 3000), (3000, 0), (3000, 1000))


def name(pair):
    return "shared3000" if pair is None else f"p{pair[0]}_v{pair[1]}"


def prepare(source, output):
    """Reuse the actual collection teacher, data split, labels and shared control."""
    config = iteration.Config.from_dict(read_json(source.parent.parent / "config.json"))
    snapshot = read_json(source / "replay_snapshot.json")
    labels = read_json(source / "lambda_targets.json")
    teacher = snapshot["teacher"]
    shared = source / "checkpoints/final.pt"
    control = load_alphazero_checkpoint(shared)
    identity = iteration._training_replay_identity(snapshot, None, labels)
    if (snapshot["digest"] != _digest({k: v for k, v in snapshot.items() if k != "digest"})
            or snapshot["historical_games"] or labels["snapshot_digest"] != snapshot["digest"]
            or labels["outcome_lambda"] != 0.8 or config.outcome_lambda != 0.8
            or control.replay_identity != identity or control.parent_checkpoint != teacher
            or control.round_train_step != BASE[0] or control.learner_config != asdict(config.learner)
            or control.model_config["architecture"] != "entity_attention_v1"
            or sha256(Path(teacher["path"])) != teacher["sha256"]):
        raise ValueError("expected a matching completed shared round with online-only replay and lambda=0.8")
    config = replace(config, updates_per_round=STEPS[-1], validation_steps=STEPS,
                     retained_cache_bytes=0, fixed_holdout=None, six_round_holdout=None,
                     greedy_evaluation=None, search_evaluation=None)
    plan = dict(source=str(source), config=config.to_dict(), data_round=control.round_index - 1,
                teacher=teacher, replay_identity=identity, shared=dict(path=str(shared), sha256=sha256(shared)),
                collection=read_json(source / "collection_config.json")["config"]["search_config"])
    iteration._freeze_json(output / "plan.json", plan, "P1 inputs changed, use a fresh output directory")
    for filename, value in (("replay_snapshot.json", snapshot), ("lambda_targets.json", labels)):
        iteration._freeze_json(output / "dual" / filename, value, "frozen replay or labels changed")
    fork = output / "fork.json"
    if not fork.exists():
        write_json(fork, fork_checkpoint(Path(teacher["path"]), output / "fork.pt", dual=True))
    parent = read_json(fork)
    if (sha256(Path(parent["path"])) != parent["sha256"]
            or load_alphazero_checkpoint(parent["path"]).parent_checkpoint != teacher):
        raise ValueError("dual warm start changed")
    return plan, parent


def train(output, plan, parent, until, session):
    stage = output / "dual"
    config = iteration.Config.from_dict(plan["config"])
    snapshot = read_json(stage / "replay_snapshot.json")
    saved = sorted((stage / "checkpoints").glob("step-*.pt"))
    step = 0
    if saved:
        latest = load_alphazero_checkpoint(saved[-1])
        if latest.parent_checkpoint != parent or latest.replay_identity != plan["replay_identity"]:
            raise ValueError("wrong dual trajectory")
        step = latest.round_train_step
    if step < until:
        # The local committed lambda manifest prevents generating or writing any
        # labels in the original run. The online driver verifies every source.
        iteration._train_active_pool(
            config, Path(plan["source"]).parent.parent / "lambda_targets", stage, parent,
            r=0, data_round=plan["data_round"], active=snapshot["games"],
            removed=snapshot["evicted_games"], original_keys=set(), eligibility_cache={},
            auxiliary=None, learner_type=OutcomeLearner, cache=CompactGameCache(config.cache_bytes),
            retained_arena=[None], holdout_schedule=None, fixed_holdout=None, completed_rounds=[],
            budget=until-step, session=session, collection_teacher=plan["teacher"])
    if until >= BASE[0]:
        check_control(output, plan)
    print(f"Dual trajectory ready through step {until}")


def check_control(output, plan):
    stage = output / "dual"
    dual = load_alphazero_checkpoint(stage / f"checkpoints/step-{BASE[0]:09d}.pt")
    shared = load_alphazero_checkpoint(plan["shared"]["path"])
    if dual.sampling_rng_state != shared.sampling_rng_state or dual.total_train_step != shared.total_train_step:
        raise ValueError("dual and shared control sampling or step counts differ")


def candidate(output, plan, parent, pair):
    if pair is None:
        return Path(plan["shared"]["path"])
    folder = output / "models"
    folder.mkdir(exist_ok=True)
    path = folder / f"{name(pair)}.pt"
    report = path.with_suffix(".json")
    checkpoints = output / "dual/checkpoints"
    selected = {}
    for branch, step in zip(("policy", "value"), pair):
        source = checkpoints / ("initial.pt" if step == 0 else f"step-{step:09d}.pt")
        payload = load_alphazero_checkpoint(source)
        if (payload.round_train_step != step or payload.parent_checkpoint != parent
                or payload.replay_identity != plan["replay_identity"]):
            raise ValueError(f"unmatched checkpoint {source}")
        selected[branch] = dict(step=step, checkpoint_sha256=sha256(source))
    if report.exists():
        frozen = read_json(report)
        if frozen["branches"] != selected or frozen["checkpoint_sha256"] != sha256(path):
            raise ValueError(f"frozen model changed: {path}")
    else:
        write_json(report, export_dual_weights(checkpoints, selected, path))
    return path


def panel_config(left, right, mode, confirm):
    seed = 65500000 if confirm else 65400000
    template = ("evaluation_greedy_cloud_eager_r43.json" if mode == "greedy"
                else "evaluation_online_search_a_fpu_r37.json")
    raw = read_json(ROOT / "configs/entity_attention_v1" / template)
    raw.update(pairs=2000, seed_start=seed, policy_seed_base=seed+20000, bootstrap_seed=seed+40000)
    raw["execution"].update(total_active_games=4000, precision="float32")
    for key, pair in (("policy_a", left), ("policy_b", right)):
        raw[key]["name"] = name(pair)
        if mode == "search":
            raw[key]["search_config"].update(simulations=128, determinizations=1, c_puct=1.0,
                                               fpu_reduction=0.3, root_noise_fraction=0.0, seed=seed+50000)
    FixedEvaluationConfig.from_dict(raw)
    return raw


def matchups(args):
    if args.stage == "confirm":
        chosen = (args.policy, args.value)
        return [(chosen, BASE), (chosen, None), (BASE, None)]
    if args.panel == "priority":
        pairs = PRIORITY
    elif args.panel == "all":
        pairs = SCREEN
    else:
        pairs = [p for p in SCREEN if name(p) == args.panel]
    return [(pair, BASE) for pair in pairs if args.mode == "search" or pair[0] != BASE[0]]


def evaluate(output, plan, parent, args):
    folder = output / args.stage / args.mode
    folder.mkdir(parents=True, exist_ok=True)
    panels = matchups(args)
    check_control(output, plan)
    paths = {pair: candidate(output, plan, parent, pair) for pair in dict.fromkeys(
        pair for panel in panels for pair in panel)}
    if args.stage == "confirm":
        iteration._freeze_json(output / "confirm/choice.json", {"choice": name(panels[0][0])},
                               "confirmation choice already frozen")
    for left, right in panels:
        stem = f"{name(left)}_vs_{name(right)}"
        raw = panel_config(left, right, args.mode, args.stage == "confirm")
        result = panel_summary(raw, paths[left], paths[right], folder / f"{stem}.json",
                               opponent_name=name(right))
        print(stem, result["completed_pairs"], result["paired_bootstrap"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=["prepare", "train", "screen", "confirm"])
    parser.add_argument("--source-round", type=Path, default=MAIN / "rounds/round-041")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/r41_p1_20261215")
    parser.add_argument("--until", type=int, choices=STEPS[1:], default=STEPS[-1])
    parser.add_argument("--mode", choices=["greedy", "search"], default="search")
    parser.add_argument("--panel", choices=["priority", "all", *map(name, SCREEN)], default="priority")
    parser.add_argument("--policy", type=int, choices=STEPS[:-1])
    parser.add_argument("--value", type=int, choices=STEPS)
    parser.add_argument("--dry-run", action="store_true", help="show work without reading archives or writing files")
    args = parser.parse_args()
    if args.stage == "confirm" and (args.mode != "search" or None in (args.policy, args.value)
                                    or (args.policy, args.value) == BASE):
        parser.error("confirm requires --policy and --value for a non-baseline search combination")
    if args.stage == "screen" and not matchups(args):
        parser.error("greedy cannot test value changes")
    if args.stage != "confirm" and (args.policy is not None or args.value is not None):
        parser.error("--policy and --value are only for confirm")
    output = args.output.resolve()
    panels = matchups(args) if args.stage in ("screen", "confirm") else []
    print(json.dumps(dict(stage=args.stage, source=str(args.source_round.resolve()), output=str(output),
                          until=args.until if args.stage == "train" else None, mode=args.mode,
                          panels=[[name(a), name(b)] for a, b in panels])), flush=True)
    if args.dry_run:
        return
    if output.is_relative_to(args.source_round.resolve().parent.parent):
        parser.error("keep P1 outputs outside the source run")
    torch.set_num_threads(1)
    os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "4")
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(ROOT / "runtime/torchinductor_cache"))
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".p1.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        session = uuid.uuid4().hex
        history = output / "source" / session
        write_json(history / "identity.json", dict(source_identity(ROOT, history), command=sys.argv))
        plan, parent = prepare(args.source_round.resolve(), output)
        if args.stage == "train":
            train(output, plan, parent, args.until, session)
        elif panels:
            evaluate(output, plan, parent, args)


if __name__ == "__main__":
    main()
