"""One fixed-trajectory R42 policy-label ablation. A is the published P0-B R42."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import uuid

import numpy as np

from run_r41_p3 import ROOT, SOURCE, CHECKPOINT, SHA
from splendor import random_budget_iteration as iteration
from splendor.alphazero_checkpoint import load_alphazero_checkpoint
from splendor.compact_game_cache import CompactGameCache
from splendor.decision_probe import code_identity, digest, locked, read, write
from splendor.offline_train import _digest
from splendor.pool_iteration import panel_summary
from splendor.value_outcome import OutcomeLearner

OUTPUT = ROOT / "runs/r41_p33_20261217"
SEARCH = ROOT / "scripts/r41_p33_search.py"
PANELS = ("greedy", "search")


def overlay(index, labels, games, stage):
    """Populate only R42 cache entries before they move into shared read-only storage."""
    by_path = {Path(g["path"]): g for g in games}
    fingerprint = hashlib.sha256()
    counts = dict(train=0, validation=0)
    changed = positions = 0
    for game in index.games:
        if game.path not in by_path:
            continue
        row = by_path.pop(game.path)
        if game.to_dict() != {k: row[k] for k in game.to_dict()}:
            raise ValueError(f"replay identity mismatch: {game.path}")
        sample = index.cache.sample(game, 0)
        arrays = sample.arrays
        target = arrays["policy_target"]
        replacement = np.load(labels / f"game-{game.game_id:06d}.npy", allow_pickle=False)
        offsets = arrays["candidate_offsets"]
        high = arrays["policy_weight"] > 0
        if (replacement.shape != target.shape or replacement.dtype != target.dtype
                or not np.isfinite(replacement).all() or np.any(replacement < 0)
                or high.sum() != game.policy_samples):
            raise ValueError(f"invalid policy overlay: {game.path}")
        if np.any(np.diff(offsets)[high] < 2):
            raise ValueError(f"unexpected forced policy sample: {game.path}")
        mask = np.repeat(high, np.diff(offsets))
        if (not np.array_equal(replacement[~mask], target[~mask])
                or not np.allclose(np.add.reduceat(replacement, offsets[:-1])[high], 1, atol=1e-6)):
            raise ValueError(f"misaligned policy overlay: {game.path}")
        changed += int(np.logical_or.reduceat(replacement != target, offsets[:-1]).sum())
        positions += game.policy_samples
        fingerprint.update(f"{game.key}:{target.size}:".encode())
        fingerprint.update(replacement.tobytes())
        target[:] = replacement
        counts[game.split] += 1
        if sum(counts.values()) % 1000 == 0:
            print("Overlay loaded", counts, flush=True)
    if by_path or index.cache.entries != len(games) or not changed:
        raise ValueError("incomplete or unchanged policy overlay")
    info = dict(games=counts, positions=positions, changed=changed, sha256=fingerprint.hexdigest())
    iteration._freeze_json(stage / "overlay.json", info, "policy labels changed")
    return info["sha256"], counts["train"]


def inputs():
    base = SOURCE.parent.parent
    config = iteration.Config.from_dict(read(base / "config.json"))
    snapshot = read(SOURCE / "replay_snapshot.json")
    labels = read(SOURCE / "lambda_targets.json")
    games = read(SOURCE / "collection_index.json")["games"]
    teacher = snapshot["teacher"]
    control = load_alphazero_checkpoint(SOURCE / "checkpoints/final.pt")
    if (teacher != dict(path=str(CHECKPOINT), sha256=SHA) or digest(CHECKPOINT) != SHA
            or snapshot["digest"] != _digest({k: v for k, v in snapshot.items() if k != "digest"})
            or snapshot["historical_games"] or len(snapshot["games"]) != 60000
            or len(games) != 10000 or len({g["game_id"] for g in games}) != len(games)
            or sum(g["policy_samples"] for g in games) != 174588
            or labels["snapshot_digest"] != snapshot["digest"] or labels["outcome_lambda"] != .8
            or config.outcome_lambda != .8 or config.training_workers != 4
            or control.replay_identity != iteration._training_replay_identity(snapshot, None, labels)
            or control.parent_checkpoint != teacher or control.learner_config != asdict(config.learner)
            or control.round_train_step != 3000 or config.updates_per_round != 3000):
        raise ValueError("P0-B R42 frozen training inputs changed")
    config = replace(config, retained_cache_bytes=0, fixed_holdout=None, six_round_holdout=None,
                     greedy_evaluation=read(SOURCE / "greedy_config.json"),
                     search_evaluation=read(SOURCE / "search_config.json"))
    return config, snapshot, labels, games, control.round_index - 1


def scores(path, checkpoint):
    result = read(path)
    if (not result["passed"] or result["completed_pairs"] != 2000 or result["valid_games"] != 4000
            or result["checkpoint_identity"]["policy_a"]["sha256"] != digest(checkpoint)
            or result["checkpoint_identity"]["policy_b"]["sha256"] != digest(
                Path(result["checkpoint_identity"]["policy_b"]["path"]))):
        raise ValueError(f"incomplete or mismatched evaluation: {path}")
    values = {"a_win": 1., "draw": .5, "a_loss": 0.}
    pairs = {p["game_seed"]: sum(values[g["outcome_for_a"]] for g in p["games"]) / 2
             for p in result["pairs"]}
    if len(pairs) != 2000 or not np.isclose(np.mean(list(pairs.values())), result["win_rate_score"]):
        raise ValueError(f"invalid paired scores: {path}")
    return pairs


def compare(a, b):
    if a.keys() != b.keys():
        raise ValueError("opening seeds changed")
    delta = np.array([b[k] - a[k] for k in a])
    rng = np.random.default_rng(64140000)
    samples = np.concatenate([rng.choice(delta, (100, len(delta))).mean(1) for _ in range(100)])
    return dict(control=np.mean(list(a.values())), score=np.mean(list(b.values())),
                delta_pp=100 * delta.mean(), ci95_pp=(100 * np.quantile(samples, [.025, .975])).tolist())


def run(arm, check):
    config, snapshot, labels, games, data_round = inputs()
    control = SOURCE / "checkpoints/final.pt"
    baseline = {name: scores(SOURCE / f"{name}.json", control) for name in PANELS}
    plan = dict(source=str(SOURCE), control=digest(control), config=config.to_dict(),
                snapshot=snapshot["digest"], labels=_digest(labels), games=_digest(games),
                collection=read(SOURCE / "collection_config.json"), code=code_identity(),
                scripts={p.name: digest(p) for p in (SEARCH, Path(__file__), ROOT / "scripts/run_r41_p3.py",
                         ROOT / "src/splendor/random_budget_iteration.py", ROOT / "src/splendor/value_outcome.py",
                         ROOT / "src/splendor/training_prefetch.py", ROOT / "src/splendor/alphazero_train.py")})
    print("P0-B R42 control", {n: np.mean(list(v.values())) for n, v in baseline.items()}, flush=True)
    if check:
        return
    stage = OUTPUT / arm
    teacher = snapshot["teacher"]
    targets = stage / "targets"
    cmd = [sys.executable, "-u", str(SEARCH), "--arm", arm, "--output", str(targets)]
    with locked(OUTPUT):
        iteration._freeze_json(OUTPUT / "plan.json", plan, "P3.3 inputs or implementation changed")
        iteration._freeze_json(stage / "command.json", cmd, "arm changed")
        with (OUTPUT / "commands.jsonl").open("a") as f:
            print(json.dumps(dict(time=time.time(), argv=sys.argv, search=cmd)), file=f)
        iteration._freeze_json(stage / "lambda_targets.json", labels, "lambda targets changed")
        iteration._freeze_json(stage / "replay_snapshot.json", snapshot, "replay changed")
        if not (stage / "training_complete.json").exists():
            subprocess.run(cmd, check=True, cwd=ROOT)
            iteration._train_active_pool(
                config, SOURCE.parent.parent / "lambda_targets", stage, teacher,
                r=0, data_round=data_round, active=snapshot["games"], removed=snapshot["evicted_games"],
                original_keys=set(), eligibility_cache={}, auxiliary=None, learner_type=OutcomeLearner,
                cache=CompactGameCache(config.cache_bytes), retained_arena=[None], holdout_schedule=None,
                fixed_holdout=None, completed_rounds=[], budget=None, session=uuid.uuid4().hex,
                policy_overlay=lambda index: overlay(index, targets, games, stage))
        iteration._resume_completed_training(stage, config, teacher, data_round, None)
        final = stage / "checkpoints/final.pt"
        if load_alphazero_checkpoint(final).replay_identity["policy_overlay"] != read(stage / "overlay.json")["sha256"]:
            raise ValueError("checkpoint does not match overlay")
        summary = {}
        for name in PANELS:
            template = getattr(config, f"{name}_evaluation")
            opponent = template["policy_b"]
            path = stage / f"{name}.json"
            print(arm, "evaluating", name, flush=True)
            panel_summary(template, final, opponent["checkpoint"], path, opponent_name=opponent["name"])
            summary[name] = compare(baseline[name], scores(path, final))
            print(arm, name, summary[name], flush=True)
        write(stage / "summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=list("BCD"), required=True)
    parser.add_argument("--check", action="store_true", help="verify frozen baseline only")
    args = parser.parse_args()
    run(args.arm, args.check)
