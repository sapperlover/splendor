"""Continuous mixed-budget self-play with a frozen historical policy subset."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import time
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import ctypes
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch

from .alphazero_checkpoint import load_alphazero_checkpoint, publish_final_checkpoint
from .alphazero_loop import LoopSeeds, SelfPlaySection
from .alphazero_recording import read_json, sha256, source_identity, write_json
from .alphazero_replay import PositionPool, ReplayRun, build_replay_index
from .alphazero_train import AlphazeroLearner, DrawnBatch, DualLearnerConfig, LearnerConfig, run_training_round
from .compact_game_cache import CompactGameCache
from .continuation_auxiliary import ContinuationAuxiliaryConfig, continuation_config_identity
from .fixed_holdout import check_disjoint, read_manifest
from .six_round_holdout import HoldoutSchedule, check_settings
from .hybrid_train import HybridReferenceWriter, _release_inference_memory
from .offline_train import _digest, make_index
from .online_lambda import prepare_round_targets
from .pool_iteration import panel_summary
from .rng import DeterministicRng
from .selfplay import derive_seed
from .selfplay_data import VerifiedCollection, archive_stamp
from .selfplay_fast import ExecutionConfig, FastSelfPlayConfig, generate, reuse_committed_collection
from .value_outcome import OutcomeLearner

PROTOCOL = "random-budget-iteration-v1"
COLLECTION_TUNING_FIELDS = ("max_batch_size", "batch_buckets", "pipeline_slots", "search_workers")
ROUND_PLAN_FIELDS = ("updates_per_round", "validation_steps", "search_evaluation",
                     "search_evaluation_every_rounds")
DEFAULT_ROUND_EVALUATION_PAIRS = 2000


@dataclass(frozen=True)
class Config:
    run_id: str
    initial_checkpoint: dict
    history_manifest: dict
    selfplay: SelfPlaySection
    learner: LearnerConfig
    seeds: LoopSeeds
    retention_seed: int
    historical_policy_seed: int
    first_round: int = 24
    last_round: int = 43
    expected_games_per_round: int | dict[str, int] = 1000
    new_games_per_round: int = 4000
    replay_max_games: int = 24000
    updates_per_round: int = 1000
    historical_policy_fraction: float = 0.25
    cache_bytes: int = 8 * 1024**3
    retained_cache_bytes: int = 0
    training_workers: int = 0
    loader_workers: int | None = None
    validation_workers: int = 1
    validation_positions: int = 2048
    validation_seed: int = 36840000
    validation_steps: tuple[int, ...] = (0, 100, 250, 500, 1000)
    greedy_evaluation: dict | None = None
    search_evaluation: dict | None = None
    evaluation_anchor: dict | None = None
    greedy_evaluation_every_rounds: int = 1
    search_evaluation_every_rounds: int = 1
    continuation_state: dict | None = None
    fixed_holdout: dict | None = None
    six_round_holdout: dict | None = None
    initial_history_eviction: bool = False
    initial_history_is_online: bool = False
    initial_collection_run_id: str | None = None
    continuation_auxiliary: dict | None = None
    encoder_grad_norm_every_steps: int = 0
    outcome_lambda: float | None = None

    def __post_init__(self):
        if self.fixed_holdout is not None and self.six_round_holdout is not None:
            raise ValueError("choose fixed_holdout or six_round_holdout")
        if not self.run_id or not 1 <= self.first_round <= self.last_round:
            raise ValueError("invalid run/source rounds")
        from .offline_objectives import expected_round_game_counts
        expected_round_game_counts(self.first_round, self.last_round, self.expected_games_per_round)
        if type(self.initial_history_eviction) is not bool:
            raise ValueError("initial_history_eviction must be boolean")
        if type(self.initial_history_is_online) is not bool:
            raise ValueError("initial_history_is_online must be boolean")
        if self.initial_collection_run_id is not None and (
                not isinstance(self.initial_collection_run_id, str) or not self.initial_collection_run_id):
            raise ValueError("initial_collection_run_id must be a nonempty string")
        if self.continuation_auxiliary is not None:
            ContinuationAuxiliaryConfig(**self.continuation_auxiliary)
        if type(self.encoder_grad_norm_every_steps) is not int or self.encoder_grad_norm_every_steps < 0:
            raise ValueError("encoder_grad_norm_every_steps must be a nonnegative integer")
        if self.encoder_grad_norm_every_steps and self.continuation_auxiliary is None:
            raise ValueError("encoder diagnostics require continuation auxiliary")
        if self.outcome_lambda is not None:
            if type(self.outcome_lambda) not in (int, float) or not 0 <= self.outcome_lambda <= 1:
                raise ValueError("outcome_lambda must be null or in [0,1]")
            if self.continuation_auxiliary is not None:
                raise ValueError("online λ requires scalar value without continuation auxiliary")
        for name in ("new_games_per_round", "replay_max_games",
                     "updates_per_round", "cache_bytes", "validation_positions",
                     "greedy_evaluation_every_rounds", "search_evaluation_every_rounds", "validation_workers"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.retained_cache_bytes) is not int or not 0 <= self.retained_cache_bytes <= self.cache_bytes:
            raise ValueError("retained_cache_bytes must be in [0, cache_bytes]")
        if type(self.training_workers) is not int or self.training_workers < 0:
            raise ValueError("training_workers must be a nonnegative integer")
        if self.loader_workers is not None and (type(self.loader_workers) is not int or self.loader_workers <= 0):
            raise ValueError("loader_workers must be a positive integer")
        if (not 0 < self.historical_policy_fraction <= 1 or self.validation_positions > 4096
                or self.new_games_per_round > self.replay_max_games):
            raise ValueError("invalid historical policy fraction, validation size or replay capacity")
        if self.validation_steps != tuple(sorted(set(self.validation_steps))) or self.validation_steps[0] != 0 or self.validation_steps[-1] != self.updates_per_round:
            raise ValueError("validation steps must include zero/final in increasing order")
        search = self.selfplay.search_config
        if self.outcome_lambda is None and (
                search.get("forced_playouts", 0) != 0 or search.get("policy_target_pruning", False)):
            raise ValueError("forced playouts and pruning require online lambda")
        if self.selfplay.budget_randomization is None:
            raise ValueError("budget randomization is required")

    @classmethod
    def from_dict(cls, raw):
        values = dict(raw)
        if values.pop("protocol", None) != PROTOCOL:
            raise ValueError("random budget iteration protocol mismatch")
        values["selfplay"] = SelfPlaySection(**values["selfplay"])
        values["learner"] = LearnerConfig.from_dict(values["learner"])
        values["seeds"] = LoopSeeds(**values["seeds"])
        values["validation_steps"] = tuple(values.get("validation_steps", (0, 100, 250, 500, 1000)))
        for field in ("greedy_evaluation", "search_evaluation"):
            panel = values.get(field)
            if panel is not None and "game_seeds" not in panel:
                values[field] = {"pairs": DEFAULT_ROUND_EVALUATION_PAIRS, **panel}
        return cls(**values)

    def to_dict(self):
        raw = json.loads(json.dumps({"protocol": PROTOCOL, **asdict(self)}))
        if self.continuation_state is None:
            raw.pop("continuation_state")
        if self.fixed_holdout is None:
            raw.pop("fixed_holdout")
        if self.six_round_holdout is None:
            raw.pop("six_round_holdout")
        if not self.initial_history_eviction:
            raw.pop("initial_history_eviction")
        if not self.initial_history_is_online:
            raw.pop("initial_history_is_online")
        if self.initial_collection_run_id is None:
            raw.pop("initial_collection_run_id")
        if self.continuation_auxiliary is None:
            raw.pop("continuation_auxiliary")
        if not self.encoder_grad_norm_every_steps:
            raw.pop("encoder_grad_norm_every_steps")
        if self.outcome_lambda is None:
            raw.pop("outcome_lambda")
        if not self.retained_cache_bytes:
            raw.pop("retained_cache_bytes")
        if not self.training_workers:
            raw.pop("training_workers")
        if self.loader_workers is None:
            raw.pop("loader_workers")
        if self.validation_workers == 1:
            raw.pop("validation_workers")
        if self.greedy_evaluation_every_rounds == 1:
            raw.pop("greedy_evaluation_every_rounds")
        return raw


def check(config):
    """Read-only preflight; no archive decoding, collection or training."""
    ExecutionConfig(**config.selfplay.execution)
    if config.fixed_holdout is not None:
        read_manifest(config.fixed_holdout)
    if config.six_round_holdout is not None:
        check_settings(config.six_round_holdout)
    for identity in (config.initial_checkpoint, config.history_manifest):
        if sha256(Path(identity["path"])) != identity["sha256"]:
            raise ValueError(f"frozen input changed: {identity['path']}")
    records = [json.loads(line) for line in Path(config.history_manifest["path"]).read_text().splitlines()]
    records = [g for g in records if config.first_round - 1 <= g["round_index"] < config.last_round]
    counts = Counter(g["round_index"] for g in records)
    from .offline_objectives import expected_round_game_counts
    if dict(counts) != expected_round_game_counts(config.first_round, config.last_round, config.expected_games_per_round):
        raise ValueError("historical round/game count mismatch")
    if len({_key(g) for g in records}) != len(records):
        raise ValueError("duplicate historical game key")
    first_pool_games = len(records) + config.new_games_per_round
    first_evicted_history_games = max(0, first_pool_games-config.replay_max_games)
    if first_evicted_history_games and not config.initial_history_eviction:
        raise ValueError("first round exceeds replay capacity and would evict historical games")
    first_pool_games = min(first_pool_games, config.replay_max_games)
    for game in records:
        stat = Path(game["path"]).stat()
        if (stat.st_size, stat.st_mtime_ns) != (game["size"], game["mtime_ns"]):
            raise ValueError(f"historical archive changed: {game['path']}")
    payload = load_alphazero_checkpoint(config.initial_checkpoint["path"])
    if (isinstance(config.learner, DualLearnerConfig)
            and payload.model_config.get("architecture") != "entity_attention_dual_v1"):
        raise ValueError("value_learning_rate requires a dual network")
    if config.continuation_auxiliary is None:
        if payload.model_config.get("architecture") not in (
                "entity_attention_v1", "entity_attention_v2", "entity_attention_dual_v1"):
            raise ValueError("this branch requires the model without auxiliary heads")
    else:
        auxiliary = ContinuationAuxiliaryConfig(**config.continuation_auxiliary)
        if (payload.model_config.get("architecture") != "entity_attention_continuation_v1"
                or payload.model_config.get("predict_opponent_policy", False) != (auxiliary.opponent_policy_weight > 0)
                or payload.model_config.get("predict_shortterm_value", True) != (auxiliary.shortterm_value_weight > 0)
                or payload.model_config.get("predict_score_ownership", False) != (auxiliary.score_ownership_weight > 0)):
            raise ValueError("initial checkpoint heads differ from continuation auxiliary")
    for template in (config.greedy_evaluation, config.search_evaluation):
        if template is not None:
            from .evaluation import FixedEvaluationConfig
            FixedEvaluationConfig.from_dict(template)
            if config.evaluation_anchor is None or Path(template["policy_b"]["checkpoint"]).resolve() != Path(config.evaluation_anchor["path"]).resolve():
                raise ValueError("evaluation opponent differs from the fixed anchor")
    if config.evaluation_anchor is not None and sha256(Path(config.evaluation_anchor["path"])) != config.evaluation_anchor["sha256"]:
        raise ValueError("evaluation anchor changed")
    # Preserve AdamW settings; lr, checkpoint cadence and batch schedule are explicit.
    if payload.learner_config["weight_decay"] != config.learner.weight_decay:
        raise ValueError("weight decay differs from source optimizer")
    inherited_rounds = 0
    first_new_policy_fraction = config.new_games_per_round / first_pool_games
    if config.continuation_state is not None:
        parent = Path(config.continuation_state["path"])
        if sha256(parent) != config.continuation_state["sha256"]:
            raise ValueError("continuation state changed")
        state = read_json(parent)
        completed = state["completed_rounds"]
        inherited_rounds = len(completed)
        if (not completed or state["latest_checkpoint"] != config.initial_checkpoint
                or completed[-1]["checkpoint"] != state["latest_checkpoint"]
                or [row["iteration"] for row in completed] != list(range(1, inherited_rounds+1))
                or payload.round_index != config.last_round + inherited_rounds):
            raise ValueError("continuation checkpoint/round boundary mismatch")
        prior = completed[-1]["snapshot"]
        if sha256(Path(prior["path"])) != prior["sha256"]:
            raise ValueError("continuation replay snapshot changed")
        games = read_json(Path(prior["path"]))["games"]
        if not 0 < len(games) <= config.replay_max_games or len({_key(g) for g in games}) != len(games):
            raise ValueError("continuation replay capacity/keys mismatch")
        for game in games:
            stat = Path(game["path"]).stat()
            if (stat.st_size, stat.st_mtime_ns) != (game["size"], game["mtime_ns"]):
                raise ValueError(f"continuation archive changed: {game['path']}")
        original_keys = {_key(g) for g in records}
        original_count = sum(_key(g) in original_keys for g in games)
        overflow = max(0, len(games) + config.new_games_per_round - config.replay_max_games)
        first_evicted_history_games = min(original_count, overflow)
        first_pool_games = min(config.replay_max_games, len(games) + config.new_games_per_round)
        first_new_policy_fraction = 1 - max(0, original_count-overflow) / first_pool_games
    if config.initial_history_is_online:
        first_new_policy_fraction = 1.0
    return sorted(records, key=_key), {"initial_step": payload.total_train_step,
        "inherited_completed_rounds": inherited_rounds,
        "historical_games": len(records), "historical_train_games": sum(g["split"] == "train" for g in records),
        "source_rounds": [config.first_round, config.last_round], "games_per_iteration": config.new_games_per_round,
        "first_pool_games": first_pool_games,
        "pool_capacity": config.replay_max_games, "policy_batch": config.learner.batch_size,
        "value_batch": config.learner.batch_size, "updates": config.updates_per_round,
        "learning_rate": config.learner.learning_rate,
        "retained_cache_bytes": config.retained_cache_bytes, "validation_workers": config.validation_workers,
        "training_workers": config.training_workers,
        **({"loader_workers": config.loader_workers} if config.loader_workers is not None else {}),
        "historical_policy_fraction": config.historical_policy_fraction,
        "first_new_policy_fraction": first_new_policy_fraction,
        **({"first_evicted_history_games": first_evicted_history_games} if config.initial_history_eviction else {}),
        **({"outcome_lambda": config.outcome_lambda} if config.outcome_lambda is not None else {}),
        **({"continuation_auxiliary": continuation_config_identity(ContinuationAuxiliaryConfig(**config.continuation_auxiliary))}
           if config.continuation_auxiliary is not None else {})}


def _key(game):
    return game["round_index"], game["game_id"]


def retain_games(previous, incoming, original_keys, config, data_round):
    combined = sorted([*previous, *incoming], key=_key)
    if len({_key(g) for g in combined}) != len(combined):
        raise ValueError("replay selection contains duplicate games")
    overflow = max(0, len(combined) - config.replay_max_games)
    historical = [g for g in previous if _key(g) in original_keys]
    historical.sort(key=_key)
    rng = DeterministicRng(derive_seed(config.retention_seed, data_round, 0, "historical_eviction"))
    rng.shuffle(historical)
    removed = historical[:overflow]
    if len(removed) < overflow:
        # Original games leave randomly first; afterwards retire online games FIFO.
        online = sorted((g for g in previous if _key(g) not in original_keys), key=_key)
        removed.extend(online[:overflow-len(removed)])
    removed_keys = {_key(g) for g in removed}
    active = [g for g in combined if _key(g) not in removed_keys]
    if len(active) != min(config.replay_max_games, len(combined)):
        raise ValueError("replay eviction did not reach its target size")
    return active, sorted(removed, key=_key)


def _eligible_policy_indices(game, fraction, seed):
    with np.load(game.path, allow_pickle=False) as archive:
        indices = np.flatnonzero(archive["policy_weight"] > 0).astype(np.int32)
        if "low_budget" in archive.files and np.any(archive["low_budget"][indices]):
            raise ValueError("policy candidates include low-budget steps")
    if len(indices) != game.policy_samples:
        raise ValueError("eligible policy count differs from archive metadata")
    if fraction < 1:
        # Fixed per-game shuffle: no re-draw when games survive into another round.
        chosen = indices.tolist()
        DeterministicRng(derive_seed(seed, game.round_index, game.game_id, "historical_policy_subset")).shuffle(chosen)
        indices = np.asarray(sorted(chosen[:int(len(chosen) * fraction)]), dtype=np.int32)
    return indices


class PolicyPool(PositionPool):
    """Uniform positive-weight decisions, optionally a fixed historical subset."""
    def __init__(self, games, cache, *, fraction=1.0, seed=0, eligibility_cache=None):
        self.label = "eligible-policy"
        self._games, self._cache = tuple(games), cache
        rows: list[np.ndarray | None] = [None] * len(self._games)
        pending = []
        for index, game in enumerate(self._games):
            key = (str(game.path), fraction, seed)
            indices = eligibility_cache.get(key) if eligibility_cache is not None else None
            if indices is None:
                pending.append((index, game))
            else:
                rows[index] = indices
        if pending:
            workers = min(32, len(pending))
            chunk_size = 256
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="policy-eligibility") as pool:
                for start in range(0, len(pending), chunk_size):
                    chunk = pending[start:start + chunk_size]
                    loaded = pool.map(lambda item: _eligible_policy_indices(item[1], fraction, seed), chunk)
                    for (index, game), indices in zip(chunk, loaded):
                        rows[index] = indices
                        if eligibility_cache is not None:
                            eligibility_cache[(str(game.path), fraction, seed)] = indices
        self._ends = np.cumsum([len(row) for row in rows], dtype=np.int64)
        self._indices = np.concatenate(rows) if rows else np.zeros(0, dtype=np.int32)
        self._size = len(self._indices)
        self.subset_digest = _digest([[g.round_index, g.game_id, row.tolist()] for g, row in zip(games, rows)])

    def sample(self, rng):
        if not self._size:
            raise ValueError("eligible policy pool is empty")
        from .alphazero_replay import ReplayReference
        position = rng.randbelow(self._size)
        game = self._games[int(np.searchsorted(self._ends, position, side="right"))]
        decision = int(self._indices[position])
        return self._cache.sample(game, decision), ReplayReference(game.round_index, game.run_id, game.game_id, decision)

    def sample_keys(self, rng, count):
        """Batched-searchsorted keys with the same RNG consumption as sample()."""
        if not self._size:
            raise ValueError("eligible policy pool is empty")
        from .alphazero_replay import ReplayReference
        from .selfplay_data import SampleKey
        positions = np.fromiter((rng.randbelow(self._size) for _ in range(count)),
                                dtype=np.int64, count=count)
        games = np.searchsorted(self._ends, positions, side="right")
        decisions = self._indices[positions]
        result = []
        for game_index, decision in zip(games, decisions):
            game = self._games[int(game_index)]
            decision = int(decision)
            result.append((
                SampleKey(game.round_index, game.game_id, decision),
                ReplayReference(game.round_index, game.run_id, game.game_id, decision),
            ))
        return result


def new_policy_quota(step, batch_size, new_games, total_games):
    return step * batch_size * new_games // total_games - (step-1) * batch_size * new_games // total_games


def draw_batch(old_policy, new_policy, value, rng, batch_size, step, new_games, total_games, original_keys):
    policy_rng = DeterministicRng.restore(rng.snapshot())
    new_count = new_policy_quota(step, batch_size, new_games, total_games)
    samples, refs, values = [], [], []
    for pool, count in ((old_policy, batch_size-new_count), (new_policy, new_count)):
        for _ in range(count):
            sample, ref = pool.sample(policy_rng)
            samples.append(sample); refs.append(ref)
    value_old = 0
    for _ in range(batch_size):
        sample, ref = value.sample(rng)
        values.append(sample); refs.append(ref)
        value_old += (ref.round_index, ref.game_id) in original_keys
    return DrawnBatch(tuple(samples), tuple(refs), batch_size*2, 0,
        {"policy_historical": batch_size-new_count, "policy_new": new_count,
         "value_historical": value_old, "value_new": batch_size-value_old}, tuple(values))


def start_learner(teacher, config, identity, data_round, learner_type):
    payload = load_alphazero_checkpoint(teacher["path"])
    learner = learner_type.resume(teacher["path"], LearnerConfig.from_dict(payload.learner_config),
        replay_identity=payload.replay_identity, round_index=payload.round_index,
        round_steps_target=payload.round_steps_target)
    learner.config = config.learner
    for group in learner.optimizer.param_groups:
        group["lr"] = (getattr(config.learner, "value_learning_rate", config.learner.learning_rate)
                       if group.get("branch") == "value" else config.learner.learning_rate)
    learner.round_index, learner.round_train_step = data_round + 1, 0
    learner.round_steps_target = config.updates_per_round
    learner.replay_identity, learner.parent_checkpoint = identity, teacher
    return learner


def _emit(event, **kwargs):
    print(json.dumps({"event": event, **kwargs}, ensure_ascii=False), flush=True)


def _collection_progress_callback(iteration: int):
    last_done = None
    last_emit_at = 0.0

    def emit(done: int, total: int) -> None:
        nonlocal last_done, last_emit_at
        now = time.monotonic()
        if (last_done is None or done == total or done - last_done >= 100
                or now - last_emit_at >= 2.0):
            _emit("collect_progress", iteration=iteration, completed=done, total=total)
            last_done = done
            last_emit_at = now

    return emit


def _trim_cpu_heap():
    """Return freed NumPy cache pages on this Linux/glibc training entry."""
    trim = ctypes.CDLL(None).malloc_trim
    trim.argtypes, trim.restype = (ctypes.c_size_t,), ctypes.c_int
    return bool(trim(0))


def _fixed_collection_config(raw):
    values = json.loads(json.dumps(raw))
    for name in COLLECTION_TUNING_FIELDS:
        values["execution"].pop(name, None)
    return values


def _algorithm_config(raw):
    values = json.loads(json.dumps(raw))
    # Scheduled diagnostic nodes and validation batching do not change updates.
    values["learner"].pop("checkpoint_every_steps")
    values["learner"].pop("validation_batch_size", None)
    values.pop("encoder_grad_norm_every_steps", None)
    # A fixed diagnostic panel changes neither replay nor learner updates.
    # Its immutable identity is checked separately in FixedHoldout.
    values.pop("fixed_holdout", None)
    values.pop("six_round_holdout", None)
    values.pop("retained_cache_bytes", None)
    values.pop("validation_workers", None)
    values.pop("training_workers", None)
    values.pop("loader_workers", None)
    values["selfplay"] = _fixed_collection_config(raw["selfplay"])
    # Evaluation size and inference execution do not alter the learner/replay.
    # Each prepared panel keeps its own immutable configuration when resumed.
    for section_name in ("greedy_evaluation", "search_evaluation"):
        section = values.get(section_name)
        if section is not None:
            section.pop("pairs", None)
            section.pop("device", None)
            section.pop("workers", None)
            section.pop("execution", None)
            for name in ("policy_a", "policy_b"):
                section[name].pop("inference", None)
    return values


def _collection_config(raw, stage):
    """Freeze execution per round, including rounds started by the old driver."""
    requested = FastSelfPlayConfig.from_dict(raw)
    frozen_path = stage / "collection_config.json"
    manifest_path = stage / "selfplay" / "manifest.json"
    if frozen_path.exists():
        actual = FastSelfPlayConfig.from_dict(read_json(frozen_path)["config"])
    elif manifest_path.exists():
        actual = FastSelfPlayConfig.from_dict(read_json(manifest_path)["config"])
    else:
        actual = requested
    if _fixed_collection_config(actual.to_dict()) != _fixed_collection_config(requested.to_dict()):
        raise ValueError("collection resume requires identical frozen algorithm configuration")
    if not frozen_path.exists():
        write_json(frozen_path, {"config": actual.to_dict(),
            "requested_execution": requested.to_dict()["execution"]})
    return actual


def collection_request(config, teacher, iteration):
    round_index = config.last_round + iteration
    run_id = config.initial_collection_run_id if iteration == 0 else None
    return config.selfplay.to_dict() | {
        "run_id": run_id or f"{config.run_id}-round-{iteration:03d}",
        "round_index": round_index, "checkpoint": teacher["path"], "num_games": config.new_games_per_round,
        "seed": config.seeds.collection_for(round_index), "split_seed": config.seeds.split_for(round_index),
    }


def _round_plan(config, output, state, from_round, *, publish):
    """Allow a declared configuration change at an uncommitted round boundary."""
    frozen = output / "config.json"
    original = read_json(frozen)
    requested = config.to_dict()
    path = output / "round_plan.json"
    if path.exists():
        plan = read_json(path)
        if (plan["initial_config_sha256"] != sha256(frozen)
                or (from_round is not None and plan["from_round"] != from_round)
                or _algorithm_config(plan["config"]) != _algorithm_config(requested)):
            raise ValueError("resume requires identical frozen round plan")
        return plan["from_round"], tuple(original["validation_steps"])
    previous, updated = _algorithm_config(original), _algorithm_config(requested)
    if previous == updated:
        return None
    if from_round is None:
        raise ValueError("resume requires identical frozen algorithm configuration")
    for field in ROUND_PLAN_FIELDS:
        previous.pop(field, None)
        updated.pop(field, None)
    old_worlds = previous["selfplay"]["search_config"].pop("determinizations", None)
    new_worlds = updated["selfplay"]["search_config"].pop("determinizations", None)
    if previous != updated or any(original.get(k) != requested.get(k) for k in ("fixed_holdout", "six_round_holdout")):
        raise ValueError(
            "the round plan may only change self-play determinizations, training steps, validation steps, and search evaluation"
        )
    if len(state["completed_rounds"]) + 1 != from_round:
        raise ValueError("the round plan must start at the next uncommitted round")
    stage = output / "rounds" / f"round-{from_round-1:03d}"
    if old_worlds != new_worlds and any((stage / name).exists() for name in ("collection_config.json", "selfplay")):
        raise ValueError("self-play determinizations cannot change after collection for that round has started")
    if any((stage / name).exists() for name in ("checkpoints", "training_metrics.jsonl", "search.json", "search.json.games")):
        raise ValueError("the round plan cannot change after training for that round has started")
    if publish:
        write_json(path, {"from_round": from_round, "initial_config_sha256": sha256(frozen), "config": requested})
    return from_round, tuple(original["validation_steps"])


def _config_for_collection_search(config, plan):
    search = config.selfplay.search_config | {
        "simulations": plan["simulations"], "determinizations": plan["determinizations"],
    }
    return replace(config, selfplay=replace(config.selfplay, search_config=search))


def _freeze_collection_search_plan(config, output, state, plan, *, publish):
    """Schedule a search budget change without revising any started collection."""
    path = output / "collection_search_plan.json"
    if plan is None:
        if path.exists():
            raise ValueError("resume requires the frozen collection search plan")
        return
    from_round = plan["from_round"]
    if type(from_round) is not int or from_round <= 0:
        raise ValueError("collection search plan requires a positive starting round")
    planned_config = _config_for_collection_search(config, plan)
    FastSelfPlayConfig.from_dict(collection_request(
        planned_config, config.initial_checkpoint, from_round - 1))
    frozen = {
        "from_round": from_round,
        "simulations": plan["simulations"],
        "determinizations": plan["determinizations"],
        "base_algorithm_digest": _digest(_algorithm_config(config.to_dict())),
    }
    if path.exists():
        if read_json(path) != frozen:
            raise ValueError("resume requires the frozen collection search plan")
        return
    stage = output / "rounds" / f"round-{from_round-1:03d}"
    if len(state["completed_rounds"]) >= from_round or stage.exists():
        raise ValueError("collection search plan must be scheduled before that round starts")
    if publish:
        write_json(path, frozen)


def run(config, output, *, rounds=None, max_steps_this_session=None, config_path=None,
        round_plan_from=None, execution_overrides=None, first_collection_source=None,
        collection_search_plan=None):
    original, preflight = check(config)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".iteration.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        first_collection = output / "rounds/round-000/selfplay"
        if first_collection_source is not None and not first_collection.exists():
            requested = FastSelfPlayConfig.from_dict(collection_request(config, config.initial_checkpoint, 0))
            imported = reuse_committed_collection(requested, Path(first_collection_source), first_collection)
            _emit("first_collection_reused", games=imported, source=str(first_collection_source))
        return _run(config, output, original, preflight, rounds, max_steps_this_session, config_path,
                    round_plan_from, execution_overrides or {}, collection_search_plan)


def _run(config, output, original, preflight, rounds, budget, config_path, round_plan_from,
         execution_overrides, collection_search_plan):
    torch.set_num_threads(1)
    frozen, state_path = output / "config.json", output / "state.json"
    if frozen.exists():
        state = read_json(state_path)
    else:
        write_json(frozen, config.to_dict())
        write_json(output / "historical_games.json", {"games": original, "preflight": preflight})
        state = (read_json(Path(config.continuation_state["path"])) if config.continuation_state is not None
                 else {"completed_rounds": [], "latest_checkpoint": config.initial_checkpoint})
        write_json(state_path, state)
    revision = _round_plan(config, output, state, round_plan_from, publish=True)
    _freeze_collection_search_plan(config, output, state, collection_search_plan, publish=True)
    session = uuid.uuid4().hex
    write_json(output / "source" / session / "identity.json",
               source_identity(Path.cwd(), output / "source" / session)
               | {"training_workers": config.training_workers,
                  "torchinductor_compile_threads": os.environ.get("TORCHINDUCTOR_COMPILE_THREADS")})
    # A fork seeded by an active online window inherits FIFO and uniform policy
    # sampling over that window, just as after the parent retired its old seed pool.
    original_keys = set() if config.initial_history_is_online else {_key(g) for g in original}
    eligibility_cache = {}
    auxiliary = (ContinuationAuxiliaryConfig(**config.continuation_auxiliary)
                 if config.continuation_auxiliary is not None else None)
    learner_type = OutcomeLearner if config.outcome_lambda is not None else AlphazeroLearner
    cache = CompactGameCache(config.cache_bytes, continuation_auxiliary=auxiliary)
    retained_arena = [None]
    holdout_settings = config.six_round_holdout if config.six_round_holdout is not None else config.fixed_holdout
    holdout_schedule = (HoldoutSchedule(holdout_settings, output, config.learner.device,
                        six_rounds=config.six_round_holdout is not None) if holdout_settings is not None else None)
    if holdout_schedule is not None:
        holdout_schedule.backfill_completed(state["completed_rounds"], config.validation_steps, revision)
    try:
        return _run_rounds(
            config, output, original, state, state_path, revision, session,
            original_keys, eligibility_cache, auxiliary, learner_type, cache,
            retained_arena, holdout_schedule, rounds, budget, config_path, execution_overrides,
            collection_search_plan,
        )
    finally:
        if retained_arena[0] is not None:
            cache.trim_to(0)
            retained_arena[0].close()
            retained_arena[0] = None


def _freeze_json(path, value, mismatch):
    if path.exists():
        if read_json(path) != value:
            raise ValueError(mismatch)
    else:
        write_json(path, value)


def _collect_round(config, stage, teacher, r, data_round):
    if sha256(Path(teacher["path"])) != teacher["sha256"]:
        raise ValueError("collection teacher changed")
    raw = collection_request(config, teacher, r)
    collection_config = _collection_config(raw, stage)
    root = stage / "selfplay"
    manifest_path = root / "manifest.json"
    index_path = stage / "collection_index.json"
    seal = stage / "collection_complete.json"
    if seal.exists():
        saved = read_json(seal)
        if (saved["manifest_sha256"] != sha256(manifest_path)
                or saved["index_sha256"] != sha256(index_path)):
            raise ValueError(f"completed collection manifest or index changed: {stage}")
        saved_index = read_json(index_path)
        records = saved_index["games"]
        if len(records) != config.new_games_per_round:
            raise ValueError(f"completed collection index has the wrong game count: {stage}")
        try:
            current_stamps = [archive_stamp(Path(game["path"]).stat()) for game in records]
        except FileNotFoundError:
            current_stamps = []
        if saved["archive_stamps_digest"] == _digest(current_stamps):
            _emit("collection_reused", iteration=r+1, games=len(records))
            stamps = {_key(game): {"size": game["size"], "mtime_ns": game["mtime_ns"]} for game in records}
            index = make_index(saved_index, config.cache_bytes)
            return [game.to_dict() | stamps[game.key] for game in index.games]
    _emit("collect_start", iteration=r+1, games=config.new_games_per_round,
          search_simulations=collection_config.search_config.simulations,
          search_determinizations=collection_config.search_config.determinizations,
          execution={name: getattr(collection_config.execution, name) for name in COLLECTION_TUNING_FIELDS})
    devices = list(range(torch.cuda.device_count())) if config.learner.device == "cuda" else []
    verified = VerifiedCollection()
    with torch.random.fork_rng(devices=devices):
        try:
            collection = generate(collection_config, root, resume=manifest_path.exists(),
                validation_workers=config.validation_workers, verified=verified, retry_turn_limits=True,
                progress_callback=_collection_progress_callback(r + 1))
        finally:
            _release_inference_memory()
    if collection["completed_games"] != config.new_games_per_round or collection["missing_games"]:
        raise ValueError("collection is incomplete")
    index_started = time.perf_counter()
    incoming = build_replay_index([ReplayRun(data_round, raw["run_id"], root)],
        max_games=config.new_games_per_round, state_path=index_path,
        validation_workers=config.validation_workers, verified=verified)
    index_seconds = time.perf_counter() - index_started
    if len(incoming.games) != config.new_games_per_round:
        raise ValueError("collection index is incomplete")
    records = []
    stamps = []
    for game in incoming.games:
        stamp = archive_stamp(game.path.stat())
        evidence = verified.archives.get(game.path)
        if evidence is not None and stamp != evidence.stamp:
            raise ValueError(f"collection archive changed after validation: {game.path}")
        stamps.append(stamp)
        records.append(game.to_dict() | {"size": stamp.size, "mtime_ns": stamp.mtime_ns})
    write_json(seal, {
        "manifest_sha256": sha256(manifest_path), "index_sha256": sha256(index_path),
        "archive_stamps_digest": _digest(stamps),
    })
    _emit("collection_validated", iteration=r+1, games=len(incoming.games),
          validation_seconds=collection.get("validation_seconds"),
          validation_workers=config.validation_workers,
          turn_limit_retries=collection.get("turn_limit_retries", 0),
          turn_limit_recovered_games=collection.get("turn_limit_recovered_games", 0),
          index_seconds=index_seconds)
    return records


def _training_replay_identity(snapshot, auxiliary, target_manifest):
    identity = {"protocol": PROTOCOL, "digest": snapshot["digest"]}
    if auxiliary is not None:
        identity.update(continuation_auxiliary=continuation_config_identity(auxiliary),
            digest=_digest({"snapshot": snapshot["digest"], "continuation_auxiliary": continuation_config_identity(auxiliary)}))
    if target_manifest is not None:
        target_digest = _digest(target_manifest)
        identity.update(outcome_targets_digest=target_digest,
            digest=_digest({"snapshot": snapshot["digest"], "outcome_targets": target_digest}))
    return identity


def _training_artifacts(stage, config):
    paths = {"checkpoint": stage / "checkpoints/final.pt", "snapshot": stage / "replay_snapshot.json"}
    if config.outcome_lambda is not None:
        paths["lambda_targets"] = stage / "lambda_targets.json"
    return {name: {"path": str(path), "sha256": sha256(path)} for name, path in paths.items()}


def _seal_training(stage, config, teacher):
    artifacts = _training_artifacts(stage, config)
    write_json(stage / "training_complete.json",
               {"teacher": teacher, "step": config.updates_per_round, "artifacts": artifacts})
    return artifacts


def _resume_completed_training(stage, config, teacher, data_round, auxiliary):
    seal = stage / "training_complete.json"
    if seal.exists():
        saved = read_json(seal)
        if (saved["teacher"] != teacher or saved["step"] != config.updates_per_round
                or saved["artifacts"] != _training_artifacts(stage, config)):
            raise ValueError(f"completed training artifacts changed: {stage}")
        return saved["artifacts"]
    final = stage / "checkpoints/final.pt"
    step_checkpoint = final.with_name(f"step-{config.updates_per_round:09d}.pt")
    training_path = stage / "training.json"
    has_final = final.is_file()
    if not has_final and not (training_path.is_file() and step_checkpoint.is_file()):
        return None
    # Older drivers and a stop during final publication can leave no completion record.
    training = read_json(training_path)
    if not has_final and training["steps_completed"] != config.updates_per_round:
        return None
    snapshot = read_json(stage / "replay_snapshot.json")
    digest = _digest({key: value for key, value in snapshot.items() if key != "digest"})
    target_manifest = (read_json(stage / "lambda_targets.json") if config.outcome_lambda is not None else None)
    payload = load_alphazero_checkpoint(final if has_final else step_checkpoint)
    identity = _training_replay_identity(snapshot, auxiliary, target_manifest)
    if (training["steps_completed"] != config.updates_per_round
            or payload.round_train_step != config.updates_per_round
            or payload.round_steps_target != config.updates_per_round
            or payload.round_index != data_round+1
            or snapshot["digest"] != digest or snapshot["teacher"] != teacher
            or payload.parent_checkpoint != teacher or payload.replay_identity != identity):
        raise ValueError(f"checkpoint does not match the completed training stage: {stage}")
    if not has_final:
        publish_final_checkpoint(step_checkpoint)
    return _seal_training(stage, config, teacher)


def _train_round(config, output, stage, teacher, r, data_round, original, original_keys,
                 eligibility_cache, auxiliary, learner_type, cache, retained_arena,
                 holdout_schedule, fixed_holdout, completed_rounds, budget, session):
    new_records = _collect_round(config, stage, teacher, r, data_round)
    previous = original
    if r:
        prior = completed_rounds[-1]["snapshot"]
        if sha256(Path(prior["path"])) != prior["sha256"]:
            raise ValueError("previous replay snapshot changed")
        previous = read_json(Path(prior["path"]))["games"]
    active, removed = retain_games(previous, new_records, original_keys, config, data_round)
    return _train_active_pool(
        config, output / "lambda_targets", stage, teacher, r, data_round, active, removed,
        original_keys, eligibility_cache, auxiliary, learner_type, cache, retained_arena,
        holdout_schedule, fixed_holdout, completed_rounds, budget, session)


def _train_active_pool(config, lambda_root, stage, teacher, r, data_round, active, removed,
                       original_keys, eligibility_cache, auxiliary, learner_type, cache,
                       retained_arena, holdout_schedule, fixed_holdout, completed_rounds,
                       budget, session, *, collection_teacher=None, policy_overlay=None):
    """Train without collecting. A fork may have a different optimizer parent from the archive teacher."""
    if fixed_holdout is not None:
        check_disjoint(fixed_holdout.manifest, active)
    for game in active:
        stat = Path(game["path"]).stat()
        if (stat.st_size, stat.st_mtime_ns) != (game["size"], game["mtime_ns"]):
            raise ValueError(f"active replay archive changed: {game['path']}")
    index = make_index({"games": active}, config.cache_bytes)
    index.cache = cache
    cache.retain(g.key for g in index.games)
    active_paths = {str(g.path) for g in index.games}
    for key in tuple(eligibility_cache):
        if key[0] not in active_paths:
            del eligibility_cache[key]
    train_games = index.split_games("train")
    old = [g for g in train_games if g.key in original_keys]
    new = [g for g in train_games if g.key not in original_keys]
    old_policy = PolicyPool(old, cache, fraction=config.historical_policy_fraction,
        seed=config.historical_policy_seed, eligibility_cache=eligibility_cache)
    new_policy = PolicyPool(new, cache, eligibility_cache=eligibility_cache)
    value = PositionPool(train_games, cache, "value-all-budgets")
    new_games = sum(_key(g) not in original_keys for g in active)
    snapshot = {"games": active, "evicted_games": removed,
        "teacher": teacher if collection_teacher is None else collection_teacher,
        "historical_games": len(active)-new_games, "new_games": new_games,
        "policy_new_fraction": new_games/len(active),
        "policy_positions": {"historical": len(old_policy), "new": len(new_policy)},
        "policy_subsets": {"historical": old_policy.subset_digest, "new": new_policy.subset_digest},
        "value_positions": len(value)}
    snapshot["digest"] = _digest(snapshot)
    snapshot_path = stage / "replay_snapshot.json"
    _freeze_json(snapshot_path, snapshot, "active pool/subset changed on resume")
    _emit("pool_ready", iteration=r+1, historical_games=snapshot["historical_games"],
          new_games=new_games, policy_new_fraction=snapshot["policy_new_fraction"],
          policy_positions=snapshot["policy_positions"], value_positions=len(value))
    target_manifest = None
    if config.outcome_lambda is not None:
        target_path = stage / "lambda_targets.json"
        previous_sources = {}
        previous_targets = completed_rounds[-1].get("lambda_targets") if r else None
        if previous_targets is not None:
            previous_path = Path(previous_targets["path"])
            if previous_path.parent.parent == stage.parent:
                if sha256(previous_path) != previous_targets["sha256"]:
                    raise ValueError("Previous round λ manifest changed")
                previous_sources = {row["path"]: row["sha256"] for row in read_json(previous_path)["sources"]}
        archive_targets, target_manifest = prepare_round_targets(lambda_root, target_path,
            snapshot, lam=config.outcome_lambda, collection_round=data_round,
            previous_sources=previous_sources, workers=config.validation_workers)
        _emit("lambda_targets_ready", iteration=r+1, positions=target_manifest["positions"],
              eligible_positions=target_manifest["eligible_positions"],
              target_coverage=target_manifest["target_coverage"])
    identity = _training_replay_identity(snapshot, auxiliary, target_manifest)
    if policy_overlay is not None:
        # Keep the archive snapshot and lambda sources intact. Bind the actual
        # policy labels to this learner and its resume/usage records separately.
        overlay_digest, overlay_games = policy_overlay(index)
        identity.update(policy_overlay=overlay_digest,
                        digest=_digest([identity["digest"], overlay_digest]))
    checkpoints = stage / "checkpoints"
    saved = sorted(checkpoints.glob("step-*.pt"))
    if saved or (checkpoints / "initial.pt").exists():
        learner = learner_type.resume(saved[-1] if saved else checkpoints / "initial.pt", config.learner,
            replay_identity=identity, round_index=data_round+1, round_steps_target=config.updates_per_round)
    else:
        learner = start_learner(teacher, config, identity, data_round, learner_type)
        learner.save(checkpoints / "initial.pt")
    if config.outcome_lambda is not None:
        learner.outcome_targets, learner.outcome_offsets, learner.outcome_target_mask = archive_targets
        learner.outcome_target_source = "archive_search"
        del archive_targets
    validation = PositionPool(index.split_games("validation"), cache, "validation")
    validation_rng = DeterministicRng(derive_seed(config.validation_seed, data_round, 0, "validation_subset"))
    validation_draws = [validation.sample(validation_rng) for _ in range(min(config.validation_positions, len(validation)))]
    validation_samples = [sample for sample, _ in validation_draws]
    references = [ref.to_dict() for _, ref in validation_draws]
    _freeze_json(stage / "validation_references.json", {"references": references, "digest": _digest(references)},
                 "validation references changed on resume")
    def observe(current, checkpoint):
        if fixed_holdout is not None:
            fixed_holdout.observe(current.model, checkpoint, r+1, current.round_train_step)
        path = stage / "validation" / f"step-{current.round_train_step:09d}.json"
        if path.exists():
            if read_json(path)["checkpoint_sha256"] != sha256(checkpoint):
                raise ValueError("validation checkpoint changed")
            return
        write_json(path, {"step": current.round_train_step, "checkpoint_sha256": sha256(checkpoint),
            "metrics": current.evaluate_samples(validation_samples), "snapshot_digest": snapshot["digest"],
            "validation_references_digest": _digest(references),
            "scope": "fixed pooled validation positions; policy metrics use positive archive weights, value uses all"})
    if learner.round_train_step == 0:
        observe(learner, checkpoints / "initial.pt")
    elif fixed_holdout is not None:
        # Recover diagnostic nodes saved before a session was interrupted.
        holdout_schedule.backfill([{"iteration": r+1,
            "snapshot": {"path": str(snapshot_path), "sha256": sha256(snapshot_path)}}],
            [s for s in config.validation_steps if s <= learner.round_train_step])
    if learner.round_train_step == config.updates_per_round:
        observe(learner, checkpoints / f"step-{learner.round_train_step:09d}.pt")
    remaining_steps = config.updates_per_round - learner.round_train_step
    if budget is not None:
        remaining_steps = min(remaining_steps, budget)
    prefetch = None
    prefetch_info = None
    writer = None
    before = learner.round_train_step
    prefetch_released_games = prefetch_released_bytes = 0
    training_ok = False
    try:
        if config.training_workers and remaining_steps > 0:
            from .training_prefetch import SharedReadonlyPrefetch
            write_json(stage / "prefetch_progress.json", {
                "status": "warming", "workers": config.training_workers,
                "games": len(train_games)})
            prefetch_step = learner.round_train_step

            def draw_prefetch_batch(rng):
                nonlocal prefetch_step
                prefetch_step += 1
                return draw_batch(
                    old_policy, new_policy, value, rng, config.learner.batch_size,
                    prefetch_step, new_games, len(active), original_keys)

            previous_arena, retained_arena[0] = retained_arena[0], None
            loader_workers = (
                config.loader_workers
                if config.loader_workers is not None
                else (max(config.training_workers, config.validation_workers)
                      if len(train_games) >= 1000 else config.training_workers)
            )
            prefetch = SharedReadonlyPrefetch(
                index,
                draw_prefetch_batch,
                config.training_workers,
                progress=lambda row: _emit("prefetch_load", iteration=r+1, **row),
                reuse_cached=True,
                retained_arena=previous_arena,
                loader_workers=loader_workers)
            if policy_overlay is not None and prefetch.reused_games != overlay_games:
                raise ValueError("shared prefetch did not retain the exact policy overlay")
            prefetch_info = {
                "workers": config.training_workers,
                "loader_worker_pids": list(prefetch.loader_worker_pids),
                "train_worker_pids": list(prefetch.train_worker_pids),
                "loaded_games": len(prefetch.specifications),
                "reused_games": prefetch.reused_games,
                "decoded_games": prefetch.decoded_games,
                "payload_bytes": cache.bytes,
                "arena_bytes": prefetch.used_bytes,
                "warmup_seconds": prefetch.warmup_seconds,
            }
            write_json(stage / "prefetch_progress.json", {"status": "ready", **prefetch_info})
        writer = HybridReferenceWriter(
            stage / "usage", session, {"policy": identity, "value": identity},
            (config.learner.batch_size, config.learner.batch_size), ("policy", "value"))
        training = run_training_round(learner, steps_target=config.updates_per_round, current_pool=value,
            history_pool=None, validation_samples=validation_samples, validation_games=len(validation.games),
            checkpoint_dir=checkpoints, metrics_path=stage / "training_metrics.jsonl", reference_writer=writer,
            batch_drawer=lambda rng: draw_batch(old_policy, new_policy, value, rng, config.learner.batch_size,
                learner.round_train_step+1, new_games, len(active), original_keys),
            joint_separate_batches=True, checkpoint_steps=config.validation_steps,
            continuation_auxiliary=auxiliary,
            encoder_grad_norm_every_steps=config.encoder_grad_norm_every_steps,
            checkpoint_callback=lambda current, path: observe(current, path) if current.round_train_step in config.validation_steps else None,
            max_steps_this_session=budget,
            batch_prefetch=prefetch,
            progress_callback=lambda row: _emit("train_progress", iteration=r+1, step=row["round_train_step"],
                policy_loss=row["policy_loss"], value_loss=row["value_loss"]) if row["round_train_step"] % 50 == 0 else None)
        training_ok = True
    finally:
        try:
            if prefetch is not None:
                before_games, before_bytes = cache.entries, cache.bytes
                retain_bytes = (
                    config.retained_cache_bytes
                    if training_ok and learner.round_train_step >= config.updates_per_round
                    else 0
                )
                retained_arena[0] = prefetch.close(retain_bytes=retain_bytes)
                prefetch_released_games = before_games - cache.entries
                prefetch_released_bytes = before_bytes - cache.bytes
        finally:
            if writer is not None:
                writer.close()
    training["training_workers"] = config.training_workers
    if prefetch_info is not None:
        training["prefetch"] = prefetch_info
    write_json(stage / "training.json", training)
    steps = learner.round_train_step - before
    if learner.round_train_step < config.updates_per_round:
        return None, steps
    publish_final_checkpoint(checkpoints / f"step-{config.updates_per_round:09d}.pt")
    artifacts = _seal_training(stage, config, teacher)
    # Release sample views and bound the resident cache during evaluation and
    # collection. The next replay snapshot prunes keys that leave the pool.
    prior_cache_bytes = cache.bytes
    retained_cache_bytes = config.retained_cache_bytes
    released_games = cache.trim_to(retained_cache_bytes)
    released_bytes = prior_cache_bytes - cache.bytes
    if retained_arena[0] is not None and cache.entries == 0:
        retained_arena[0].close()
        retained_arena[0] = None
    released_games += prefetch_released_games
    released_bytes += prefetch_released_bytes
    del learner, index, old_policy, new_policy, value, validation
    del validation_draws, validation_samples, observe
    _release_inference_memory()
    heap_trimmed = _trim_cpu_heap()
    _emit("training_cache_released", iteration=r+1, released_games=released_games,
          released_bytes=released_bytes, cache_bytes=cache.bytes,
          retained_arena_bytes=0 if retained_arena[0] is None else retained_arena[0].used_bytes,
          retained_cache_limit_bytes=retained_cache_bytes,
          configured_retained_cache_limit_bytes=config.retained_cache_bytes,
          training_workers=config.training_workers, heap_trimmed=heap_trimmed)
    return artifacts, steps


def _run_rounds(
    config, output, original, state, state_path, revision, session,
    original_keys, eligibility_cache, auxiliary, learner_type, cache,
    retained_arena, holdout_schedule, rounds, budget, config_path, execution_overrides,
    collection_search_plan=None,
):
    while rounds is None or len(state["completed_rounds"]) < rounds:
        if budget is not None and budget <= 0:
            break
        r = len(state["completed_rounds"])
        if config_path is not None:
            updated = Config.from_dict(read_json(Path(config_path)) | execution_overrides)
            if _algorithm_config(updated.to_dict()) != _algorithm_config(config.to_dict()):
                raise ValueError("runtime update requires identical frozen algorithm configuration")
            if (updated.fixed_holdout, updated.six_round_holdout) != (config.fixed_holdout, config.six_round_holdout):
                raise ValueError("changing fixed holdout requires restarting at a checkpoint boundary")
            ExecutionConfig(**updated.selfplay.execution)
            config = updated
        if retained_arena[0] is not None and (not config.training_workers or not config.retained_cache_bytes):
            cache.trim_to(0)
            retained_arena[0].close()
            retained_arena[0] = None
        fixed_holdout = holdout_schedule.for_iteration(r+1) if holdout_schedule is not None else None
        round_config = config
        if collection_search_plan is not None and r+1 >= collection_search_plan["from_round"]:
            round_config = _config_for_collection_search(config, collection_search_plan)
        write_json(output / "source" / session / f"config-iteration-{r+1:03d}.json", round_config.to_dict())
        data_round = config.last_round + r
        stage = output / "rounds" / f"round-{r:03d}"
        teacher = state["latest_checkpoint"]
        artifacts = _resume_completed_training(stage, round_config, teacher, data_round, auxiliary)
        if artifacts is None:
            artifacts, steps = _train_round(
                round_config, output, stage, teacher, r, data_round, original, original_keys,
                eligibility_cache, auxiliary, learner_type, cache, retained_arena,
                holdout_schedule, fixed_holdout, state["completed_rounds"], budget, session,
            )
            if budget is not None:
                budget -= steps
            if artifacts is None:
                return state
        else:
            _emit("training_reused", iteration=r+1, steps=config.updates_per_round)
            if fixed_holdout is not None:
                holdout_schedule.backfill([{"iteration": r+1, "snapshot": artifacts["snapshot"]}],
                                          config.validation_steps)
        final = Path(artifacts["checkpoint"]["path"])
        evaluations = {}
        if fixed_holdout is not None:
            result_path = fixed_holdout.output / "rounds" / f"round-{r:03d}" / "fixed_holdout" / f"step-{config.updates_per_round:09d}.json"
            evaluations["fixed_holdout"] = {"path": str(result_path), "sha256": sha256(result_path),
                "panel_digest": fixed_holdout.manifest["digest"], "metrics": read_json(result_path)["metrics"]}
        for name, template, every in (("greedy", config.greedy_evaluation, config.greedy_evaluation_every_rounds),
                ("search", config.search_evaluation, config.search_evaluation_every_rounds)):
            if template is not None and (r+1) % every == 0:
                evaluations[name] = panel_summary(template, final, template["policy_b"]["checkpoint"], stage / f"{name}.json",
                    opponent_name=template["policy_b"]["name"])
        completed = {"iteration": r+1, **artifacts, "evaluations": evaluations}
        state["completed_rounds"].append(completed)
        state["latest_checkpoint"] = completed["checkpoint"]
        write_json(state_path, state)
        _emit("round_complete", iteration=r+1, checkpoint=str(final))
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--rounds", type=int, help="absolute completed-round target; omitted means continuous")
    parser.add_argument("--max-steps-this-session", type=int)
    parser.add_argument("--round-plan-from", type=int, help="first round for an explicit training/search schedule change")
    parser.add_argument("--retained-cache-mib", type=int, help="cap for the warm replay cache between rounds")
    parser.add_argument("--training-workers", type=int, help="shared readonly prefetch workers for training (0 = serial)")
    parser.add_argument("--loader-workers", type=int, help="parallel replay decode workers during prefetch warmup")
    parser.add_argument("--validation-workers", type=int, help="parallel archive validation workers")
    args = parser.parse_args()
    if args.round_plan_from is not None and args.round_plan_from <= 0:
        parser.error("--round-plan-from must be positive")
    execution_overrides = {}
    if args.retained_cache_mib is not None:
        execution_overrides["retained_cache_bytes"] = args.retained_cache_mib * 1024**2
    if args.training_workers is not None:
        execution_overrides["training_workers"] = args.training_workers
    if args.loader_workers is not None:
        execution_overrides["loader_workers"] = args.loader_workers
    if args.validation_workers is not None:
        execution_overrides["validation_workers"] = args.validation_workers
    config = Config.from_dict(read_json(args.config) | execution_overrides)
    if args.check:
        info = check(config)[1]
        if args.round_plan_from is not None and args.output is not None and (args.output / "config.json").is_file():
            revision = _round_plan(config, args.output, read_json(args.output / "state.json"), args.round_plan_from, publish=False)
            if revision is not None:
                info["round_plan_from"] = revision[0]
        print(json.dumps(info, ensure_ascii=False, indent=2))
        return
    if args.output is None or (args.rounds is not None and args.rounds <= 0) or (args.max_steps_this_session is not None and args.max_steps_this_session <= 0):
        parser.error("provide --output and positive optional round/step limits")
    run(config, args.output, rounds=args.rounds, max_steps_this_session=args.max_steps_this_session,
        config_path=args.config.resolve(), round_plan_from=args.round_plan_from,
        execution_overrides=execution_overrides)


if __name__ == "__main__":
    main()
