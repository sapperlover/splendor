"""Advance independent website games together, preserving the fixed-pair store."""
from __future__ import annotations

import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .catalog import load_default_catalog
from .contracts import DecisionRequest
from .evaluation import (
    ParallelPairResult, _ParallelPairTask, _append_game_log, _game_log_record, _sum_numeric_stats,
)
from .kirameki_engine import KiramekiEngineBridge, _game_steps, engine_identity
from .kirameki_local_batch import LocalBatch
from .model import DecisionPhase
from .runner import RunStatus


@dataclass
class _Game:
    slot: int
    task: _ParallelPairTask
    seat: int
    local: Any
    steps: Any = None
    event: DecisionRequest | int | None = None
    moves: list = field(default_factory=list)
    counts: dict = field(default_factory=dict)

    @property
    def seeds(self):
        base = self.task.policy_seed_base + 2 * self.task.pair_id
        return base, base + 1

    def phase(self):
        # Resolve all local conditional choices before asking for the next
        # wave of AI searches. Align both starting seats at local main roots.
        if self.steps is None:
            return "start"
        if isinstance(self.event, DecisionRequest):
            return "main" if self.event.observation.phase is DecisionPhase.MAIN_ACTION else "aux"
        return "ai" if self.event is None else "human"

    def command(self):
        if self.steps is None:
            return dict(slot=self.slot, seed=self.task.game_seed, seat=self.seat)
        if self.event is None:
            return dict(slot=self.slot)
        return dict(slot=self.slot, index=self.event)


def evaluate_batches(config, settings, tasks, on_pair):
    catalog = load_default_catalog()
    capacity = min(settings.active_games, 2 * len(tasks))
    local = LocalBatch(config.policy_a, config.device, capacity)
    identity = engine_identity(settings)
    pending = deque((task, seat) for task in tasks for seat in (0, 1))
    slots = list(range(capacity))
    active = {}
    pairs = defaultdict(dict)
    stats = dict(backend=f"kirameki_batch_{settings.backend}", mode=settings.mode,
                 local_device=config.device, active_games=capacity, pairs=len(tasks),
                 local_batches=0, local_requests=0, local_max_rows=0,
                 local_seconds=0., site_seconds=0.)
    bridge = KiramekiEngineBridge(settings)

    def finish(game, match, meta):
        own = local.stats(game.local)
        other = game.counts
        if match.status == RunStatus.NATURAL_TERMINAL:
            if other["decisions"] != meta["kirameki_decisions"]:
                raise RuntimeError("site decision count mismatch")
            if other["simulations"] != settings.effective_simulations() * other["search_decisions"]:
                raise RuntimeError("site simulation count mismatch")
            if (own["simulations"] != own["searchable_decisions"] * settings.effective_simulations()
                    or own["searchable_decisions"] > match.completed_turns[0]
                    or other["search_decisions"] > match.completed_turns[1]):
                raise RuntimeError("per-turn simulation budget mismatch")
        meta.update(mode=settings.mode, engine_identity=identity, actual=other)
        if bridge.gpu_info is not None:
            meta["inference_device"] = bridge.gpu_info
        record = _game_log_record(match, own, other)
        record["kirameki"] = meta
        _append_game_log(game.task, record)
        if match.status != RunStatus.NATURAL_TERMINAL:
            raise RuntimeError(f"Kirameki pair {game.task.pair_id} failed: {match.error_detail}")
        pair_id = game.task.pair_id
        pairs[pair_id][game.seat] = (match, record, own, other)
        if len(pairs[pair_id]) == 2:
            pair = pairs.pop(pair_id)
            totals = [{}, {}]
            for _, _, a, b in pair.values():
                _sum_numeric_stats(totals[0], a)
                _sum_numeric_stats(totals[1], b)
            if on_pair:
                on_pair(ParallelPairResult(
                    (pair[0][0], pair[1][0]), *totals, records=(pair[0][1], pair[1][1]),
                ))
        del active[game.slot]
        slots.append(game.slot)

    try:
        while pending or active:
            # Start replacements alongside an existing AI wave. Otherwise
            # one new second-seat game would block all main roots for 800
            # simulations on its own, padded to the full WebGPU batch.
            refill = not active or any(g.phase() == "ai" for g in active.values())
            while refill and slots and pending:
                task, seat = pending.popleft()
                slot = slots.pop()
                seed = task.policy_seed_base + 2 * task.pair_id
                active[slot] = _Game(slot, task, seat, local.new_game(seed))
            groups = defaultdict(list)
            for game in active.values():
                groups[game.phase()].append(game)
            phase = next(name for name in ("start", "human", "aux", "ai", "main") if groups[name])
            games = groups[phase]
            started = time.perf_counter()
            if phase in ("main", "aux"):
                replies = local.choose([(g.local, g.event) for g in games])
                stats["local_seconds"] += time.perf_counter() - started
                stats["local_batches"] += 1
                stats["local_requests"] += len(games)
                stats["local_max_rows"] = max(stats["local_max_rows"], len(games))
            else:
                response = bridge.call(dict(cmd="batchStep", items=[g.command() for g in games]))
                stats["site_seconds"] += time.perf_counter() - started
                stats["site_inference"] = response["stats"]
                replies = response["results"]
                for game, reply in zip(games, replies, strict=True):
                    game.counts = reply.pop("counts")
                    game.moves.extend(reply["moves"])
                    reply["moves"] = game.moves
            for game, reply in zip(games, replies, strict=True):
                try:
                    if phase == "start":
                        task = game.task
                        game.steps = _game_steps(
                            pair_id=task.pair_id, game_in_pair=game.seat, game_seed=task.game_seed,
                            policy_seeds=game.seeds, policy_names=(task.policy_a.name, task.policy_b.name),
                            local_id=0, kirameki=settings, catalog=catalog, payload=reply,
                            failure_dir=Path(task.failure_dir) / f"pair-{task.pair_id:06d}-game-{game.seat}",
                            max_completed_turns=task.max_completed_turns,
                        )
                        game.event = next(game.steps)
                    else:
                        game.event = game.steps.send(reply)
                except StopIteration as done:
                    finish(game, *done.value)
    finally:
        bridge.close()
    stats["local_inference"] = dict(batches=local.runner.batches, rows=local.runner.rows)
    return stats
