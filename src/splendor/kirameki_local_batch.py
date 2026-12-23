"""Cross-game batched local policy execution for Kirameki matches."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from .actions import Action
from .catalog import Catalog, load_default_catalog
from .contracts import DecisionRequest
from .evaluation import SerializablePolicySpec
from .mcts_policy import MCTSConfig
from .model import DecisionPhase
from .native_policy import NativeBatchRunner, NativeGreedyPolicy, NativePUCTSearchPolicy
from .opponent_pool import load_frozen_actor_critic_checkpoint
from .search_inference import FrozenSearchInference, InferenceConfig


@dataclass(slots=True, eq=False)
class LocalGameState:
    """Per-game policy state sharing one batch-owned model and evaluator."""

    batch: LocalBatch = field(repr=False)
    seed: int
    main_policy: NativePUCTSearchPolicy | NativeGreedyPolicy
    greedy_policy: NativeGreedyPolicy


class LocalBatch:
    """Drive independent games through one shared native inference runner.

    The checkpoint, evaluator and native batch runner are created once.  Each
    game owns independent policy objects for cumulative statistics and seed
    state, while every network evaluation is grouped by the shared runner.
    """

    def __init__(self, spec: SerializablePolicySpec, device: str, capacity: int) -> None:
        if spec.kind != "greedy_checkpoint" and (
            spec.kind != "mcts_checkpoint" or spec.search_backend != "native"
        ):
            raise ValueError("LocalBatch requires greedy_checkpoint or native mcts_checkpoint")

        inference = (InferenceConfig(**spec.inference)
                     if spec.inference is not None else InferenceConfig())
        self.spec = spec
        self.capacity = capacity
        self.catalog: Catalog = load_default_catalog()
        checkpoint = Path(spec.checkpoint)
        self.checkpoint_sha256 = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        self.model = load_frozen_actor_critic_checkpoint(checkpoint, device=device)
        self.evaluator = FrozenSearchInference(
            self.model, device=device, config=inference
        )
        self.device = self.evaluator.device
        buckets = (tuple(self.evaluator.config.candidate_buckets)
                   if self.evaluator.config.mode == "compiled"
                   else (16, 32, 48, 64))
        self.runner = NativeBatchRunner(
            self.evaluator, self.catalog, capacity=capacity, buckets=buckets
        )

    def new_game(self, seed: int) -> LocalGameState:
        """Create an independent policy state for one game."""

        if type(seed) is not int:
            raise ValueError("game policy seed must be an integer")
        greedy = NativeGreedyPolicy(
            self.model,
            evaluator=self.evaluator,
            catalog=self.catalog,
            device=self.device,
            model_version=self.checkpoint_sha256,
        )
        if self.spec.kind == "greedy_checkpoint":
            main: NativePUCTSearchPolicy | NativeGreedyPolicy = greedy
        else:
            assert self.spec.search_config is not None
            values = dict(self.spec.search_config)
            values["seed"] = int(values.get("seed", 0)) ^ seed
            main = NativePUCTSearchPolicy(
                self.model,
                config=MCTSConfig(**values),
                evaluator=self.evaluator,
                catalog=self.catalog,
                device=self.device,
                model_version=self.checkpoint_sha256,
            )
        return LocalGameState(self, seed, main, greedy)

    def _check_state(self, state: object) -> LocalGameState:
        if not isinstance(state, LocalGameState) or state.batch is not self:
            raise ValueError("game state does not belong to this LocalBatch")
        return state

    @staticmethod
    def _policy_for(
        state: LocalGameState, request: DecisionRequest
    ) -> NativePUCTSearchPolicy | NativeGreedyPolicy:
        if request.observation.phase is DecisionPhase.MAIN_ACTION:
            return state.main_policy
        return state.greedy_policy

    def choose(
        self,
        items: Sequence[tuple[LocalGameState, DecisionRequest]],
    ) -> list[Action]:
        """Choose one action per (state, request), preserving input order."""

        if len({state for state, _ in items}) != len(items):
            raise ValueError("each game state may appear at most once per choose call")
        selected: dict[int, Action] = {}
        jobs = []
        for index, (state, request) in enumerate(items):
            self._check_state(state)
            policy = self._policy_for(state, request)
            if len(request.legal_actions) == 1:
                policy.stats.decisions += 1
                policy.stats.single_candidate_decisions += 1
                selected[index] = request.legal_actions[0]
                continue
            job = policy.start_job(request, add_root_noise=False, temperature=0.0)
            jobs.append((index, request, job))

        pending = [job for _, _, job in jobs]
        while pending:
            active = [job for job in pending if not job.done]
            if not active:
                break
            if self.runner.run(active) == 0:
                raise RuntimeError("native local batch made no progress")
            pending = active

        for index, request, job in jobs:
            selected[index] = request.legal_actions[job.result.chosen_candidate_index]
        return [selected[index] for index in range(len(items))]

    def stats(self, state: LocalGameState) -> dict[str, int | float]:
        """Return cumulative per-game statistics, including real simulations."""

        state = self._check_state(state)
        policies = (state.main_policy,) if state.main_policy is state.greedy_policy else (
            state.main_policy, state.greedy_policy
        )
        totals: dict[str, int | float] = {}
        for policy in policies:
            for name, value in policy.stats.to_dict().items():
                totals[name] = totals.get(name, 0) + value
        return totals
