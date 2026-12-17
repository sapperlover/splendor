"""AlphaZero supervised policy/value learner over frozen MCTS self-play data.

The learner is deliberately separate from the MCTS search, the rules engine
and the historical PPO trainer.  It consumes archived ``policy_target`` and
terminal ``value_target`` labels through the existing ragged collator, trains
every original ActorCritic parameter with plain AdamW, and keeps one
continuous optimizer/RNG state across rounds via the AlphaZero checkpoint
schema.

Loss semantics (per minibatch, ``i`` indexes positions):

``L_pi = sum_i(policy_weight_i * CE(target_i, masked_softmax(logits_i))) / sum_i(policy_weight_i)``
``L_v  = sum_i(value_weight_i * (value_i - value_target_i)^2) / sum_i(value_weight_i)``
``L    = policy_loss_weight * L_pi + value_loss_weight * L_v``

Padding rows never enter the softmax or either denominator, and padding
log-probabilities are replaced by zero before multiplying the target so
``0 * -inf`` cannot produce NaN.  Single-candidate samples carry
``policy_weight=0``; a batch made only of them yields a differentiable zero
policy loss while still training the critic.
"""

from __future__ import annotations

import json
import math
import os
import time
import numpy as np
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch
from torch import Tensor
from torch.nn.utils import clip_grad_norm_

from .actor_critic import (ActorCritic, TorchDecisionBatch, TorchStateBatch, _packed_to_device,
    concatenate_state_batches, decision_state_batch, tensorize_batch, tensorize_state)
from .alphazero_checkpoint import (
    load_alphazero_checkpoint, move_optimizer_state, save_alphazero_checkpoint,
)
from .alphazero_replay import PositionPool, ReplayReference
from .opponent_pool import load_frozen_actor_critic_checkpoint
from .policy_surprise import PolicySurpriseConfig, PolicySurpriseWeighting
from .rng import DeterministicRng
from .features import EncodedStateBatch
from .selfplay_data import (SelfPlayBatch, SelfPlaySample, ValueBatch,
                            collate_selfplay_samples, collate_value_samples)
from .training_timing import TrainingStepTiming, TrainingTimingWindow
from .value_auxiliary import ValueAuxiliaryConfig, auxiliary_targets
from .continuation_auxiliary import (ContinuationAuxiliaryConfig, continuation_targets,
    continuation_loss_sums, continuation_loss, continuation_metrics, continuation_gradient_tasks, continuation_config_identity)
from .progress_auxiliary import (ProgressAuxiliaryConfig, progress_targets,
                                 progress_loss_sums, progress_metrics)

DEFAULT_DEVICE = "cuda"
_EPS = torch.finfo(torch.float32).tiny


def _gradient_l2_norm(gradients, reference):
    norms = [gradient.detach().norm(2) for gradient in gradients if gradient is not None]
    return torch.stack(norms).norm(2) if norms else reference.new_zeros(())


def encoder_gradient_metrics(parameters, tasks):
    """Pre-clip L2 task gradients, without accumulating into parameter .grad."""
    norms = []
    for name, (loss, coefficient) in tasks.items():
        gradients = torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)
        norms.append(_gradient_l2_norm(gradients, parameters[0]))
    metrics = {}
    for (name, (_, coefficient)), norm in zip(tasks.items(), torch.stack(norms).cpu().tolist() if norms else ()):
        metrics[f"encoder_grad_norm_{name}"] = norm
        metrics[f"encoder_grad_norm_{name}_weighted"] = abs(coefficient) * norm
    return metrics


def _cpu_scalar_sums(sums):
    """Read detached scalar sums with one device-to-host synchronization."""
    return dict(zip(sums, torch.stack([
        torch.as_tensor(value).detach() for value in sums.values()
    ]).cpu().tolist()))


def label_statistics(batch: SelfPlayBatch | ValueBatch) -> dict[str, float | int]:
    """CPU label-only statistics; no RNG, model call or CUDA synchronization."""
    if isinstance(batch, ValueBatch):
        target_entropy_sum, policy_positions = 0.0, 0
    else:
        targets = np.where(batch.decisions.candidate_mask, batch.policy_targets, 0).astype(np.float64)
        logs = np.zeros_like(targets)
        np.log(targets, out=logs, where=targets > 0)
        weights = batch.policy_weights.astype(np.float64)
        target_entropy_sum = float(np.sum(-targets * logs * weights[:, None]))
        policy_positions = int(np.count_nonzero(weights))
    values = batch.value_targets.astype(np.float64)
    value_weights = batch.value_weights.astype(np.float64)
    return {
        "target_entropy_sum": target_entropy_sum,
        "policy_positions": policy_positions,
        "value_positions": int(np.count_nonzero(value_weights)),
        "value_target_sum": float(np.sum(values * value_weights)),
        "value_target_sq_sum": float(np.sum(values ** 2 * value_weights)),
    }


def metric_ratios(totals: Mapping[str, Any]) -> dict[str, Any]:
    policy = float(totals["policy_weight_sum"])
    value = float(totals["value_weight_sum"])
    return {
        "policy_loss": totals["policy_ce_sum"] / policy if policy else None,
        "target_entropy": totals["target_entropy_sum"] / policy if policy else None,
        "policy_entropy": totals["entropy_sum"] / policy if policy else None,
        "policy_kl": (totals["policy_ce_sum"] - totals["target_entropy_sum"]) / policy if policy else None,
        "value_loss": totals["value_sq_sum"] / value if value else None,
        "value_zero_mse": totals["value_target_sq_sum"] / value if value else None,
    }


class NonFiniteTrainingError(RuntimeError):
    """Raised instead of silently skipping a numerically broken update."""

    def __init__(self, message: str, *, details: Mapping[str, Any]) -> None:
        super().__init__(message)
        self.details = dict(details)


@dataclass(slots=True)
class DeferredTrainingRecord:
    """GPU scalar tensors plus CPU-only metadata for one completed update."""

    scalar_tensors: dict[str, Tensor]
    finalize: Callable[
        [dict[str, float], float, Mapping[str, Any], Mapping[str, Any] | None], dict[str, Any]
    ]
    references: tuple[ReplayReference, ...]
    round_train_step: int
    total_train_step: int
    label_statistics: dict[str, float | int]
    value_label_statistics: dict[str, float | int] | None
    context: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class LearnerConfig:
    device: str = DEFAULT_DEVICE
    batch_size: int = 256
    history_batch_size: int = 128
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    policy_loss_weight: float = 1.0
    value_loss_weight: float = 1.0
    max_grad_norm: float = 1.0
    steps_per_new_position: float = 4.0
    checkpoint_every_steps: int = 100
    validation_batch_size: int = 256
    max_steps_per_round: int | None = None

    @classmethod
    def from_dict(cls, raw):
        return DualLearnerConfig(**raw) if "value_learning_rate" in raw else cls(**raw)

    def __post_init__(self) -> None:
        if self.device not in ("cpu", "cuda"):
            raise ValueError("learner device must be cpu or cuda")
        for name in ("batch_size", "history_batch_size", "checkpoint_every_steps", "validation_batch_size"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.history_batch_size > self.batch_size:
            raise ValueError("history_batch_size cannot exceed batch_size")
        for name in ("learning_rate", "weight_decay", "policy_loss_weight", "max_grad_norm", "steps_per_new_position"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if (isinstance(self.value_loss_weight, bool)
                or not isinstance(self.value_loss_weight, (int, float))
                or not math.isfinite(self.value_loss_weight) or self.value_loss_weight < 0):
            raise ValueError("value_loss_weight must be finite and nonnegative")
        if self.max_steps_per_round is not None and (
            type(self.max_steps_per_round) is not int or self.max_steps_per_round <= 0
        ):
            raise ValueError("max_steps_per_round must be a positive integer or null")

    def steps_for_round(self, new_train_positions: int) -> int:
        if type(new_train_positions) is not int or new_train_positions < 0:
            raise ValueError("new_train_positions must be a nonnegative integer")
        steps = math.ceil(self.steps_per_new_position * new_train_positions / self.batch_size)
        if self.max_steps_per_round is not None:
            steps = min(steps, self.max_steps_per_round)
        return steps


@dataclass(frozen=True, slots=True, kw_only=True)
class DualLearnerConfig(LearnerConfig):
    """Keep the original learner config and frozen run identity unchanged."""
    value_learning_rate: float

    def __post_init__(self):
        LearnerConfig.__post_init__(self)
        lr = self.value_learning_rate
        if type(lr) not in (int, float) or not math.isfinite(lr) or lr <= 0:
            raise ValueError("value_learning_rate must be finite and positive")


@dataclass(slots=True)
class AlphazeroLossSums:
    """Unnormalized loss sums so batches of different weights can be combined."""

    policy_ce_sum: Tensor
    policy_weight_sum: Tensor
    value_sq_sum: Tensor
    value_weight_sum: Tensor
    entropy_sum: Tensor

    @property
    def policy_loss(self) -> Tensor:
        return self.policy_ce_sum / self.policy_weight_sum.clamp_min(_EPS)

    @property
    def value_loss(self) -> Tensor:
        return self.value_sq_sum / self.value_weight_sum.clamp_min(_EPS)

    @property
    def entropy(self) -> Tensor:
        return self.entropy_sum / self.policy_weight_sum.clamp_min(_EPS)

    def total(self, config: LearnerConfig) -> Tensor:
        return (
            config.policy_loss_weight * self.policy_loss
            + config.value_loss_weight * self.value_loss
        )


def alphazero_loss_sums(
    logits: Tensor,
    values: Tensor,
    *,
    candidate_mask: Tensor,
    policy_targets: Tensor,
    value_targets: Tensor,
    policy_weights: Tensor,
    value_weights: Tensor,
) -> AlphazeroLossSums:
    """Masked policy/value losses with padding-safe log-probabilities."""

    if logits.ndim != 2 or candidate_mask.shape != logits.shape:
        raise ValueError("logits and candidate mask must be [B, M]")
    if values.shape != value_targets.shape or values.shape != value_weights.shape:
        raise ValueError("value predictions and targets must share [B]")
    if policy_targets.shape != logits.shape or policy_weights.shape != values.shape:
        raise ValueError("policy targets and weights must match their predictions")
    masked_logits = logits.masked_fill(~candidate_mask, -torch.inf)
    log_probs = torch.log_softmax(masked_logits, dim=-1)
    safe_log_probs = torch.where(
        candidate_mask, log_probs, torch.zeros_like(log_probs)
    )
    policy_ce = -(policy_targets * safe_log_probs).sum(dim=-1)
    probabilities = torch.where(
        candidate_mask, log_probs.exp(), torch.zeros_like(log_probs)
    )
    entropy = -(probabilities * safe_log_probs).sum(dim=-1)
    squared_error = (values - value_targets) ** 2
    return AlphazeroLossSums(
        policy_ce_sum=(policy_ce * policy_weights).sum(),
        policy_weight_sum=policy_weights.sum(),
        value_sq_sum=(squared_error * value_weights).sum(),
        value_weight_sum=value_weights.sum(),
        entropy_sum=(entropy * policy_weights).sum(),
    )


@dataclass(frozen=True, slots=True)
class DrawnBatch:
    samples: tuple[SelfPlaySample, ...]
    references: tuple[ReplayReference, ...]
    current_positions: int
    history_positions: int
    source_positions: Mapping[str, int] | None = None
    # Split fitting stores policy samples here and value samples separately;
    # references concatenate policy first, then value, for the source ledgers.
    value_samples: tuple[SelfPlaySample, ...] | None = None


def draw_training_batch(
    current_pool: PositionPool,
    history_pool: PositionPool | None,
    rng: DeterministicRng,
    config: LearnerConfig,
) -> DrawnBatch:
    """Draw one minibatch: 128 current + 128 history when history exists."""

    if len(current_pool) == 0:
        raise ValueError("current position pool is empty")
    if history_pool is None or len(history_pool) == 0:
        history_count = 0
        history_pool = None
    else:
        history_count = config.history_batch_size
    current_count = config.batch_size - history_count
    samples: list[SelfPlaySample] = []
    references: list[ReplayReference] = []
    for _ in range(current_count):
        sample, reference = current_pool.sample(rng)
        samples.append(sample)
        references.append(reference)
    if history_pool is not None:
        for _ in range(history_count):
            sample, reference = history_pool.sample(rng)
            samples.append(sample)
            references.append(reference)
    return DrawnBatch(tuple(samples), tuple(references), current_count, history_count)


def collate_training_samples(samples: Sequence[SelfPlaySample]) -> SelfPlayBatch:
    return collate_selfplay_samples(samples)


def _torch_batch(batch: SelfPlayBatch, device: torch.device) -> dict[str, Tensor]:
    return _packed_to_device({
        "candidate_mask": batch.decisions.candidate_mask,
        "policy_targets": batch.policy_targets,
        "policy_weights": batch.policy_weights,
        "value_targets": batch.value_targets,
        "value_weights": batch.value_weights,
    }, device)


def _torch_value_batch(batch: ValueBatch | SelfPlayBatch, device: torch.device) -> dict[str, Tensor]:
    return _packed_to_device({
        "value_targets": batch.value_targets,
        "value_weights": batch.value_weights,
    }, device)


def resolve_learner_device(name: str) -> torch.device:
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "learner device 'cuda' was requested but CUDA is unavailable; "
            "set learner.device to 'cpu' explicitly"
        )
    return device


class AlphazeroLearner:
    """Trainable ActorCritic plus one continuous AdamW/sampling-RNG state."""

    def __init__(
        self,
        model: ActorCritic,
        config: LearnerConfig,
        *,
        sampling_rng: DeterministicRng,
        compile_training: bool = False,
    ) -> None:
        self.config = config
        self.device = resolve_learner_device(config.device)
        self.model = model.to(self.device)
        self.model.train()
        self.model.requires_grad_(True)
        self.compile_training = bool(compile_training and self.device.type == "cuda")
        self._compiled_policy_fn = None
        self._compiled_value_fn = None
        self._compiled_wdl_fn = None
        self._compiled_joint_fn = None
        self._compiled_joint_wdl_fn = None
        if self.compile_training:
            self._init_compiled_training()
        from .entity_attention import EntityAttentionDual
        self.dual = isinstance(self.model, EntityAttentionDual)
        if isinstance(config, DualLearnerConfig) and not self.dual:
            raise ValueError("value_learning_rate requires a dual network")
        # AdamW moments and step counters are per parameter. Disjoint groups
        # retain a single atomic checkpoint with independently adjustable rates.
        params = self.model.parameters()
        if self.dual:
            params = [
                dict(params=model.policy_model.parameters(), branch="policy"),
                dict(params=model.value_model.parameters(), branch="value",
                     lr=getattr(config, "value_learning_rate", config.learning_rate)),
            ]
        self.optimizer = torch.optim.AdamW(
            params,
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        self.sampling_rng = sampling_rng
        self.round_index = 0
        self.round_train_step = 0
        self.total_train_step = 0
        self.round_steps_target = 0
        self.replay_identity: dict[str, Any] = {}
        self.parent_checkpoint: dict[str, Any] = {}

    def _clip_gradients(self, policy_weights, value_weights, outcome_mask=None):
        if not self.dual:
            return clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm), {}
        # AdamW still advances moments and decays weights on a zero gradient.
        # Skip an unsupervised tower entirely, using the CPU label arrays.
        if outcome_mask is not None:
            value_weights = value_weights * outcome_mask

        def clip(group, active):
            if active:
                return clip_grad_norm_(group["params"], self.config.max_grad_norm)
            for parameter in group["params"]:
                parameter.grad = None
            return torch.zeros((), device=self.device)

        policy = clip(self.optimizer.param_groups[0], np.any(policy_weights))
        value = clip(self.optimizer.param_groups[1], self.config.value_loss_weight > 0 and np.any(value_weights))
        # The maximum preserves the existing "any gradient clipped" indicator.
        return torch.maximum(policy, value), dict(policy_grad_norm=policy, value_grad_norm=value)

    def _init_compiled_training(self) -> None:
        model = self.model
        decision_fields = tuple(
            name for name in TorchDecisionBatch.__dataclass_fields__ if name != "feature_schema_version"
        )
        state_fields = tuple(
            name for name in TorchStateBatch.__dataclass_fields__ if name != "feature_schema_version"
        )
        schema_version = model.config.feature_schema_version

        def policy_fn(*args: Tensor) -> Tensor:
            return model.policy_logits(TorchDecisionBatch(schema_version, *args))

        def value_fn(*args: Tensor) -> Tensor:
            return model.value_from_state(TorchStateBatch(schema_version, *args))

        self._compiled_policy_fn = torch.compile(policy_fn, dynamic=True)
        self._compiled_value_fn = torch.compile(value_fn)
        self._decision_fields = decision_fields
        self._state_fields = state_fields

        def joint_fn(*args):
            split = args[-1]
            prepared = TorchDecisionBatch(schema_version, *args[:len(decision_fields)])
            value_state = TorchStateBatch(schema_version, *args[len(decision_fields):-1])
            state = model.encode_state(concatenate_state_batches(
                decision_state_batch(prepared), value_state))
            policy_state = (state[0][:split], state[1][:split])
            value_state = (state[0][split:], state[1][split:])
            return model._actor_logits(prepared, policy_state), model.critic(value_state).squeeze(-1)

        self._compiled_joint_fn = torch.compile(joint_fn, dynamic=True)
        if hasattr(model, "wdl_logits_from_state"):
            def wdl_fn(*args: Tensor) -> Tensor:
                return model.wdl_logits_from_state(TorchStateBatch(schema_version, *args))
            self._compiled_wdl_fn = torch.compile(wdl_fn)

            def joint_wdl_fn(*args):
                split = args[-1]
                prepared = TorchDecisionBatch(schema_version, *args[:len(decision_fields)])
                value_state = TorchStateBatch(schema_version, *args[len(decision_fields):-1])
                state = model.encode_state(concatenate_state_batches(
                    decision_state_batch(prepared), value_state))
                policy_state = (state[0][:split], state[1][:split])
                value_state = (state[0][split:], state[1][split:])
                return model._actor_logits(prepared, policy_state), model.critic.logits(value_state)

            self._compiled_joint_wdl_fn = torch.compile(joint_wdl_fn, dynamic=True)

    def _forward_policy_logits(self, decisions: Any) -> Tensor:
        if self._compiled_policy_fn is None:
            return self.model.policy_logits(decisions)
        tb = decisions if isinstance(decisions, TorchDecisionBatch) else tensorize_batch(decisions, device=self.device)
        return self._compiled_policy_fn(*(getattr(tb, name) for name in self._decision_fields))

    def _forward_value_from_state(self, state_batch: Any) -> Tensor:
        if self._compiled_value_fn is None:
            return self.model.value_from_state(state_batch)
        ts = state_batch if isinstance(state_batch, TorchStateBatch) else tensorize_state(state_batch, device=self.device)
        return self._compiled_value_fn(*(getattr(ts, name) for name in self._state_fields))

    def _forward_wdl_logits_from_state(self, state_batch: Any) -> Tensor:
        if self._compiled_wdl_fn is None:
            return self.model.wdl_logits_from_state(state_batch)
        ts = state_batch if isinstance(state_batch, TorchStateBatch) else tensorize_state(state_batch, device=self.device)
        return self._compiled_wdl_fn(*(getattr(ts, name) for name in self._state_fields))

    def _supports_joint_value_encoding(self) -> bool:
        from .entity_attention import EntityAttention
        from .value_outcome import EntityAttentionWDL
        return type(self.model) is EntityAttention or type(self.model) is EntityAttentionWDL

    def _prepare_value_state(self, batch: Any) -> TorchStateBatch:
        state = decision_state_batch(batch)
        prepared = (tensorize_state(state, device=self.device)
                    if not isinstance(state, TorchStateBatch) else state.to(self.device))
        if prepared.feature_schema_version != self.model.config.feature_schema_version:
            raise ValueError("value batch feature schema version does not match model configuration")
        return prepared

    def _forward_policy_and_value(
        self, decisions: Any, value_decisions: Any, *, wdl: bool = False,
        timing: TrainingStepTiming | None = None,
    ) -> tuple[Tensor, Tensor]:
        prepared = self.model._prepare(decisions)
        value_state = self._prepare_value_state(value_decisions)
        split = prepared.global_features.shape[0]
        if timing is not None:
            timing.mark("model_forward")
        if self._compiled_joint_fn is not None:
            fn = self._compiled_joint_wdl_fn if wdl else self._compiled_joint_fn
            return fn(*(getattr(prepared, name) for name in self._decision_fields),
                      *(getattr(value_state, name) for name in self._state_fields), split)
        state = self.model.encode_state(concatenate_state_batches(
            decision_state_batch(prepared), value_state))
        policy_state = (state[0][:split], state[1][:split])
        value_state = (state[0][split:], state[1][split:])
        value = (self.model.critic.logits(value_state) if wdl
                 else self.model.critic(value_state).squeeze(-1))
        return self.model._actor_logits(prepared, policy_state), value

    @classmethod
    def warm_start(
        cls,
        checkpoint: str | Path,
        config: LearnerConfig,
        *,
        sampling_seed: int,
        replay_identity: Mapping[str, Any],
        parent_checkpoint: Mapping[str, Any],
        round_index: int,
        round_steps_target: int,
    ) -> AlphazeroLearner:
        """Load old weights once, then create a fresh optimizer for this loop."""

        model = load_frozen_actor_critic_checkpoint(Path(checkpoint), device="cpu")
        learner = cls(model, config, sampling_rng=DeterministicRng(sampling_seed))
        learner.round_index = int(round_index)
        learner.round_steps_target = int(round_steps_target)
        learner.replay_identity = dict(replay_identity)
        learner.parent_checkpoint = dict(parent_checkpoint)
        return learner

    @classmethod
    def resume(
        cls,
        checkpoint: str | Path,
        config: LearnerConfig,
        *,
        replay_identity: Mapping[str, Any],
        round_index: int,
        round_steps_target: int,
        compile_training: bool = False,
    ) -> AlphazeroLearner:
        """Restore parameters, optimizer, RNG and progress from one checkpoint."""

        resolve_learner_device(config.device)
        payload = load_alphazero_checkpoint(checkpoint, device=config.device)
        saved_config, requested_config = dict(payload.learner_config), asdict(config)
        # Storage cadence and validation batching can change across a resume without changing updates.
        for execution_field in ("checkpoint_every_steps", "validation_batch_size"):
            saved_config.pop(execution_field, None)
            requested_config.pop(execution_field, None)
        if saved_config != requested_config:
            raise ValueError("checkpoint learner configuration does not match this loop")
        if payload.replay_identity.get("digest") != replay_identity.get("digest"):
            raise ValueError("checkpoint was trained on a different frozen replay index")
        if payload.round_index != round_index:
            raise ValueError("checkpoint round index does not match the current round")
        if payload.round_steps_target != round_steps_target:
            raise ValueError("checkpoint step target does not match this round")
        model = payload.build_model(device=config.device)
        learner = cls(
            model,
            config,
            sampling_rng=DeterministicRng.restore(payload.sampling_rng_state),
            compile_training=compile_training,
        )
        learner.optimizer.load_state_dict(payload.optimizer_state_dict)
        move_optimizer_state(learner.optimizer, learner.device)
        learner.round_index = payload.round_index
        learner.round_train_step = payload.round_train_step
        learner.total_train_step = payload.total_train_step
        learner.round_steps_target = payload.round_steps_target
        learner.replay_identity = dict(payload.replay_identity)
        learner.parent_checkpoint = dict(payload.parent_checkpoint)
        torch.set_rng_state(payload.torch_cpu_rng_state.cpu())
        if payload.torch_cuda_rng_states and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(
                [state.cpu() for state in payload.torch_cuda_rng_states]
            )
        return learner

    @classmethod
    def continue_from(
        cls,
        checkpoint: str | Path,
        config: LearnerConfig,
        *,
        sampling_seed: int,
        replay_identity: Mapping[str, Any],
        parent_checkpoint: Mapping[str, Any],
        round_index: int,
        round_steps_target: int,
    ) -> AlphazeroLearner:
        """Start the round after ``checkpoint`` without resetting the optimizer.

        Model weights, AdamW moments and ``total_train_step`` stay continuous
        across the round boundary; only the round-local counters restart.  The
        sampling stream is re-seeded from this round's own seed, so a round's
        batch order follows that seed instead of how many steps the previous
        round happened to run.
        """

        resolve_learner_device(config.device)
        payload = load_alphazero_checkpoint(checkpoint, device=config.device)
        if payload.learner_config != asdict(config):
            raise ValueError("checkpoint learner configuration does not match this loop")
        if payload.round_index + 1 != round_index:
            raise ValueError("continuation must start the round after the checkpoint")
        model = payload.build_model(device=config.device)
        learner = cls(model, config, sampling_rng=DeterministicRng(sampling_seed))
        learner.optimizer.load_state_dict(payload.optimizer_state_dict)
        move_optimizer_state(learner.optimizer, learner.device)
        learner.round_index = int(round_index)
        learner.round_train_step = 0
        learner.total_train_step = payload.total_train_step
        learner.round_steps_target = int(round_steps_target)
        learner.replay_identity = dict(replay_identity)
        learner.parent_checkpoint = dict(parent_checkpoint)
        return learner

    def save(self, path: str | Path, *, metadata: Mapping[str, Any] | None = None) -> dict[str, Any]:
        return save_alphazero_checkpoint(
            path,
            model=self.model,
            optimizer=self.optimizer,
            learner_config=asdict(self.config),
            round_index=self.round_index,
            round_train_step=self.round_train_step,
            total_train_step=self.total_train_step,
            round_steps_target=self.round_steps_target,
            parent_checkpoint=self.parent_checkpoint,
            replay_identity=self.replay_identity,
            sampling_rng_state=self.sampling_rng.snapshot(),
            metadata=metadata,
        )

    def train_step(
        self, batch: SelfPlayBatch, *, references: Sequence[ReplayReference],
        value_batch: ValueBatch | SelfPlayBatch | None = None,
        value_auxiliary: ValueAuxiliaryConfig | None = None,
        auxiliary_labels: tuple[np.ndarray, np.ndarray] | None = None,
        progress_auxiliary: ProgressAuxiliaryConfig | None = None,
        progress_labels: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
        continuation_auxiliary: ContinuationAuxiliaryConfig | None = None,
        continuation_labels: dict[str, np.ndarray] | None = None,
        record_encoder_grad_norms: bool = False,
        timing: TrainingStepTiming | None = None,
        defer_scalar_readback: bool = False,
    ) -> dict[str, Any] | DeferredTrainingRecord:
        """Joint update with optional separate value samples and one global clip.

        Both losses backpropagate through the encoder. With no ``value_batch``
        the original shared-minibatch forward and update are unchanged.
        """

        if timing is not None:
            timing.mark("model_inputs")
        tensors = _torch_batch(batch, self.device)
        self.model.train()
        if (value_auxiliary is None) != (auxiliary_labels is None):
            raise ValueError("auxiliary configuration and labels must be supplied together")
        if (progress_auxiliary is None) != (progress_labels is None):
            raise ValueError("progress configuration and labels must be supplied together")
        if progress_auxiliary is not None and (value_auxiliary is not None or value_batch is None):
            raise ValueError("progress supervision requires separate value samples and no legacy auxiliary")
        if (continuation_auxiliary is None) != (continuation_labels is None):
            raise ValueError("continuation configuration and labels must be supplied together")
        if continuation_auxiliary is not None and (value_batch is None or value_auxiliary is not None or progress_auxiliary is not None):
            raise ValueError("continuation supervision requires separate value samples and no legacy auxiliaries")
        if record_encoder_grad_norms and continuation_auxiliary is None:
            raise ValueError("encoder task diagnostics require continuation supervision")
        joint_value = (value_batch is not None and continuation_auxiliary is None
                       and progress_auxiliary is None and self._supports_joint_value_encoding())
        if timing is not None and not joint_value:
            timing.mark("model_forward")
        if value_auxiliary is not None:
            if value_batch is not None:
                raise ValueError("auxiliary offline fitting requires one shared minibatch")
            if self.model.config.predict_score != (value_auxiliary.score_loss_weight > 0):
                raise ValueError("score head and auxiliary loss configuration disagree")
            logits, values, score_prediction, turns_prediction = self.model.forward_with_auxiliary(batch.decisions)
        elif value_batch is not None:
            if joint_value:
                logits, values = self._forward_policy_and_value(batch.decisions, value_batch.decisions, timing=timing)
            else:
                logits = self._forward_policy_logits(batch.decisions)
                # This value term is replaced by the separate batch below.
                values = torch.zeros_like(tensors["value_targets"])
        else:
            logits, values = self.model(batch.decisions)
        if timing is not None:
            timing.mark("policy_loss")
        terms = alphazero_loss_sums(
            logits,
            (torch.zeros_like(tensors["value_targets"]) if value_batch is not None else values),
            candidate_mask=tensors["candidate_mask"],
            policy_targets=tensors["policy_targets"],
            value_targets=tensors["value_targets"],
            policy_weights=tensors["policy_weights"],
            value_weights=tensors["value_weights"],
        )
        if value_batch is not None:
            if timing is not None:
                timing.mark("value_targets")
            value_tensors = _torch_value_batch(value_batch, self.device)
            if timing is not None:
                timing.mark("value_loss_and_finite_checks")
            state_batch = decision_state_batch(value_batch.decisions)
            if continuation_auxiliary is not None:
                values, continuation_predictions = self.model.value_with_continuation_from_state(state_batch)
            elif progress_auxiliary is not None:
                values, progress_logits = self.model.value_with_progress_from_state(state_batch)
            elif not joint_value:
                values = self._forward_value_from_state(state_batch)
            terms = AlphazeroLossSums(
                terms.policy_ce_sum, terms.policy_weight_sum,
                ((values - value_tensors["value_targets"]) ** 2 * value_tensors["value_weights"]).sum(),
                value_tensors["value_weights"].sum(), terms.entropy_sum,
            )
        total = terms.total(self.config)
        auxiliary_metrics = {}
        auxiliary_sums = None
        if continuation_auxiliary is not None:
            sums = continuation_loss_sums(continuation_predictions, continuation_labels,
                                          value_tensors["value_weights"], continuation_auxiliary)
            total = total + continuation_loss(sums, continuation_auxiliary)
            auxiliary_sums = sums
            if record_encoder_grad_norms:
                gradient_tasks = {"policy": (terms.policy_loss, self.config.policy_loss_weight),
                                  "value": (terms.value_loss, self.config.value_loss_weight)}
                gradient_tasks.update(continuation_gradient_tasks(sums, continuation_auxiliary))
        if progress_auxiliary is not None:
            sums = progress_loss_sums(progress_logits, progress_labels, value_tensors["value_weights"])
            progress_loss = (sums["progress_score_ce_sum"] + sums["progress_bonus_ce_sum"]) / (
                2 * sums["progress_weight_sum"].clamp_min(_EPS))
            total = total + progress_auxiliary.loss_weight * progress_loss
            auxiliary_sums = sums
        if value_auxiliary is not None:
            score_target, turns_target = [torch.as_tensor(x, device=self.device) for x in auxiliary_labels]
            if score_target.shape != values.shape or turns_target.shape != values.shape:
                raise ValueError("auxiliary targets must match the shared minibatch")
            weight = tensors["value_weights"]
            denominator = weight.sum().clamp_min(_EPS)
            turns_loss = ((turns_prediction - turns_target).square() * weight).sum() / denominator
            auxiliary_sums = {"remaining_turns_loss": turns_loss}
            if value_auxiliary.score_loss_weight > 0:
                score_loss = ((score_prediction - score_target).square() * weight).sum() / denominator
                total = total + value_auxiliary.score_loss_weight * score_loss
                auxiliary_sums["score_loss"] = score_loss
            total = total + value_auxiliary.turns_loss_weight * turns_loss
        self.optimizer.zero_grad(set_to_none=True)
        finite = (
            torch.isfinite(logits).all()
            & torch.isfinite(values).all()
            & torch.isfinite(total)
            & torch.isfinite(terms.policy_loss)
            & torch.isfinite(terms.value_loss)
        )
        if record_encoder_grad_norms:
            encoder_parameters = self.model.shared_encoder_parameters()
            auxiliary_metrics.update(encoder_gradient_metrics(encoder_parameters, gradient_tasks))
        if timing is not None:
            timing.mark("backward")
        total.backward()
        if timing is not None:
            timing.mark("grad_clip")
        grad_norm_tensor, branch_norms = self._clip_gradients(
            batch.policy_weights, (batch if value_batch is None else value_batch).value_weights)
        if timing is not None:
            timing.mark("scalar_readback")
        names = ("policy_loss", "value_loss", "total_loss", "policy_entropy", "policy_weight_sum",
                 "value_weight_sum", "policy_ce_sum", "value_sq_sum", "entropy_sum")
        scalar_tensors = dict(zip(names, (terms.policy_loss, terms.value_loss, total, terms.entropy,
                               terms.policy_weight_sum, terms.value_weight_sum, terms.policy_ce_sum,
                               terms.value_sq_sum, terms.entropy_sum)))
        readback_tensors = {
            "_finite_forward": finite.to(dtype=torch.float32),
            "_grad_norm": grad_norm_tensor,
            **branch_norms,
            **scalar_tensors,
            **(auxiliary_sums or {}),
        }
        if record_encoder_grad_norms:
            readback_tensors["_encoder_grad_norm_total"] = _gradient_l2_norm(
                (parameter.grad for parameter in encoder_parameters), encoder_parameters[0]
            )
        label_stats = label_statistics(batch)
        value_label_stats = (None if value_batch is None else
                             {key: value for key, value in label_statistics(value_batch).items()
                              if key.startswith("value_")})
        policy_batch_size = len(batch.value_targets)
        value_batch_size = None if value_batch is None else len(value_batch.value_targets)
        learning_rate = float(self.optimizer.param_groups[0]["lr"])
        if defer_scalar_readback:
            detached_tensors = {
                name: torch.as_tensor(value).detach().reshape(())
                for name, value in readback_tensors.items()
            }
            if timing is not None:
                timing.mark("optimizer_step")
            self.optimizer.step()
            if timing is not None:
                timing.mark("host_metrics")
            self.round_train_step += 1
            self.total_train_step += 1
            round_train_step, total_train_step = self.round_train_step, self.total_train_step

            def finalize(values: dict[str, float], grad_norm_value: float,
                         labels: Mapping[str, Any],
                         value_labels: Mapping[str, Any] | None) -> dict[str, Any]:
                return self._train_step_record_from_scalars(
                    values, grad_norm=grad_norm_value, names=names, labels=labels,
                    value_labels=value_labels, auxiliary_metrics=auxiliary_metrics,
                    continuation_auxiliary=continuation_auxiliary,
                    progress_auxiliary=progress_auxiliary,
                    value_auxiliary=value_auxiliary, learning_rate=learning_rate,
                    round_train_step=round_train_step, total_train_step=total_train_step,
                    policy_batch_size=policy_batch_size, value_batch_size=value_batch_size,
                )

            return DeferredTrainingRecord(
                detached_tensors, finalize, tuple(references),
                round_train_step, total_train_step, label_stats, value_label_stats,
            )
        scalars = _cpu_scalar_sums(readback_tensors)
        finite_ok = bool(scalars.pop("_finite_forward"))
        grad_norm = float(scalars.pop("_grad_norm"))
        if not finite_ok:
            raise NonFiniteTrainingError(
                f"nonfinite learner output at round {self.round_index} step {self.round_train_step}",
                details={
                    "round_index": self.round_index,
                    "round_train_step": self.round_train_step,
                    "total_train_step": self.total_train_step,
                    "policy_loss": float(scalars["policy_loss"]),
                    "value_loss": float(scalars["value_loss"]),
                    "references": [reference.to_dict() for reference in references],
                },
            )
        if not math.isfinite(grad_norm):
            raise NonFiniteTrainingError(
                f"nonfinite gradient norm at round {self.round_index} step {self.round_train_step}",
                details={
                    "round_index": self.round_index,
                    "round_train_step": self.round_train_step,
                    "total_train_step": self.total_train_step,
                    "grad_norm": grad_norm,
                    "references": [reference.to_dict() for reference in references],
                },
            )
        if timing is not None:
            timing.mark("optimizer_step")
        self.optimizer.step()
        if timing is not None:
            timing.mark("host_metrics")
        self.round_train_step += 1
        self.total_train_step += 1
        return self._train_step_record_from_scalars(
            scalars, grad_norm=grad_norm, names=names, labels=label_stats,
            value_labels=value_label_stats, auxiliary_metrics=auxiliary_metrics,
            continuation_auxiliary=continuation_auxiliary,
            progress_auxiliary=progress_auxiliary,
            value_auxiliary=value_auxiliary, learning_rate=learning_rate,
            round_train_step=self.round_train_step, total_train_step=self.total_train_step,
            policy_batch_size=policy_batch_size, value_batch_size=value_batch_size,
        )

    def _train_step_record_from_scalars(
        self, scalars: dict[str, float], *, grad_norm: float, names: Sequence[str],
        labels: Mapping[str, Any], value_labels: Mapping[str, Any] | None,
        auxiliary_metrics: Mapping[str, Any],
        continuation_auxiliary: ContinuationAuxiliaryConfig | None,
        progress_auxiliary: ProgressAuxiliaryConfig | None,
        value_auxiliary: ValueAuxiliaryConfig | None, learning_rate: float,
        round_train_step: int, total_train_step: int, policy_batch_size: int,
        value_batch_size: int | None,
    ) -> dict[str, Any]:
        auxiliary_metrics = dict(auxiliary_metrics)
        if "_encoder_grad_norm_total" in scalars:
            auxiliary_metrics["encoder_grad_norm_total"] = float(scalars.pop("_encoder_grad_norm_total"))
        if continuation_auxiliary is not None:
            auxiliary_metrics.update(continuation_metrics(scalars, continuation_auxiliary))
        if progress_auxiliary is not None:
            auxiliary_metrics.update(progress_metrics(scalars))
        if value_auxiliary is not None:
            auxiliary_metrics.update(remaining_turns_loss=scalars["remaining_turns_loss"],
                remaining_turns_mse=scalars["remaining_turns_loss"] * value_auxiliary.turns_scale ** 2)
            if value_auxiliary.score_loss_weight > 0:
                auxiliary_metrics.update(score_loss=scalars["score_loss"],
                    score_mse_points=scalars["score_loss"] * value_auxiliary.score_scale ** 2)
        record = {name: scalars[name] for name in names} | dict(labels) | {
            "event": "train_step",
            "round_index": self.round_index,
            "round_train_step": round_train_step,
            "total_train_step": total_train_step,
            "grad_norm": grad_norm,
            "grad_clipped": grad_norm > self.config.max_grad_norm,
            "learning_rate": learning_rate,
            "batch_size": policy_batch_size if value_batch_size is None else policy_batch_size + value_batch_size,
        }
        record.update(auxiliary_metrics)
        if value_batch_size is not None:
            record.update(value_labels)
            record.update(training_mode="joint_separate_batches",
                          policy_batch_size=policy_batch_size,
                          value_batch_size=value_batch_size)
        if self.dual:
            record.update(training_mode="dual", value_learning_rate=self.optimizer.param_groups[1]["lr"],
                          policy_grad_norm=scalars["policy_grad_norm"], value_grad_norm=scalars["value_grad_norm"])
        ratios = metric_ratios(record)
        record.update({key: ratios[key] for key in ("target_entropy", "policy_kl", "value_zero_mse")})
        return record

    def materialize_deferred_records(
        self, records: Sequence[DeferredTrainingRecord],
    ) -> list[dict[str, Any]]:
        """Read a whole window's GPU scalars with one host transfer, then validate it."""
        if not records:
            return []
        names = sorted({name for record in records for name in record.scalar_tensors})
        segments: list[Tensor] = []
        layout: dict[str, tuple[list[int], int, int]] = {}
        for name in names:
            present = [index for index, record in enumerate(records) if name in record.scalar_tensors]
            if not present:
                continue
            segment = torch.stack([
                records[index].scalar_tensors[name].to(dtype=torch.float64) for index in present
            ])
            layout[name] = (present, sum(existing.numel() for existing in segments), len(present))
            segments.append(segment)
        host = torch.cat(segments).cpu().tolist()
        values_by_record: list[dict[str, float]] = [{} for _ in records]
        for name, (present, offset, count) in layout.items():
            for index, value in zip(present, host[offset:offset + count], strict=True):
                values_by_record[index][name] = value
        result = []
        for record, values in zip(records, values_by_record, strict=True):
            finite_forward = values.pop("_finite_forward")
            grad_norm = values.pop("_grad_norm")
            if finite_forward != 1.0:
                raise NonFiniteTrainingError(
                    f"nonfinite learner output at round {self.round_index} step {record.round_train_step}",
                    details={
                        "round_index": self.round_index,
                        "round_train_step": record.round_train_step,
                        "total_train_step": record.total_train_step,
                        "policy_loss": values.get("policy_loss"),
                        "value_loss": values.get("value_loss"),
                        "references": [reference.to_dict() for reference in record.references],
                    },
                )
            if not math.isfinite(grad_norm):
                raise NonFiniteTrainingError(
                    f"nonfinite gradient norm at round {self.round_index} step {record.round_train_step}",
                    details={
                        "round_index": self.round_index,
                        "round_train_step": record.round_train_step,
                        "total_train_step": record.total_train_step,
                        "grad_norm": grad_norm,
                        "references": [reference.to_dict() for reference in record.references],
                    },
                )
            result.append(record.finalize(
                values, grad_norm, record.label_statistics, record.value_label_statistics,
            ))
        return result

    def train_split_step(
        self, policy_batch: SelfPlayBatch, value_batch: ValueBatch | SelfPlayBatch, *,
        references: Sequence[ReplayReference], policy_max_grad_norm: float,
        value_max_grad_norm: float,
    ) -> dict[str, Any]:
        """Fit attention policy/trunk and detached value head on separate batches.

        Keep the existing AdamW parameter order and moments. The two disjoint
        parameter sets are clipped independently before the single update.
        """
        if self.model.config.architecture != "entity_attention_v1":
            raise ValueError("split fitting requires entity_attention_v1")
        for norm in (policy_max_grad_norm, value_max_grad_norm):
            if not math.isfinite(norm) or norm <= 0:
                raise ValueError("split gradient limits must be finite and positive")
        p = _torch_batch(policy_batch, self.device)
        v = _torch_value_batch(value_batch, self.device)
        self.model.train()
        prepared = self.model._prepare(policy_batch.decisions)
        logits = self.model._actor_logits(prepared, self.model.encode_state(prepared))
        # No trunk graph is needed for the value-only batch. Detach is explicit
        # at the value head boundary; inference forward remains unchanged.
        with torch.no_grad():
            state = self.model.encode_state(self._prepare_value_state(value_batch.decisions))
        values = self.model.critic((state[0].detach(), state[1])).squeeze(-1)
        policy_terms = alphazero_loss_sums(
            logits, torch.zeros_like(p["value_targets"]),
            candidate_mask=p["candidate_mask"], policy_targets=p["policy_targets"],
            value_targets=p["value_targets"], policy_weights=p["policy_weights"],
            value_weights=torch.zeros_like(p["value_weights"]),
        )
        terms = AlphazeroLossSums(
            policy_terms.policy_ce_sum, policy_terms.policy_weight_sum,
            ((values - v["value_targets"]) ** 2 * v["value_weights"]).sum(),
            v["value_weights"].sum(), policy_terms.entropy_sum,
        )
        total = terms.total(self.config)
        self.optimizer.zero_grad(set_to_none=True)
        details = {"round_index": self.round_index, "round_train_step": self.round_train_step,
                   "references": [ref.to_dict() for ref in references]}
        if not bool(torch.isfinite(logits).all() and torch.isfinite(values).all()
                    and torch.isfinite(total)):
            raise NonFiniteTrainingError("nonfinite split learner output", details=details)
        total.backward()
        value_parameters = list(self.model.critic.parameters())
        value_ids = {id(param) for param in value_parameters}
        policy_parameters = [param for param in self.model.parameters() if id(param) not in value_ids]
        policy_norm = float(clip_grad_norm_(policy_parameters, policy_max_grad_norm))
        value_norm = float(clip_grad_norm_(value_parameters, value_max_grad_norm))
        if not math.isfinite(policy_norm) or not math.isfinite(value_norm):
            raise NonFiniteTrainingError("nonfinite split gradient norm", details=details | {
                "policy_grad_norm": policy_norm, "value_grad_norm": value_norm})
        self.optimizer.step()
        self.round_train_step += 1
        self.total_train_step += 1
        names = ("policy_loss", "value_loss", "total_loss", "policy_entropy", "policy_weight_sum",
                 "value_weight_sum", "policy_ce_sum", "value_sq_sum", "entropy_sum")
        scalars = torch.stack((terms.policy_loss, terms.value_loss, total, terms.entropy,
                               terms.policy_weight_sum, terms.value_weight_sum, terms.policy_ce_sum,
                               terms.value_sq_sum, terms.entropy_sum)).detach().cpu().tolist()
        labels = label_statistics(policy_batch)
        labels.update({key: value for key, value in label_statistics(value_batch).items()
                       if key.startswith("value_")})
        record = dict(zip(names, scalars)) | labels | {
            "event": "train_step", "training_mode": "split_policy_detached_value",
            "round_index": self.round_index, "round_train_step": self.round_train_step,
            "total_train_step": self.total_train_step,
            "policy_grad_norm": policy_norm, "value_grad_norm": value_norm,
            "policy_grad_clipped": policy_norm > policy_max_grad_norm,
            "value_grad_clipped": value_norm > value_max_grad_norm,
            "policy_max_grad_norm": policy_max_grad_norm, "value_max_grad_norm": value_max_grad_norm,
            "learning_rate": float(self.optimizer.param_groups[0]["lr"]),
            "policy_batch_size": len(policy_batch.value_targets),
            "value_batch_size": len(value_batch.value_targets),
            "batch_size": len(policy_batch.value_targets) + len(value_batch.value_targets),
        }
        ratios = metric_ratios(record)
        record.update({key: ratios[key] for key in ("target_entropy", "policy_kl", "value_zero_mse")})
        return record

    def evaluate_samples(self, samples: Sequence[SelfPlaySample]) -> dict[str, Any]:
        """Validation loss over whole games, never mixed into training pools."""

        if not samples:
            return {"available": False, "positions": 0, "policy_loss": None, "value_loss": None}
        was_training = self.model.training
        self.model.eval()
        totals = {
            "policy_ce_sum": 0.0,
            "policy_weight_sum": 0.0,
            "value_sq_sum": 0.0,
            "value_weight_sum": 0.0,
            "entropy_sum": 0.0,
            "positions": 0,
            "target_entropy_sum": 0.0,
            "policy_positions": 0,
            "value_positions": 0,
            "value_target_sum": 0.0,
            "value_target_sq_sum": 0.0,
        }
        gpu_sum_names = (
            "policy_ce_sum",
            "policy_weight_sum",
            "value_sq_sum",
            "value_weight_sum",
            "entropy_sum",
        )
        gpu_sums = {name: torch.zeros((), dtype=torch.float64, device=self.device) for name in gpu_sum_names}
        with torch.inference_mode():
            for start in range(0, len(samples), self.config.validation_batch_size):
                chunk = samples[start : start + self.config.validation_batch_size]
                batch = collate_selfplay_samples(chunk)
                tensors = _torch_batch(batch, self.device)
                logits, values = self.model(batch.decisions)
                terms = alphazero_loss_sums(
                    logits,
                    values,
                    candidate_mask=tensors["candidate_mask"],
                    policy_targets=tensors["policy_targets"],
                    value_targets=tensors["value_targets"],
                    policy_weights=tensors["policy_weights"],
                    value_weights=tensors["value_weights"],
                )
                for name in gpu_sum_names:
                    gpu_sums[name] += getattr(terms, name).to(dtype=torch.float64)
                totals["positions"] += len(chunk)
                for name, scalar in label_statistics(batch).items():
                    totals[name] += scalar
        totals.update(_cpu_scalar_sums(gpu_sums))
        self.model.train(was_training)
        return {"available": True, **totals, **metric_ratios(totals)}


def _append_jsonl(path: Path, record: Mapping[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def _write_metrics(handle, record: Mapping[str, Any]) -> None:
    handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def _reference_writer_persists_records(reference_writer: Any) -> bool:
    if reference_writer is None:
        return False
    persisted = getattr(reference_writer, "persist_records", None)
    if persisted is not None:
        return bool(persisted)
    writers = getattr(reference_writer, "writers", None)
    if writers is not None:
        return any(_reference_writer_persists_records(writer) for writer in writers)
    return True


def _reconcile_metrics_file(metrics_path: Path, *, round_index: int, committed_step: int) -> None:
    """Drop metrics for work the interrupted session never checkpointed.

    A session appends its metrics line before the next periodic checkpoint, so
    a crash can leave lines for steps that the resume runs again; the
    validation line is always rewritten when the round finishes.
    """

    if not metrics_path.is_file():
        return
    kept: list[str] = []
    dropped = False
    lines = metrics_path.read_text(encoding="utf-8").splitlines(keepends=True)
    content_lines = [index for index, line in enumerate(lines) if line.strip()]
    final_content_line = content_lines[-1] if content_lines else None
    # A power loss can leave a complete final object without its newline. It
    # must be rewritten before the resumed append or the next record would be
    # concatenated onto the same line.
    if lines and not lines[-1].endswith(("\n", "\r")):
        dropped = True
    for line_index, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            dropped = True
            continue
        try:
            record = json.loads(stripped)
        except json.JSONDecodeError as error:
            if line_index != final_content_line:
                raise ValueError(
                    f"corrupt training metrics JSON at line {line_index + 1}"
                ) from error
            # A crash can tear the final buffered append. Only that suffix is
            # safe to discard; corruption before the tail must stay visible.
            dropped = True
            break
        if (
            isinstance(record, dict)
            and record.get("event") == "train_step"
            and record.get("round_index") == round_index
            and type(record.get("round_train_step")) is int
            and record["round_train_step"] <= committed_step
        ):
            kept.append(stripped)
        else:
            dropped = True
    if not dropped:
        return
    temporary = metrics_path.with_suffix(metrics_path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for line in kept:
            handle.write(line + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(metrics_path)


def run_training_round(
    learner: AlphazeroLearner,
    *,
    steps_target: int,
    current_pool: PositionPool,
    history_pool: PositionPool | None,
    validation_samples: Sequence[SelfPlaySample],
    validation_games: int,
    checkpoint_dir: Path,
    metrics_path: Path,
    progress_callback: Callable[[Mapping[str, Any]], None] | None = None,
    reference_writer: Any = None,
    checkpoint_callback: Callable[[AlphazeroLearner, Path], None] | None = None,
    max_steps_this_session: int | None = None,
    checkpoint_steps: Sequence[int] = (),
    batch_drawer: Callable[[DeterministicRng], DrawnBatch] | None = None,
    split_grad_norms: tuple[float, float] | None = None,
    joint_separate_batches: bool = False,
    policy_surprise_weighting: PolicySurpriseConfig | None = None,
    value_auxiliary: ValueAuxiliaryConfig | None = None,
    progress_auxiliary: ProgressAuxiliaryConfig | None = None,
    continuation_auxiliary: ContinuationAuxiliaryConfig | None = None,
    encoder_grad_norm_every_steps: int = 0,
    batch_prefetch: Any = None,
    stop_condition: Callable[[], bool] | None = None,
    training_timing: TrainingTimingWindow | None = None,
    metrics_sync_every_steps: int = 20,
    defer_scalar_readback: bool | None = None,
) -> dict[str, Any]:
    """Drive one round of optimizer steps and checkpoint every N updates."""

    if steps_target < 0:
        raise ValueError("steps_target cannot be negative")
    if type(encoder_grad_norm_every_steps) is not int or encoder_grad_norm_every_steps < 0:
        raise ValueError("encoder_grad_norm_every_steps must be a nonnegative integer")
    if type(metrics_sync_every_steps) is not int or metrics_sync_every_steps <= 0:
        raise ValueError("metrics_sync_every_steps must be a positive integer")
    if encoder_grad_norm_every_steps and continuation_auxiliary is None:
        raise ValueError("encoder task diagnostics require continuation supervision")
    if joint_separate_batches and split_grad_norms is not None:
        raise ValueError("joint separate batches use the single global gradient limit")
    if training_timing is not None and split_grad_norms is not None:
        raise ValueError("stage timing requires the joint optimizer step")
    weighting_identity = asdict(policy_surprise_weighting) if policy_surprise_weighting is not None else None
    if learner.replay_identity.get("policy_surprise_weighting") != weighting_identity:
        raise ValueError("policy surprise weighting differs from checkpoint replay identity")
    weighter = PolicySurpriseWeighting(policy_surprise_weighting) if policy_surprise_weighting is not None else None
    auxiliary_identity = asdict(value_auxiliary) if value_auxiliary is not None else None
    if learner.replay_identity.get("value_auxiliary") != auxiliary_identity:
        raise ValueError("value auxiliary objective differs from checkpoint replay identity")
    if value_auxiliary is not None and (joint_separate_batches or split_grad_norms is not None):
        raise ValueError("auxiliary offline fitting requires joint shared minibatches")
    progress_identity = asdict(progress_auxiliary) if progress_auxiliary is not None else None
    if learner.replay_identity.get("progress_auxiliary") != progress_identity:
        raise ValueError("progress auxiliary differs from checkpoint replay identity")
    if progress_auxiliary is not None and (not joint_separate_batches or value_auxiliary is not None):
        raise ValueError("progress auxiliary requires joint separate batches without legacy auxiliary")
    continuation_identity = continuation_config_identity(continuation_auxiliary) if continuation_auxiliary is not None else None
    if learner.replay_identity.get("continuation_auxiliary") != continuation_identity:
        raise ValueError("continuation auxiliary differs from checkpoint replay identity")
    if continuation_auxiliary is not None and (not joint_separate_batches or value_auxiliary is not None or progress_auxiliary is not None):
        raise ValueError("continuation auxiliary requires joint separate batches without legacy auxiliaries")
    if learner.round_steps_target != steps_target:
        raise ValueError("learner step target disagrees with this training round")
    if max_steps_this_session is not None and max_steps_this_session <= 0:
        raise ValueError("max_steps_this_session must be positive")
    session_target = steps_target if max_steps_this_session is None else min(
        steps_target, learner.round_train_step + max_steps_this_session)
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = Path(metrics_path)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    # Metrics are appended ahead of the periodic checkpoint, so a resume drops
    # the lines that its checkpoint cannot account for before appending again.
    if reference_writer is not None and metrics_path.is_file():
        reference_writer.archive_metrics(metrics_path)
    _reconcile_metrics_file(
        metrics_path, round_index=learner.round_index, committed_step=learner.round_train_step
    )
    device = getattr(learner, "device", None)
    use_deferred = ((getattr(device, "type", None) == "cuda")
                    if defer_scalar_readback is None else bool(defer_scalar_readback))
    persist_reference_records = _reference_writer_persists_records(reference_writer)
    started = time.perf_counter()
    history_length = 0 if history_pool is None else len(history_pool)
    session_steps = session_positions = executed_session_steps = 0
    loss_sum = 0.0
    first_loss = last_loss = None
    timings = {name: 0.0 for name in ("draw_load", "collate", "update_host", "checkpoint", "validation")}
    pending_records: list[DeferredTrainingRecord] = []
    last_emitted_record: dict[str, Any] | None = None
    if batch_prefetch is not None:
        batch_prefetch.start(learner.sampling_rng, session_target - learner.round_train_step)

    def emit_record(record: Mapping[str, Any], references: Sequence[ReplayReference]) -> None:
        nonlocal session_steps, session_positions, loss_sum, first_loss, last_loss, last_emitted_record
        visible = dict(record)
        if reference_writer is not None:
            visible["reference_sha256"] = reference_writer.append(
                int(visible["round_train_step"]), references
            )
            if persist_reference_records:
                reference_writer.record_step(visible)
        _write_metrics(metrics_handle, visible)
        if progress_callback is not None:
            progress_callback(visible)
        session_steps += 1
        session_positions += visible["batch_size"]
        loss_sum += visible["total_loss"]
        if first_loss is None:
            first_loss = visible["total_loss"]
        last_loss = visible["total_loss"]
        last_emitted_record = visible

    def flush_pending() -> None:
        if not pending_records:
            return
        window = tuple(pending_records)
        materialized = learner.materialize_deferred_records(window)
        pending_records.clear()
        for deferred, record in zip(window, materialized, strict=True):
            record.update(deferred.context)
            emit_record(record, deferred.references)

    metrics_handle = metrics_path.open("a", encoding="utf-8", buffering=65536)
    try:
        while learner.round_train_step < session_target and not (stop_condition and stop_condition()):
            cache_before = current_pool.cache_stats()
            step_timing = (training_timing.start_step(
                               learner.round_train_step + 1, executed_session_steps)
                           if training_timing is not None else None)
            if step_timing is not None:
                step_timing.mark("prefetch_wait" if batch_prefetch is not None else "draw_load", cuda=False)
            tick = time.perf_counter()
            if batch_prefetch is None:
                drawn = (batch_drawer(learner.sampling_rng) if batch_drawer is not None else
                         draw_training_batch(current_pool, history_pool, learner.sampling_rng, learner.config))
            else:
                ready = batch_prefetch.next() if step_timing is None else batch_prefetch.next(timing=step_timing)
                drawn, committed_rng, batch, value_batch, prefetched_labels, worker_seconds, worker_pid = ready
                learner.sampling_rng = DeterministicRng.restore(committed_rng)
            draw_seconds = time.perf_counter() - tick
            if step_timing is not None:
                step_timing.mark("collate", cuda=False)
            tick = time.perf_counter()
            weighting_stats = None
            if batch_prefetch is None:
                batch = collate_training_samples(drawn.samples)
                value_batch = (collate_value_samples(drawn.value_samples)
                               if drawn.value_samples is not None else None)
            if weighter is not None:
                batch, weighting_stats = weighter.apply(batch, drawn.samples, drawn.references[:len(drawn.samples)])
            collate_seconds = time.perf_counter() - tick
            tick = time.perf_counter()
            uses_split_step = value_batch is not None and not joint_separate_batches
            defer_this_step = use_deferred and step_timing is None and not uses_split_step
            if not defer_this_step:
                flush_pending()
            if joint_separate_batches:
                if value_batch is None:
                    raise ValueError("joint separate batches require explicit value samples")
                progress_kwargs = ({} if progress_auxiliary is None else {
                    "progress_auxiliary": progress_auxiliary,
                    "progress_labels": (progress_targets(drawn.value_samples) if batch_prefetch is None else prefetched_labels)})
                if continuation_auxiliary is not None:
                    progress_kwargs.update(continuation_auxiliary=continuation_auxiliary,
                        continuation_labels=(continuation_targets(drawn.value_samples, continuation_auxiliary)
                                             if batch_prefetch is None else prefetched_labels))
                    step = learner.total_train_step + 1
                    if encoder_grad_norm_every_steps and (step == 1 or step % encoder_grad_norm_every_steps == 0):
                        progress_kwargs["record_encoder_grad_norms"] = True
                if step_timing is not None:
                    progress_kwargs["timing"] = step_timing
                if defer_this_step:
                    progress_kwargs["defer_scalar_readback"] = True
                record = learner.train_step(batch, value_batch=value_batch, references=drawn.references, **progress_kwargs)
            else:
                if (value_batch is None) != (split_grad_norms is None):
                    raise ValueError("split batches and independent gradient limits must be supplied together")
                auxiliary_kwargs = {}
                if value_auxiliary is not None:
                    auxiliary_kwargs = {"value_auxiliary": value_auxiliary,
                                        "auxiliary_labels": (auxiliary_targets(drawn.samples, value_auxiliary)
                                                             if batch_prefetch is None else prefetched_labels)}
                if step_timing is not None:
                    auxiliary_kwargs["timing"] = step_timing
                if defer_this_step:
                    auxiliary_kwargs["defer_scalar_readback"] = True
                record = (learner.train_step(batch, references=drawn.references, **auxiliary_kwargs) if value_batch is None else
                          learner.train_split_step(batch, value_batch, references=drawn.references,
                                                   policy_max_grad_norm=split_grad_norms[0],
                                                   value_max_grad_norm=split_grad_norms[1]))
            executed_session_steps += 1
            if step_timing is not None:
                step_timing.mark("end", cuda=False)
            update_seconds = time.perf_counter() - tick
            step_context: dict[str, Any] = {
                "seconds": {"draw_load": draw_seconds, "collate": collate_seconds,
                            "update_host": update_seconds},
                "current_positions": drawn.current_positions,
                "history_positions": drawn.history_positions,
            }
            if weighting_stats is not None:
                step_context["policy_surprise_weighting"] = weighting_stats
            if batch_prefetch is not None:
                step_context["prefetch"] = {"workers": batch_prefetch.workers, "worker_pid": worker_pid,
                                            "worker_collate_seconds": worker_seconds}
            for key, value in step_context["seconds"].items():
                timings[key] += value
            if drawn.source_positions is not None:
                step_context["source_positions"] = dict(drawn.source_positions)
            step_context["replay_cache"] = current_pool.cache_stats()
            step_context["cache_delta"] = {
                key: step_context["replay_cache"][key] - cache_before[key]
                for key in ("hits", "misses", "decode_count", "decoded_bytes", "load_seconds")
            }
            if isinstance(record, DeferredTrainingRecord):
                record.context.update(step_context)
                pending_records.append(record)
                round_step = record.round_train_step
            else:
                record.update(step_context)
                emit_record(record, drawn.references)
                round_step = int(record.get("round_train_step", learner.round_train_step))
            checkpoint_boundary = (
                round_step % learner.config.checkpoint_every_steps == 0
                or round_step == session_target
                or round_step in checkpoint_steps
            )
            if (step_timing is not None or round_step == 1
                    or round_step % metrics_sync_every_steps == 0 or checkpoint_boundary):
                flush_pending()
            if step_timing is not None:
                training_timing.finish_step()
            if checkpoint_boundary:
                flush_pending()
                metrics_handle.flush()
                os.fsync(metrics_handle.fileno())
                tick = time.perf_counter()
                if reference_writer is not None:
                    reference_writer.flush()
                metadata = None
                if reference_writer is not None and last_emitted_record is not None:
                    metadata = {"reference_ledger": str(reference_writer.path.resolve()),
                                "last_batch_sha256": last_emitted_record.get("reference_sha256")}
                learner.save(checkpoint_dir / f"step-{round_step:09d}.pt", metadata=metadata)
                timings["checkpoint"] += time.perf_counter() - tick
                if checkpoint_callback is not None:
                    tick = time.perf_counter()
                    checkpoint_callback(learner, checkpoint_dir / f"step-{round_step:09d}.pt")
                    timings["validation"] += time.perf_counter() - tick
        flush_pending()
        tick = time.perf_counter()
        validation = learner.evaluate_samples(validation_samples)
        timings["validation"] += time.perf_counter() - tick
        validation["games"] = validation_games
        validation["event"] = "validation"
        validation["round_index"] = learner.round_index
        _write_metrics(metrics_handle, validation)
        elapsed = time.perf_counter() - started
        timings["remainder"] = elapsed - sum(timings.values())
        return {
            "round_index": learner.round_index,
            "steps_target": steps_target,
            # Cumulative round progress, so a resumed session never double-counts
            # optimizer steps that were already committed by an earlier session.
            "steps_completed": learner.round_train_step,
            "steps_this_session": session_steps,
            "history_pool_positions": history_length,
            "checkpoint_every_steps": learner.config.checkpoint_every_steps,
            "metrics_path": str(metrics_path.resolve()),
            "mean_total_loss": loss_sum / session_steps if session_steps else None,
            "first_total_loss": first_loss,
            "last_total_loss": last_loss,
            "validation": validation,
            "replay_cache": current_pool.cache_stats(),
            "training_seconds": elapsed,
            "phase_seconds_this_session": timings,
            "steps_per_second_this_session": session_steps / elapsed,
            "positions_per_second_this_session": session_positions / elapsed,
        }
    finally:
        metrics_handle.flush()
        os.fsync(metrics_handle.fileno())
        metrics_handle.close()
