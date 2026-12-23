"""Tier-aware Color V2 features for the public market cards.

The module is intentionally stateless.  It only consumes the existing card
features and public/self global features, and summarizes each color by market
tier.  Per-card demand and unlock signals are formed before aggregation, while
all set reductions are permutation invariant.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from .features import (
    CARD_FEATURE_NAMES,
    GLOBAL_FEATURE_NAMES,
    MARKET_CAPACITY,
    SCALES,
    TIER_ORDER,
)
from .model import GEM_COLORS


TIER_METRIC_NAMES: tuple[str, ...] = (
    "max_cost",
    "max_need",
    "max_deficit",
    "deficit_sum",
    "deficit_cards",
    "unlock_cards",
    "unlock_points_max",
    "unlock_points_sum",
)

_MARKET_TIERS = len(TIER_ORDER)
_MARKET_SLOTS = _MARKET_TIERS * MARKET_CAPACITY
_CARD_POINTS = CARD_FEATURE_NAMES.index("points_scaled")
_CARD_COST = CARD_FEATURE_NAMES.index("cost_white_scaled")
_GLOBAL_SELF_TOKEN = GLOBAL_FEATURE_NAMES.index("self_token_white_scaled")
_GLOBAL_SELF_BONUS = GLOBAL_FEATURE_NAMES.index("self_bonus_white_scaled")
_CARD_DIM_REQUIRED = max(_CARD_POINTS + 1, _CARD_COST + len(GEM_COLORS))
_GLOBAL_DIM_REQUIRED = max(
    _GLOBAL_SELF_TOKEN + len(GEM_COLORS),
    _GLOBAL_SELF_BONUS + len(GEM_COLORS),
)


class ColorFeaturesV2(nn.Module):
    """Stateless tier-aware color features with no trainable parameters.

    For each gem color the output contains, per market tier:

    - maximum single-card cost, discounted need, and current deficit;
    - total deficit and number of cards with a positive deficit;
    - number of cards unlocked by one more token of that color after gold;
    - maximum and total points of those newly unlocked cards.

    Counts and costs are recovered from the existing scaled features using
    integer rounding.  This matches the observation encoder's real token,
    bonus, and gold counts and avoids precision-sensitive affordability checks.
    """

    extra_dim: int = _MARKET_TIERS * len(TIER_METRIC_NAMES)

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("token_scales", torch.tensor(SCALES.token_by_color[:5]), persistent=False)

    def forward(
        self, cards: Tensor, known: Tensor, global_features: Tensor
    ) -> Tensor:
        batch = cards.shape[0]
        if cards.ndim != 3 or cards.shape[1] != _MARKET_SLOTS:
            raise ValueError(f"cards must have shape [B,{_MARKET_SLOTS},card_dim]")
        if cards.shape[2] < _CARD_DIM_REQUIRED:
            raise ValueError(f"cards must have at least {_CARD_DIM_REQUIRED} features")
        if known.shape != (batch, _MARKET_SLOTS):
            raise ValueError(f"known must have shape [B,{_MARKET_SLOTS}]")
        if (
            global_features.ndim != 2
            or global_features.shape[0] != batch
            or global_features.shape[1] < _GLOBAL_DIM_REQUIRED
        ):
            raise ValueError(
                f"global_features must have shape [B,F] with F >= {_GLOBAL_DIM_REQUIRED}"
            )
        if not cards.is_floating_point() or not global_features.is_floating_point():
            raise TypeError("cards and global_features must be floating-point tensors")

        compute_dtype = torch.float64 if cards.dtype == torch.float64 else torch.float32
        card_values = cards.to(dtype=compute_dtype)
        global_values = global_features.to(dtype=compute_dtype)
        known = known.to(dtype=torch.bool)

        # Unknown/private slots may contain arbitrary storage values.  Mask them
        # before every reduction so they cannot affect or poison the summaries.
        card_values = torch.where(
            known.unsqueeze(-1), card_values, card_values.new_zeros(())
        )

        held_tokens = (
            global_values[
                :, _GLOBAL_SELF_TOKEN : _GLOBAL_SELF_TOKEN + len(GEM_COLORS)
            ]
            * self.token_scales
        ).round()
        held_bonuses = (
            global_values[
                :, _GLOBAL_SELF_BONUS : _GLOBAL_SELF_BONUS + len(GEM_COLORS)
            ]
            * SCALES.player_bonus
        ).round()
        gold = (
            global_values[:, GLOBAL_FEATURE_NAMES.index("self_token_gold_scaled")]
            * SCALES.token_by_color[-1]
        ).round()

        costs = (
            card_values[:, :, _CARD_COST : _CARD_COST + len(GEM_COLORS)]
            * SCALES.card_cost
        ).round()
        points = (card_values[:, :, _CARD_POINTS] * SCALES.card_points).round()
        need = (costs - held_bonuses[:, None, :]).clamp_min(0)
        deficit = (need - held_tokens[:, None, :]).clamp_min(0)
        total_deficit = deficit.sum(dim=-1, keepdim=True)

        # One additional token of a color removes one gemless deficit point.
        # Gold then covers the remainder, so a card is newly unlockable exactly
        # when its five-color deficit equals current gold + 1 and this color is
        # part of that deficit.
        unlock = (
            known.unsqueeze(-1)
            & (deficit > 0)
            & (total_deficit == gold[:, None, None] + 1)
        )
        unlock_points = torch.where(unlock, points.unsqueeze(-1), 0)
        unlock_float = unlock.to(dtype=compute_dtype)

        tiers = _MARKET_TIERS
        capacity = MARKET_CAPACITY
        colors = len(GEM_COLORS)
        costs = costs.reshape(batch, tiers, capacity, colors)
        need = need.reshape(batch, tiers, capacity, colors)
        deficit = deficit.reshape(batch, tiers, capacity, colors)
        unlock_float = unlock_float.reshape(batch, tiers, capacity, colors)
        unlock_points = unlock_points.reshape(batch, tiers, capacity, colors)

        metrics = (
            costs.amax(dim=2) / SCALES.card_cost,
            need.amax(dim=2) / SCALES.card_cost,
            deficit.amax(dim=2) / SCALES.card_cost,
            deficit.sum(dim=2) / (capacity * SCALES.card_cost),
            (deficit > 0).sum(dim=2).to(compute_dtype) / capacity,
            unlock_float.sum(dim=2) / capacity,
            unlock_points.amax(dim=2) / SCALES.card_points,
            unlock_points.sum(dim=2) / (capacity * SCALES.card_points),
        )
        # [B, tier, color, metric] -> [B, color, tier * metric].
        result = torch.stack(metrics, dim=-1).permute(0, 2, 1, 3)
        return result.reshape(batch, colors, self.extra_dim).to(dtype=cards.dtype)


class ColorGroups(nn.Module):
    """Split ordinary color columns from scalars, including gold."""

    width = 32

    def __init__(self, names: tuple[str, ...]):
        super().__init__()
        colors = tuple(c.value for c in GEM_COLORS)
        groups = [[names.index(name.replace(colors[0], c)) for c in colors]
                  for name in names if colors[0] in name.split("_")]
        used = {i for group in groups for i in group}
        scalars = [i for i in range(len(names)) if i not in used]
        self.register_buffer("scalars", torch.tensor(scalars), persistent=False)
        self.register_buffer("groups", torch.tensor(groups), persistent=False)


class LocalColorEncoder(ColorGroups):
    """Share one MLP across five colors within each entity type, without color IDs."""

    def __init__(self, names: tuple[str, ...], extra_features: int = 0):
        super().__init__(names)
        self.local = nn.Sequential(
            nn.Linear(len(self.groups) + extra_features, self.width),
            nn.GELU(),
            nn.Linear(self.width, self.width),
        )
        self.output_dim = len(self.scalars) + self.width

    def forward(self, inputs: Tensor, resources: Tensor | None = None,
                opponent_deficit: Tensor | None = None) -> Tensor:
        # [batch, entity, color, feature]. Join related quantities before pooling.
        features = inputs[..., self.groups].transpose(-1, -2)
        if resources is not None:
            features = torch.cat((features, resources[:, None].expand(-1, inputs.size(1), -1, -1)), -1)
        if opponent_deficit is not None:
            features = torch.cat((features, opponent_deficit.unsqueeze(-1)), -1)
        pooled = self.local(features).sum(dim=2)
        return torch.cat((inputs[..., self.scalars], pooled), -1)


class ActionColorEncoder(ColorGroups):
    """Pool normalized contextual tokens separately for every action resource group."""

    def __init__(self, names: tuple[str, ...], hidden: int):
        super().__init__(names)
        self.projection = nn.Linear(hidden, self.width - 1, bias=False)
        self.output_dim = len(self.scalars) + self.width * len(self.groups)

    def forward(self, inputs: Tensor, colors: Tensor) -> Tensor:
        features = self.projection(colors)
        # Keep the amount even when all contextual features are zero.
        basis = torch.cat((torch.ones_like(features[..., :1]), features), -1)
        weights = inputs[..., self.groups]
        pooled = torch.bmm(weights.flatten(1, 2), basis)
        return torch.cat((inputs[..., self.scalars], pooled.reshape(*inputs.shape[:2], -1)), -1)
