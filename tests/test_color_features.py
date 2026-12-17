from __future__ import annotations

import pytest
import torch

from splendor.color_features import ColorFeaturesV2, TIER_METRIC_NAMES
from splendor.features import CARD_FEATURE_NAMES, GLOBAL_FEATURE_NAMES, SCALES
from splendor.model import GEM_COLORS


COLOR_NAMES = tuple(color.value for color in GEM_COLORS)
METRIC_INDEX = {name: index for index, name in enumerate(TIER_METRIC_NAMES)}
MARKET_SLOTS = 12
TIER_WIDTH = 4


def _cards(dtype: torch.dtype = torch.float32) -> torch.Tensor:
    return torch.zeros((1, MARKET_SLOTS, len(CARD_FEATURE_NAMES)), dtype=dtype)


def _global(dtype: torch.dtype = torch.float32) -> torch.Tensor:
    return torch.zeros((1, len(GLOBAL_FEATURE_NAMES)), dtype=dtype)


def _place_card(
    cards: torch.Tensor,
    slot: int,
    *,
    costs: dict[str, int] | None = None,
    points: int = 0,
) -> None:
    tier = slot // TIER_WIDTH + 1
    cards[:, slot, CARD_FEATURE_NAMES.index("valid")] = 1
    cards[:, slot, CARD_FEATURE_NAMES.index("known")] = 1
    cards[:, slot, CARD_FEATURE_NAMES.index(f"tier_{tier}")] = 1
    cards[:, slot, CARD_FEATURE_NAMES.index("source_market")] = 1
    cards[:, slot, CARD_FEATURE_NAMES.index("points_scaled")] = (
        points / SCALES.card_points
    )
    for color, amount in (costs or {}).items():
        cards[:, slot, CARD_FEATURE_NAMES.index(f"cost_{color}_scaled")] = (
            amount / SCALES.card_cost
        )


def _set_resources(
    global_features: torch.Tensor,
    *,
    tokens: dict[str, int] | None = None,
    gold: int = 0,
) -> None:
    for color, amount in (tokens or {}).items():
        index = COLOR_NAMES.index(color)
        global_features[
            :, GLOBAL_FEATURE_NAMES.index(f"self_token_{color}_scaled")
        ] = amount / SCALES.token_by_color[index]
    global_features[
        :, GLOBAL_FEATURE_NAMES.index("self_token_gold_scaled")
    ] = gold / SCALES.token_by_color[-1]


def _metric(output: torch.Tensor, color: str, tier: int, metric: str) -> float:
    color_index = COLOR_NAMES.index(color)
    offset = tier * len(TIER_METRIC_NAMES) + METRIC_INDEX[metric]
    return float(output[0, color_index, offset])


def _gold_scenario(
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    cards = _cards(dtype)
    known = torch.zeros((1, MARKET_SLOTS), dtype=torch.bool)
    for slot in range(3):
        known[:, slot] = True
    _place_card(cards, 0, costs={"white": 3}, points=2)
    _place_card(cards, 1, costs={"blue": 2}, points=5)
    _place_card(cards, 2, costs={"white": 4}, points=4)
    global_features = _global(dtype)
    _set_resources(global_features, tokens={"white": 1}, gold=1)
    return cards, known, global_features


def test_api_shape_dtype_and_no_parameters() -> None:
    module = ColorFeaturesV2()
    assert type(ColorFeaturesV2.extra_dim) is int
    assert module.extra_dim == 3 * len(TIER_METRIC_NAMES)
    assert sum(parameter.numel() for parameter in module.parameters()) == 0
    assert not module.state_dict()

    cards = _cards()
    known = torch.zeros((1, MARKET_SLOTS), dtype=torch.bool)
    known[:, 0] = True
    _place_card(cards, 0, costs={"white": 2}, points=1)
    output = module(cards, known, _global())

    assert output.shape == (1, len(GEM_COLORS), module.extra_dim)
    assert output.dtype == cards.dtype
    assert torch.isfinite(output).all()


def test_unknown_cards_are_masked_before_aggregation() -> None:
    module = ColorFeaturesV2()
    cards = _cards()
    known = torch.zeros((1, MARKET_SLOTS), dtype=torch.bool)
    known[:, 0] = True
    known[:, 5] = True
    _place_card(cards, 0, costs={"white": 2}, points=1)
    _place_card(cards, 5, costs={"blue": 3, "red": 1}, points=4)
    global_features = _global()
    baseline = module(cards, known, global_features)

    poisoned = cards.clone()
    poisoned[~known] = float("nan")
    torch.testing.assert_close(
        module(poisoned, known, global_features), baseline, rtol=0, atol=0
    )

    empty = module(poisoned, torch.zeros_like(known), global_features)
    assert torch.isfinite(empty).all()
    assert torch.count_nonzero(empty) == 0


def test_permutation_within_each_market_tier_is_invariant() -> None:
    module = ColorFeaturesV2()
    cards = _cards()
    known = torch.ones((1, MARKET_SLOTS), dtype=torch.bool)
    for slot in range(MARKET_SLOTS):
        costs = {COLOR_NAMES[slot % len(COLOR_NAMES)]: slot % 5 + 1}
        _place_card(cards, slot, costs=costs, points=slot % 6)

    permutation = torch.tensor(
        [3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8], dtype=torch.long
    )
    baseline = module(cards, known, _global())
    permuted = module(cards[:, permutation], known[:, permutation], _global())
    torch.testing.assert_close(permuted, baseline, rtol=0, atol=1e-6)


def test_same_total_demand_with_different_card_distribution_differs() -> None:
    module = ColorFeaturesV2()
    known = torch.zeros((1, MARKET_SLOTS), dtype=torch.bool)
    known[:, :2] = True

    even = _cards()
    _place_card(even, 0, costs={"white": 2})
    _place_card(even, 1, costs={"white": 2})
    concentrated = _cards()
    _place_card(concentrated, 0, costs={"white": 1})
    _place_card(concentrated, 1, costs={"white": 3})

    even_output = module(even, known, _global())
    concentrated_output = module(concentrated, known, _global())

    assert _metric(even_output, "white", 0, "max_cost") == pytest.approx(2 / 7)
    assert _metric(concentrated_output, "white", 0, "max_cost") == pytest.approx(3 / 7)
    assert _metric(even_output, "white", 0, "deficit_sum") == pytest.approx(
        _metric(concentrated_output, "white", 0, "deficit_sum")
    )
    assert not torch.allclose(even_output, concentrated_output)


def test_one_token_unlock_uses_real_counts_and_gold() -> None:
    cards, known, global_features = _gold_scenario()
    module = ColorFeaturesV2()
    output = module(cards, known, global_features)

    assert _metric(output, "white", 0, "unlock_cards") == pytest.approx(1 / 4)
    assert _metric(output, "white", 0, "unlock_points_max") == pytest.approx(2 / 5)
    assert _metric(output, "white", 0, "unlock_points_sum") == pytest.approx(2 / 20)
    assert _metric(output, "blue", 0, "unlock_cards") == pytest.approx(1 / 4)
    assert _metric(output, "blue", 0, "unlock_points_max") == pytest.approx(5 / 5)

    _set_resources(global_features, tokens={"white": 1}, gold=2)
    with_more_gold = module(cards, known, global_features)
    assert _metric(with_more_gold, "white", 0, "unlock_cards") == pytest.approx(1 / 4)
    assert _metric(with_more_gold, "white", 0, "unlock_points_max") == pytest.approx(
        4 / 5
    )
    assert _metric(with_more_gold, "blue", 0, "unlock_cards") == 0


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_mixed_precision_preserves_dtype_and_values(dtype: torch.dtype) -> None:
    module = ColorFeaturesV2()
    cards, known, global_features = _gold_scenario(dtype)
    output = module(cards, known, global_features)
    expected = module(*_gold_scenario(torch.float32))

    assert output.dtype == dtype
    assert torch.isfinite(output).all()
    torch.testing.assert_close(output, expected.to(dtype), rtol=0, atol=0)
