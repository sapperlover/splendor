import torch

from splendor.features import (
    ACTION_FEATURE_NAMES,
    ACTION_TYPE_NAMES,
    CARD_FEATURE_NAMES,
    FEATURE_SCHEMA,
    NOBLE_FEATURE_NAMES,
)
from splendor.model import GEM_COLORS
from splendor.structured_policy import StructuredPolicy


def _empty_raw(batch: int, candidates: int) -> torch.Tensor:
    return torch.zeros(batch, candidates, FEATURE_SCHEMA.action_dim)


def _action_offset(prefix: str, name: str) -> int:
    return ACTION_FEATURE_NAMES.index(f"{prefix}{name}")


def test_zero_initialized_shapes_and_optional_value_token() -> None:
    torch.manual_seed(7)
    model = StructuredPolicy(6)
    raw = torch.randn(2, 5, FEATURE_SCHEMA.action_dim)
    memory = torch.randn(2, 30, 6)
    value_token = torch.randn(2, 1, 6)
    memory_with_value = torch.cat((memory[:, :25], value_token, memory[:, 25:]), dim=1)

    logits = model(raw, memory)
    with_value = model(raw, memory_with_value)
    assert logits.shape == (2, 5)
    assert with_value.shape == (2, 5)
    torch.testing.assert_close(logits, torch.zeros_like(logits))
    torch.testing.assert_close(with_value, torch.zeros_like(with_value))
    assert all(torch.count_nonzero(parameter) == 0 for parameter in model.parameters())

    with torch.no_grad():
        for parameter in model.parameters():
            parameter.fill_(0.125)
    torch.testing.assert_close(model(raw, memory), model(raw, memory_with_value))


def test_every_parameter_has_first_step_gradient_and_learns() -> None:
    model = StructuredPolicy(4)
    raw = torch.ones(1, 3, FEATURE_SCHEMA.action_dim)
    memory = torch.ones(1, 6, 4)
    logits = model(raw, memory)
    torch.testing.assert_close(logits, torch.zeros_like(logits))

    (logits * torch.tensor([[1.0, 2.0, 4.0]])).sum().backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        assert parameter.grad.abs().sum() > 0, name

    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    optimizer.step()
    assert model(raw, memory).abs().sum() > 0


def test_action_category_and_color_terms_are_separate() -> None:
    model = StructuredPolicy(1)
    memory = torch.zeros(1, 6, 1)
    memory[0, -len(GEM_COLORS) :, 0] = torch.arange(1.0, 6.0)
    raw = _empty_raw(1, 6)

    with torch.no_grad():
        model.family.bias[ACTION_TYPE_NAMES.index("take_distinct")] = 1.5
        model.colors.weight[0, 0] = 2.0
        model.colors.weight[2, 0] = -1.0
        model.gold.bias[0] = 3.0
        model.gold.bias[1] = -2.0

    type_start = ACTION_FEATURE_NAMES.index("type_take_distinct")
    raw[0, 0, type_start + ACTION_TYPE_NAMES.index("take_distinct")] = 1.0
    raw[0, 0, _action_offset("take_", "white_scaled")] = 1.0

    raw[0, 1, type_start + ACTION_TYPE_NAMES.index("pay")] = 1.0
    raw[0, 1, _action_offset("payment_", "gold_scaled")] = 1.0

    raw[0, 2, type_start + ACTION_TYPE_NAMES.index("return_tokens")] = 1.0
    raw[0, 2, _action_offset("return_", "blue_scaled")] = 1.0

    raw[0, 3, type_start + ACTION_TYPE_NAMES.index("pay")] = 1.0
    raw[0, 3, _action_offset("payment_", "white_scaled")] = 1.0

    raw[0, 4, type_start + ACTION_TYPE_NAMES.index("return_tokens")] = 1.0
    raw[0, 4, _action_offset("return_", "gold_scaled")] = 1.0

    expected = torch.tensor([[3.5, 3.0, -2.0, 0.0, -2.0, 0.0]])
    torch.testing.assert_close(model(raw, memory), expected)


def test_card_and_noble_matching_intrinsic_scores_and_blind_tier() -> None:
    model = StructuredPolicy(1)
    memory = torch.zeros(1, 6, 1)
    memory[0, 0, 0] = 3.0
    raw = _empty_raw(1, 4)

    with torch.no_grad():
        model.card_match.weight[CARD_FEATURE_NAMES.index("points_scaled"), 0] = 1.0
        model.card_match.weight[CARD_FEATURE_NAMES.index("tier_2"), 0] = 2.0
        model.card_intrinsic[0] = 2.0
        model.card_intrinsic[1] = -1.5
        model.noble_match.weight[NOBLE_FEATURE_NAMES.index("points_scaled"), 0] = 4.0
        model.deck.weight[1, 0] = 3.0

    card_start = ACTION_FEATURE_NAMES.index("target_card.valid")
    card_valid = CARD_FEATURE_NAMES.index("valid")
    card_known = CARD_FEATURE_NAMES.index("known")
    card_points = CARD_FEATURE_NAMES.index("points_scaled")
    card_gold_gap = CARD_FEATURE_NAMES.index("gold_uncovered_deficit_scaled")

    raw[0, 0, card_start + card_valid] = 1.0
    raw[0, 0, card_start + card_known] = 1.0
    raw[0, 0, card_start + card_points] = 0.5
    raw[0, 0, card_start + card_gold_gap] = 0.2

    noble_start = ACTION_FEATURE_NAMES.index("target_noble.valid")
    noble_valid = NOBLE_FEATURE_NAMES.index("valid")
    noble_points = NOBLE_FEATURE_NAMES.index("points_scaled")
    raw[0, 1, noble_start + noble_valid] = 1.0
    raw[0, 1, noble_start + noble_points] = 1.0

    # A blind deck reservation retains only its public tier.  It must still be
    # scored even though its known flag and card identity are absent.
    raw[0, 2, ACTION_FEATURE_NAMES.index("type_reserve_deck")] = 1.0
    raw[0, 2, ACTION_FEATURE_NAMES.index("tier_2")] = 1.0
    expected = torch.tensor([[2.2, 12.0, 9.0, 0.0]])
    torch.testing.assert_close(model(raw, memory), expected)


def test_contextual_resources_distinguish_take_combinations_payment_and_return():
    from types import SimpleNamespace
    from splendor.features import GLOBAL_FEATURE_NAMES
    from splendor.structured_policy import ContextualPolicy

    model = ContextualPolicy(1)
    raw = _empty_raw(1, 5)
    memory = torch.ones(1, 30, 1)
    prepared = SimpleNamespace(global_features=torch.zeros(1, len(GLOBAL_FEATURE_NAMES)))
    for field, slots, width in (
        ("market_t1", 4, len(CARD_FEATURE_NAMES)), ("market_t2", 4, len(CARD_FEATURE_NAMES)),
        ("market_t3", 4, len(CARD_FEATURE_NAMES)), ("self_reserved", 3, len(CARD_FEATURE_NAMES)),
        ("nobles", 3, len(NOBLE_FEATURE_NAMES)),
    ):
        setattr(prepared, field, torch.zeros(1, slots, width))
        setattr(prepared, field + "_mask", torch.zeros(1, slots, dtype=torch.bool))

    for row, name in enumerate(("take_distinct", "take_pair", "pay", "return_tokens", "reserve_deck")):
        raw[0, row, ACTION_FEATURE_NAMES.index("type_" + name)] = 1
    raw[0, 0, ACTION_FEATURE_NAMES.index("take_white_scaled")] = 0.25
    raw[0, 0, ACTION_FEATURE_NAMES.index("take_blue_scaled")] = 0.25
    raw[0, 0, ACTION_FEATURE_NAMES.index("take_black_scaled")] = 0.25
    raw[0, 1, ACTION_FEATURE_NAMES.index("take_white_scaled")] = 0.5
    raw[0, 2, ACTION_FEATURE_NAMES.index("payment_gold_scaled")] = 0.2
    raw[0, 3, ACTION_FEATURE_NAMES.index("return_gold_scaled")] = 0.2
    raw[0, 4, ACTION_FEATURE_NAMES.index("tier_2")] = 1
    with torch.no_grad():
        model.colors.weight[:, 0] = torch.tensor([2., 4., 0., 0.])
        model.combinations.weight[0] = 3  # white and blue
        model.gold.bias[:] = torch.tensor([1., 5., -10.])
        model.deck.weight[1] = -1
    torch.testing.assert_close(model(raw, memory, prepared), torch.tensor([[4.5, 2., 1., -2., -1.]]))


def test_contextual_matching_is_permutation_invariant_for_identical_rows():
    from splendor.structured_policy import _target_scores

    rows = torch.tensor([[[1., 2.], [1., 2.], [1., 2.], [3., 4.]]])
    valid = torch.tensor([[True, True, False, True]])
    scores = torch.tensor([[[1.], [3.], [99.], [-1.]]], requires_grad=True)
    targets = rows[:, [3, 0]]
    out = _target_scores(targets, rows, valid, scores)
    torch.testing.assert_close(out, torch.tensor([[[-1.], [2.]]]))
    torch.testing.assert_close(out, _target_scores(targets, rows.flip(1), valid.flip(1), scores.flip(1)))
    out.sum().backward()
    torch.testing.assert_close(scores.grad.squeeze(), torch.tensor([0.5, 0.5, 0., 1.]))
