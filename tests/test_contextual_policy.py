from __future__ import annotations

from dataclasses import replace

import torch

from splendor._state import GameState, PendingTurn, PlayerState, ReservedCard
from splendor.actions import (
    Action,
    BuyMarket,
    BuyReserved,
    ClaimNoble,
    ReserveDeck,
    ReserveMarket,
    TakePair,
)
from splendor.actor_critic import TorchDecisionBatch, tensorize_batch
from splendor.catalog import Catalog
from splendor.contracts import DecisionRequest, Observation
from splendor.features import (
    ACTION_FEATURE_NAMES,
    FEATURE_SCHEMA,
    GLOBAL_FEATURE_NAMES,
    EncodedDecision,
    collate_encoded_decisions,
    encode_decision,
)
from splendor.model import Color, DecisionPhase, GEM_COLORS, ReservationSource, Tier, TokenVector
from splendor.observation import build_observation
from splendor.rules import legal_actions
from splendor.structured_policy import ContextualPolicy


HIDDEN = 30
CONTEXT_SLOTS = 30
MARKET_START = 3
SELF_RESERVED_START = MARKET_START + 3 * FEATURE_SCHEMA.market_capacity
OPPONENT_RESERVED_START = SELF_RESERVED_START + FEATURE_SCHEMA.reserved_capacity
NOBLE_START = OPPONENT_RESERVED_START + FEATURE_SCHEMA.reserved_capacity
TARGET_CARD_SLICE = slice(
    ACTION_FEATURE_NAMES.index("target_card.valid"),
    ACTION_FEATURE_NAMES.index("target_card.valid") + FEATURE_SCHEMA.card_dim,
)


def _main_state(initial_state: GameState, catalog: Catalog, *, bank_has_gold: bool) -> GameState:
    reserved = next(
        catalog.card(card_id)
        for card_id in initial_state.decks.tier_one
        if sum(tuple(catalog.card(card_id).cost)) <= 3
    )
    tokens = TokenVector(white=2, blue=2, green=2, red=2, black=2)
    supply = initial_state.supply.minus(tokens)
    opponent = initial_state.players[1]
    if not bank_has_gold:
        opponent = replace(opponent, tokens=TokenVector(gold=initial_state.supply.gold))
        supply = supply.minus(opponent.tokens)
    player = replace(
        initial_state.players[0],
        tokens=tokens,
        reserved_cards=(ReservedCard(reserved.card_id, ReservationSource.DECK),),
    )
    decks = initial_state.decks.replacing_tier(
        reserved.tier,
        tuple(
            card_id
            for card_id in initial_state.decks.for_tier(reserved.tier)
            if card_id != reserved.card_id
        ),
    )
    return replace(
        initial_state,
        supply=supply,
        decks=decks,
        players=(player, opponent),
    )


def _noble_state(initial_state: GameState, catalog: Catalog) -> GameState:
    noble_ids = tuple(sorted(initial_state.nobles_in_play)[:2])
    requirements = {color: 0 for color in GEM_COLORS}
    for noble_id in noble_ids:
        requirement = catalog.noble(noble_id).requirement
        for color in GEM_COLORS:
            requirements[color] = max(requirements[color], requirement.for_color(color))

    deck_ids = set(initial_state.decks.all_cards())
    purchased: list[str] = []
    for color in GEM_COLORS:
        needed = requirements[color]
        candidates = [
            card.card_id
            for card in catalog.cards
            if card.card_id in deck_ids and card.bonus is color and card.points == 0
        ]
        assert len(candidates) >= needed
        purchased.extend(candidates[:needed])

    moved = set(purchased)
    decks = initial_state.decks
    for tier in Tier:
        decks = decks.replacing_tier(
            tier,
            tuple(card_id for card_id in decks.for_tier(tier) if card_id not in moved),
        )
    player = replace(initial_state.players[0], purchased_card_ids=tuple(purchased))
    return replace(
        initial_state,
        decks=decks,
        players=(player, initial_state.players[1]),
        phase=DecisionPhase.CHOOSE_NOBLE,
        pending=PendingTurn(TakePair(Color.BLUE), eligible_noble_ids=noble_ids),
    )


def _encoded_decision(
    state: GameState, catalog: Catalog
) -> tuple[Observation, tuple[Action, ...], EncodedDecision]:
    observation = build_observation(state, 0, catalog)
    actions = legal_actions(state, catalog)
    encoded = encode_decision(DecisionRequest(observation, actions))
    return observation, actions, encoded


def _prepared(*encoded: EncodedDecision) -> TorchDecisionBatch:
    return tensorize_batch(collate_encoded_decisions(encoded))


def _masked_raw(prepared: TorchDecisionBatch) -> torch.Tensor:
    return torch.where(
        prepared.candidate_mask.unsqueeze(-1),
        prepared.candidate_features,
        torch.zeros_like(prepared.candidate_features),
    )


def _context_memory(batch_size: int = 1) -> torch.Tensor:
    return torch.eye(CONTEXT_SLOTS, dtype=torch.float32).unsqueeze(0).repeat(batch_size, 1, 1)


def _card_slot(observation: Observation, card_id: str) -> int:
    for tier_index, cards in enumerate(
        (observation.market.tier_one, observation.market.tier_two, observation.market.tier_three)
    ):
        for slot_index, card in enumerate(cards):
            if card.card_id == card_id:
                return (
                    MARKET_START
                    + tier_index * FEATURE_SCHEMA.market_capacity
                    + slot_index
                )

    public_known = [
        reserved.card
        for reserved in observation.self_public.reserved_cards
        if reserved.card is not None
    ]
    reserved_cards = (*public_known, *observation.self_private.blind_reserved_cards)
    for slot_index, card in enumerate(reserved_cards):
        if card.card_id == card_id:
            return SELF_RESERVED_START + slot_index
    raise AssertionError(f"card {card_id} is not a market or self-reserved entity")


def _noble_slot(observation: Observation, noble_id: str) -> int:
    for slot_index, noble in enumerate(observation.nobles_in_play):
        if noble.noble_id == noble_id:
            return NOBLE_START + slot_index
    raise AssertionError(f"noble {noble_id} is not in play")


def test_zero_initialized_head_is_additive(initial_state: GameState, catalog: Catalog) -> None:
    state = _main_state(initial_state, catalog, bank_has_gold=True)
    _, _, encoded = _encoded_decision(state, catalog)
    prepared = _prepared(encoded)
    model = ContextualPolicy(HIDDEN)

    assert model.cards.weight.shape == (3, HIDDEN) and model.cards.bias is None
    assert model.nobles.weight.shape == (1, HIDDEN) and model.nobles.bias is None
    assert model.gold.weight.shape == (3, HIDDEN) and model.gold.bias.shape == (3,)
    assert all(torch.count_nonzero(parameter) == 0 for parameter in model.parameters())

    scores = model(_masked_raw(prepared), _context_memory(), prepared)
    assert scores.shape == prepared.candidate_mask.shape
    torch.testing.assert_close(scores, torch.zeros_like(scores))


def test_card_scores_use_each_actions_context_token_and_blind_reserve_ignores_cards(
    initial_state: GameState, catalog: Catalog
) -> None:
    state = _main_state(initial_state, catalog, bank_has_gold=True)
    observation, actions, encoded = _encoded_decision(state, catalog)
    prepared = _prepared(encoded)
    raw = _masked_raw(prepared)
    memory = _context_memory()

    buy_action = next(action for action in actions if isinstance(action, BuyMarket))
    buy_reserved_action = next(action for action in actions if isinstance(action, BuyReserved))
    tier_two_ids = {card.card_id for card in observation.market.tier_two}
    reserve_action = next(
        action
        for action in actions
        if isinstance(action, ReserveMarket) and action.card_id in tier_two_ids
    )
    blind_action = ReserveDeck(Tier.ONE)
    assert blind_action in actions

    buy_slot = _card_slot(observation, buy_action.card_id)
    reserved_slot = _card_slot(observation, buy_reserved_action.card_id)
    reserve_slot = _card_slot(observation, reserve_action.card_id)

    model = ContextualPolicy(HIDDEN)
    with torch.no_grad():
        model.cards.weight.zero_()
        model.cards.weight[0, buy_slot] = 2.0
        model.cards.weight[1, reserved_slot] = 3.5
        model.cards.weight[2, reserve_slot] = 5.0
        model.cards.weight[:, 0] = 7.0
        model.cards.weight[0, reserved_slot] = 11.0
        model.cards.weight[1, buy_slot] = 13.0
        model.cards.weight[2, reserved_slot] = 17.0

    scores = model(raw, memory, prepared)[0]
    expected = torch.zeros(len(actions))
    for action, value in (
        (buy_action, 2.0),
        (buy_reserved_action, 3.5),
        (reserve_action, 5.0),
    ):
        expected[actions.index(action)] = value
    torch.testing.assert_close(scores, expected, atol=1e-6, rtol=0)

    blind_index = actions.index(blind_action)
    assert torch.count_nonzero(raw[0, blind_index, TARGET_CARD_SLICE]) == 0


def test_gold_gain_only_applies_to_reserve_when_bank_has_gold(
    initial_state: GameState, catalog: Catalog
) -> None:
    with_gold = _main_state(initial_state, catalog, bank_has_gold=True)
    without_gold = _main_state(initial_state, catalog, bank_has_gold=False)
    _, with_gold_actions, with_gold_encoded = _encoded_decision(with_gold, catalog)
    _, without_gold_actions, without_gold_encoded = _encoded_decision(without_gold, catalog)
    assert with_gold_actions == without_gold_actions

    prepared = _prepared(with_gold_encoded, without_gold_encoded)
    raw = _masked_raw(prepared)
    memory = torch.zeros(2, CONTEXT_SLOTS, HIDDEN)
    memory[..., 0] = 1.0

    bank_gold_index = GLOBAL_FEATURE_NAMES.index("bank_gold_scaled")
    assert prepared.global_features[0, bank_gold_index] > 0
    assert prepared.global_features[1, bank_gold_index] == 0

    model = ContextualPolicy(HIDDEN)
    with torch.no_grad():
        model.gold.weight.zero_()
        model.gold.bias.zero_()
        model.gold.weight[0, 0] = 1.0

    scores = model(raw, memory, prepared)
    expected = torch.zeros(2, len(with_gold_actions))
    reserve_mask = torch.tensor(
        [
            isinstance(action, (ReserveMarket, ReserveDeck))
            for action in with_gold_actions
        ]
    )
    expected[0, reserve_mask] = 1.0
    torch.testing.assert_close(scores, expected, atol=1e-6, rtol=0)


def test_noble_scores_use_the_selected_noble_context_token(
    initial_state: GameState, catalog: Catalog
) -> None:
    state = _noble_state(initial_state, catalog)
    observation, actions, encoded = _encoded_decision(state, catalog)
    assert observation.phase is DecisionPhase.CHOOSE_NOBLE
    assert len(actions) >= 2 and all(isinstance(action, ClaimNoble) for action in actions)

    prepared = _prepared(encoded)
    raw = _masked_raw(prepared)
    memory = _context_memory()
    candidate_slots = {_noble_slot(observation, action.noble_id) for action in actions}
    chosen_slots = [_noble_slot(observation, action.noble_id) for action in actions[:2]]
    weights = {chosen_slots[0]: 2.5, chosen_slots[1]: 4.0}
    for poison_slot in (0, MARKET_START, *range(NOBLE_START, NOBLE_START + FEATURE_SCHEMA.noble_capacity)):
        if poison_slot not in candidate_slots:
            weights[poison_slot] = 9.0

    model = ContextualPolicy(HIDDEN)
    with torch.no_grad():
        model.nobles.weight.zero_()
        for slot, value in weights.items():
            model.nobles.weight[0, slot] = value

    scores = model(raw, memory, prepared)[0]
    expected = torch.tensor(
        [weights.get(_noble_slot(observation, action.noble_id), 0.0) for action in actions]
    )
    torch.testing.assert_close(scores, expected, atol=1e-6, rtol=0)


def test_structured_color_v2_end_to_end_grad_and_bf16_inference(
    initial_state: GameState, catalog: Catalog
) -> None:
    from splendor.actor_critic import build_actor_critic

    main_state = _main_state(initial_state, catalog, bank_has_gold=True)
    noble_state = _noble_state(initial_state, catalog)
    _, _, main_encoded = _encoded_decision(main_state, catalog)
    _, _, noble_encoded = _encoded_decision(noble_state, catalog)
    prepared = _prepared(main_encoded, noble_encoded)

    base_cfg = {
        "architecture": "entity_attention_v2",
        "hidden": 32,
        "heads": 4,
        "layers": 2,
        "ffn_hidden": 64,
        "dropout": 0.0,
        "market_relations": True,
        "color_tokens": True,
        "color_v2": True,
        "value_readout": "global_players_market",
    }
    torch.manual_seed(11)
    color_v2 = build_actor_critic(base_cfg)
    torch.manual_seed(11)
    scv2 = build_actor_critic(base_cfg | {"structured_policy": "contextual"})
    scv2.load_state_dict(color_v2.state_dict(), strict=False)

    logits_base, value_base = color_v2(prepared)
    logits_scv2, value_scv2 = scv2(prepared)
    torch.testing.assert_close(logits_scv2, logits_base, atol=0.0, rtol=0.0)
    torch.testing.assert_close(value_scv2, value_base, atol=0.0, rtol=0.0)

    loss = logits_scv2.masked_fill(~prepared.candidate_mask, 0.0).pow(2).mean() + value_scv2.pow(2).mean()
    loss.backward()
    assert any(
        p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
        for p in scv2.structured_policy.parameters()
    )

    scv2.eval()
    scv2.configure_inference(precision="bfloat16", fused_entity_ops=True)
    with torch.no_grad():
        bf16_logits, bf16_value = scv2(prepared)
    assert bf16_logits.dtype == torch.float32 and bf16_value.dtype == torch.float32
    assert torch.isfinite(bf16_logits[prepared.candidate_mask]).all()
    assert torch.isfinite(bf16_value).all()
