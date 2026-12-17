"""Optional zero-initialized structured residual policy scoring.

The module consumes the existing masked action rows and the entity-attention
memory.  It is deliberately additive: callers may add its output to the
attention actor logits without changing either input contract.

Memory layout follows ``EntityAttention``: index 0 is the global entity and the
final five entities are the gem-color tokens.  A value token may be inserted
immediately before those color tokens. ContextualPolicy also reads the market,
own reserve and noble slots of the same memory.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from .features import (
    ACTION_FEATURE_NAMES,
    FEATURE_SCHEMA,
    GLOBAL_FEATURE_NAMES,
    MAIN_ACTION_TYPE_NAMES,
    CARD_FEATURE_NAMES,
    NOBLE_FEATURE_NAMES,
)
from .model import GEM_COLORS, TOKEN_COLORS


def _action_span(prefix: str, names: tuple[str, ...]) -> slice:
    expected = tuple(f"{prefix}{name}" for name in names)
    start = ACTION_FEATURE_NAMES.index(expected[0])
    stop = start + len(expected)
    if ACTION_FEATURE_NAMES[start:stop] != expected:
        raise AssertionError(f"non-contiguous action feature span: {expected}")
    return slice(start, stop)


_ACTION_TYPE_SPAN = _action_span("type_", MAIN_ACTION_TYPE_NAMES)
_ACTION_TAKE_SPAN = _action_span(
    "take_", tuple(f"{color.value}_scaled" for color in TOKEN_COLORS)
)
_ACTION_PAYMENT_SPAN = _action_span(
    "payment_", tuple(f"{color.value}_scaled" for color in TOKEN_COLORS)
)
_ACTION_RETURN_SPAN = _action_span(
    "return_", tuple(f"{color.value}_scaled" for color in TOKEN_COLORS)
)
_ACTION_CARD_SPAN = _action_span("target_card.", CARD_FEATURE_NAMES)
_ACTION_NOBLE_SPAN = _action_span("target_noble.", NOBLE_FEATURE_NAMES)

_DECK = ACTION_FEATURE_NAMES.index("type_reserve_deck")
_TIERS = _action_span("tier_", ("1", "2", "3"))
_POINTS = CARD_FEATURE_NAMES.index("points_scaled")
_GAP = CARD_FEATURE_NAMES.index("gold_uncovered_deficit_scaled")


class StructuredPolicy(nn.Module):
    """State-dependent additive scores on the existing legal action list.

    Every term has just one learnable factor. A zero initial score therefore
    preserves the old policy without cutting off gradients to the new head.
    """

    def __init__(self, hidden: int) -> None:
        super().__init__()
        # A category bias is identifiable only on the main-action softmax.
        self.family = nn.Linear(hidden, len(MAIN_ACTION_TYPE_NAMES))
        self.deck = nn.Linear(hidden, 3, bias=False)
        self.gold = nn.Linear(hidden, 2)
        self.colors = nn.Linear(hidden, 3, bias=False)
        self.card_match = nn.Linear(hidden, len(CARD_FEATURE_NAMES), bias=False)
        self.card_intrinsic = nn.Parameter(torch.zeros(2))
        self.noble_match = nn.Linear(hidden, len(NOBLE_FEATURE_NAMES), bias=False)
        for parameter in self.parameters():
            nn.init.zeros_(parameter)

    def forward(self, raw: Tensor, memory: Tensor) -> Tensor:
        query = memory[:, 0]
        colors = memory[:, -len(GEM_COLORS):]
        family = torch.einsum("bka,ba->bk", raw[..., _ACTION_TYPE_SPAN], self.family(query))
        # ReserveDeck has a tier but no target_card. Never treat its hidden card
        # as known, nor apply the deck score to a purchase from one's reserve.
        deck = raw[..., _DECK] * torch.einsum("bkt,bt->bk", raw[..., _TIERS], self.deck(query))
        take, pay, give_back = self.colors(colors).unbind(-1)
        payment, returned = raw[..., _ACTION_PAYMENT_SPAN], raw[..., _ACTION_RETURN_SPAN]
        resources = (
            torch.einsum("bkc,bc->bk", raw[..., _ACTION_TAKE_SPAN][..., :5], take)
            + torch.einsum("bkc,bc->bk", payment[..., :5], pay)
            + torch.einsum("bkc,bc->bk", returned[..., :5], give_back)
        )
        spend_gold, return_gold = self.gold(query).unbind(-1)
        resources = resources + payment[..., 5] * spend_gold[:, None] + returned[..., 5] * return_gold[:, None]

        cards = raw[..., _ACTION_CARD_SPAN]
        card_score = (torch.einsum("bkd,bd->bk", cards, self.card_match(query))
                      + cards[..., _POINTS] * self.card_intrinsic[0]
                      + cards[..., _GAP] * self.card_intrinsic[1])
        noble_score = torch.einsum("bkd,bd->bk", raw[..., _ACTION_NOBLE_SPAN], self.noble_match(query))
        return family + deck + resources + card_score + noble_score


_MARKET = ACTION_FEATURE_NAMES.index("type_reserve_market")
_BUY = ACTION_FEATURE_NAMES.index("type_buy_market")
_OWN = ACTION_FEATURE_NAMES.index("type_buy_reserved")
_CLAIM = ACTION_FEATURE_NAMES.index("type_claim_noble")
_PAIR = ACTION_FEATURE_NAMES.index("type_take_pair")
_DISTINCT = ACTION_FEATURE_NAMES.index("type_take_distinct")
_BANK_GOLD = GLOBAL_FEATURE_NAMES.index("bank_gold_scaled")
_MARKET_START = 3  # global, self, opponent
_OWN_START = _MARKET_START + 3 * FEATURE_SCHEMA.market_capacity
_OWN_END = _OWN_START + FEATURE_SCHEMA.reserved_capacity
_NOBLE_START = _OWN_END + FEATURE_SCHEMA.reserved_capacity


def _target_scores(targets: Tensor, rows: Tensor, valid: Tensor, scores: Tensor) -> Tensor:
    """Map row scores to candidate order within one entity role.

    State and action rows use the same feature encoder. Identical visible rows
    have no distinct ID in this schema, so average their scores symmetrically.
    """
    matches = (targets[:, :, None, :] == rows[:, None, :, :]).all(-1) & valid[:, None, :]
    weights = matches.to(scores.dtype)
    return torch.bmm(weights, scores) / weights.sum(-1, keepdim=True).clamp_min(1)


class ContextualPolicy(nn.Module):
    """Zero-initialized action-specific readouts of contextual entity tokens."""

    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.family = nn.Linear(hidden, len(MAIN_ACTION_TYPE_NAMES))
        self.deck = nn.Linear(hidden, 3, bias=False)
        self.cards = nn.Linear(hidden, 3, bias=False)  # buy market, buy own, reserve market
        self.nobles = nn.Linear(hidden, 1, bias=False)
        self.gold = nn.Linear(hidden, 3)  # gain, spend, return
        self.colors = nn.Linear(hidden, 4, bias=False)  # distinct, pair, spend, return
        pairs = torch.triu_indices(len(GEM_COLORS), len(GEM_COLORS), offset=1)
        self.register_buffer("pairs", pairs, persistent=False)
        self.combinations = nn.Linear(hidden, pairs.shape[1], bias=False)
        for parameter in self.parameters():
            nn.init.zeros_(parameter)

    def forward(self, raw: Tensor, memory: Tensor, prepared) -> Tensor:
        query = memory[:, 0]
        family = torch.einsum("bka,ba->bk", raw[..., _ACTION_TYPE_SPAN], self.family(query))
        deck = raw[..., _DECK] * torch.einsum("bkt,bt->bk", raw[..., _TIERS], self.deck(query))

        card_scores = self.cards(memory[:, _MARKET_START:_OWN_END])
        market = torch.cat((prepared.market_t1, prepared.market_t2, prepared.market_t3), dim=1)
        valid = torch.cat((prepared.market_t1_mask, prepared.market_t2_mask, prepared.market_t3_mask), dim=1)
        target = raw[..., _ACTION_CARD_SPAN]
        market_scores = _target_scores(target, market, valid, card_scores[:, :market.shape[1]])
        own_scores = _target_scores(target, prepared.self_reserved, prepared.self_reserved_mask,
                                    card_scores[:, market.shape[1]:])
        # Pay also carries target_card, but has no purchase/reservation effect.
        cards = (raw[..., _BUY] * market_scores[..., 0] + raw[..., _OWN] * own_scores[..., 1]
                 + raw[..., _MARKET] * market_scores[..., 2])
        noble_tokens = memory[:, _NOBLE_START:_NOBLE_START + FEATURE_SCHEMA.noble_capacity]
        nobles = _target_scores(raw[..., _ACTION_NOBLE_SPAN], prepared.nobles, prepared.nobles_mask,
                                self.nobles(noble_tokens)).squeeze(-1)

        distinct, pair, spend, give_back = self.colors(memory[:, -len(GEM_COLORS):]).unbind(-1)
        take = raw[..., _ACTION_TAKE_SPAN][..., :5]
        payment, returned = raw[..., _ACTION_PAYMENT_SPAN], raw[..., _ACTION_RETURN_SPAN]
        # Score each unordered pair present in a multi-color take exactly once.
        present = take > 0
        both = present[..., self.pairs[0]] & present[..., self.pairs[1]]
        combinations = torch.einsum("bkp,bp->bk", both.to(query.dtype), self.combinations(query))
        resources = (
            raw[..., _DISTINCT] * (torch.einsum("bkc,bc->bk", take, distinct) + combinations)
            + raw[..., _PAIR] * torch.einsum("bkc,bc->bk", take, pair)
            + torch.einsum("bkc,bc->bk", payment[..., :5], spend)
            + torch.einsum("bkc,bc->bk", returned[..., :5], give_back)
        )
        # Gold is an automatic effect of either reservation, absent from take_*.
        gain, spend_gold, return_gold = self.gold(query).unbind(-1)
        available = prepared.global_features[:, _BANK_GOLD] > 0
        gold = ((raw[..., _MARKET] + raw[..., _DECK]) * (gain * available)[:, None]
                + payment[..., 5] * spend_gold[:, None] + returned[..., 5] * return_gold[:, None])
        return family + deck + cards + raw[..., _CLAIM] * nobles + resources + gold
