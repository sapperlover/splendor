"""Role-aware set attention over the unchanged observation/action schema."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .actor_critic import ActorCritic, TorchDecisionBatch, TorchStateBatch
from .features import (CARD_FEATURE_NAMES, FEATURE_SCHEMA, FEATURE_SCHEMA_VERSION,
                       GLOBAL_FEATURE_NAMES, SCALES)


MARKET_RELATION_FEATURE_NAMES = (
    *(f"opponent_ordinary_deficit_{color}_scaled" for color in ("white", "blue", "green", "red", "black")),
    "opponent_gold_uncovered_deficit_scaled", "self_can_afford", "opponent_can_afford",
)
_CARD_COST = CARD_FEATURE_NAMES.index("cost_white_scaled")
_CARD_GOLD = CARD_FEATURE_NAMES.index("gold_uncovered_deficit_scaled")
_CARD_MARKET_SOURCE = CARD_FEATURE_NAMES.index("source_market")


def market_purchase_relations(
    cards: Tensor, mask: Tensor, opponent: Tensor, token_scales: Tensor | None = None,
    gold_scale: Tensor | None = None,
) -> Tensor:
    """Eight current-actor-relative signals for market and public reserved cards.

    Existing card features already contain self deficits and post-gold gap. Totals
    and self/opponent differences are not stacked again. Affordability ignores
    the current decision phase: it tests resources, not legal-action membership.
    """
    known = mask & (cards[..., 1] > 0.5)
    cards = torch.where(known.unsqueeze(-1), cards, 0)
    # Recover public integer counts before thresholding: normalized float32
    # arithmetic can otherwise turn exact affordability into a tiny positive gap.
    costs = (cards[..., _CARD_COST:_CARD_COST + 5] * SCALES.card_cost).round()
    if token_scales is None:
        token_scales = opponent.new_tensor(SCALES.token_by_color[:5])
    if gold_scale is None:
        gold_scale = opponent.new_tensor(SCALES.token_by_color[5])
    tokens = (opponent[:, :5] * token_scales).round()
    bonuses = (opponent[:, 6:11] * SCALES.player_bonus).round()
    gold = (opponent[:, 5] * gold_scale).round()
    deficit = (costs - bonuses[:, None, :] - tokens[:, None, :]).clamp_min(0)
    uncovered = (deficit.sum(-1) - gold[:, None]).clamp_min(0)
    relations = torch.cat((deficit / SCALES.card_cost,
                           (uncovered / SCALES.purchase_gap_total).unsqueeze(-1),
                           (cards[..., _CARD_GOLD] == 0).to(cards.dtype).unsqueeze(-1),
                           (uncovered == 0).to(cards.dtype).unsqueeze(-1)), dim=-1)
    return torch.where(known.unsqueeze(-1), relations, 0)


@dataclass(frozen=True, slots=True)
class EntityAttentionConfig:
    architecture: str = "entity_attention_v1"
    feature_schema_version: str = FEATURE_SCHEMA_VERSION
    hidden: int = 128
    heads: int = 4
    layers: int = 2
    ffn_hidden: int = 512
    dropout: float = 0.0
    market_relations: bool = False
    value_readout: str = "global"

    def __post_init__(self) -> None:
        if self.architecture != "entity_attention_v1":
            raise ValueError("EntityAttentionConfig requires entity_attention_v1")
        if self.feature_schema_version != FEATURE_SCHEMA_VERSION:
            raise ValueError("model feature schema mismatch")
        for name in ("hidden", "heads", "layers", "ffn_hidden"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"entity_attention_v1 {name} must be a positive integer")
        if self.hidden % self.heads:
            raise ValueError("entity_attention_v1 hidden must be divisible by heads")
        if type(self.market_relations) is not bool:
            raise ValueError("market_relations must be boolean")
        if self.value_readout not in ("global", "global_players_market"):
            raise ValueError("invalid value_readout")
        if self.dropout != 0:
            raise ValueError("entity_attention_v1 requires dropout0")


class EntityAttentionLayer(nn.Module):
    def __init__(self, hidden: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.query = nn.Linear(hidden, hidden)
        self.key = nn.Linear(hidden, hidden)
        self.value = nn.Linear(hidden, hidden)
        self.output = nn.Linear(hidden, hidden)

    def forward(self, query: Tensor, memory: Tensor, valid: Tensor) -> Tensor:
        def split(x: Tensor) -> Tensor:
            return x.reshape(x.shape[0], x.shape[1], self.heads, -1).transpose(1, 2)
        attended = F.scaled_dot_product_attention(
            split(self.query(query)), split(self.key(memory)), split(self.value(memory)),
            attn_mask=valid[:, None, None, :], dropout_p=0.0,
        )
        joined = attended.transpose(1, 2).reshape(query.shape[0], query.shape[1], -1)
        return self.output(joined)


class EntityBlock(nn.Module):
    def __init__(self, config: EntityAttentionConfig) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(config.hidden)
        self.attention = EntityAttentionLayer(config.hidden, config.heads)
        self.ffn_norm = nn.LayerNorm(config.hidden)
        self.ffn = nn.Sequential(
            nn.Linear(config.hidden, config.ffn_hidden), nn.GELU(), nn.Dropout(0.0),
            nn.Linear(config.ffn_hidden, config.hidden), nn.Dropout(0.0),
        )

    def forward(self, tokens: Tensor, valid: Tensor) -> Tensor:
        normalized = self.attention_norm(tokens)
        tokens = tokens + self.attention(normalized, normalized, valid)
        tokens = tokens + self.ffn(self.ffn_norm(tokens))
        return torch.where(valid.unsqueeze(-1), tokens, 0)


class GlobalValueHead(nn.Module):
    def __init__(self, hidden: int, outputs: int = 1) -> None:
        super().__init__()
        self.network = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden),
                                     nn.GELU(), nn.Linear(hidden, outputs))

    def forward(self, state: tuple[Tensor, Tensor]) -> Tensor:
        return self.network(state[0][:, 0])


class PlayersMarketValueHead(nn.Module):
    """Direct readout of global, self, opponent and masked mean market tokens."""
    def __init__(self, hidden: int, outputs: int = 1) -> None:
        super().__init__()
        self.network = nn.Sequential(nn.LayerNorm(4 * hidden), nn.Linear(4 * hidden, hidden),
                                     nn.GELU(), nn.Linear(hidden, outputs))

    def forward(self, state: tuple[Tensor, Tensor]) -> Tensor:
        entities, valid = state
        market_valid = valid[:, 3:15].unsqueeze(-1)
        market = torch.where(market_valid, entities[:, 3:15], 0).sum(1)
        market = market / market_valid.sum(1).clamp_min(1)
        return self.network(torch.cat((entities[:, 0], entities[:, 1], entities[:, 2], market), dim=-1))


def _value_head(hidden: int, readout: str, outputs: int = 1) -> nn.Module:
    return GlobalValueHead(hidden, outputs) if readout == "global" else PlayersMarketValueHead(hidden, outputs)


class EntityAttention(ActorCritic):
    """Same public model API, with one shared state encode and independent action queries."""
    def __init__(self, config: EntityAttentionConfig | None = None) -> None:
        nn.Module.__init__(self)
        self.config = config or EntityAttentionConfig()
        hidden = self.config.hidden
        # Player numeric blocks have identical ordering; every remaining global field
        # (including all public_purchased bits and phase/pending context) is retained.
        own = tuple(i for i, name in enumerate(GLOBAL_FEATURE_NAMES)
                    if name.startswith("self_") and name != "self_is_first_player")
        other = tuple(i for i, name in enumerate(GLOBAL_FEATURE_NAMES) if name.startswith("opponent_")
                      and name != "opponent_completed_turns_scaled")
        self.register_buffer("self_indices", torch.tensor(own, dtype=torch.long), persistent=False)
        self.register_buffer("opponent_indices", torch.tensor(other, dtype=torch.long), persistent=False)
        self.register_buffer("context_indices", torch.tensor(
            tuple(i for i in range(FEATURE_SCHEMA.global_dim) if i not in own + other),
            dtype=torch.long), persistent=False)
        assert len(own) == len(other) == 14
        self.context_encoder = nn.Linear(self.context_indices.numel(), hidden)
        self.player_encoder = nn.Linear(14, hidden)
        self.card_encoder = nn.Linear(FEATURE_SCHEMA.card_dim, hidden)
        self.noble_encoder = nn.Linear(FEATURE_SCHEMA.noble_dim, hidden)
        self.type_embedding = nn.Embedding(6, hidden)  # global/player/market/reserve/noble/pending
        self.owner_embedding = nn.Embedding(3, hidden)  # none/self/opponent
        self.tier_embedding = nn.Embedding(4, hidden)  # none/market T1/T2/T3
        self.blocks = nn.ModuleList(EntityBlock(self.config) for _ in range(self.config.layers))
        self.action_encoder = nn.Sequential(nn.Linear(FEATURE_SCHEMA.action_dim, hidden), nn.GELU())
        self.query_norm = nn.LayerNorm(hidden)
        self.memory_norm = nn.LayerNorm(hidden)
        self.cross_attention = EntityAttentionLayer(hidden, self.config.heads)
        self.actor = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))
        self.critic = _value_head(hidden, self.config.value_readout)
        if self.config.market_relations:
            self.market_relation_encoder = nn.Linear(len(MARKET_RELATION_FEATURE_NAMES), hidden, bias=False)
        self.register_buffer("market_token_scales", torch.tensor(
            SCALES.token_by_color[:5], dtype=torch.float32), persistent=False)
        self.register_buffer("market_gold_scale", torch.tensor(
            SCALES.token_by_color[5], dtype=torch.float32), persistent=False)
        role_specs = ((0, 0, 0), (1, 1, 0), (1, 2, 0), (2, 0, 1), (2, 0, 2),
                      (2, 0, 3), (3, 1, 0), (3, 2, 0), (4, 0, 0), (5, 1, 0))
        self.register_buffer("_role_types", torch.tensor(
            [kind for kind, _owner, _tier in role_specs], dtype=torch.long), persistent=False)
        self.register_buffer("_role_owners", torch.tensor(
            [owner for _kind, owner, _tier in role_specs], dtype=torch.long), persistent=False)
        self.register_buffer("_role_tiers", torch.tensor(
            [tier for _kind, _owner, tier in role_specs], dtype=torch.long), persistent=False)
        card_roles = tuple(
            role for role, width in enumerate((FEATURE_SCHEMA.market_capacity,) * 3
                                              + (FEATURE_SCHEMA.reserved_capacity,) * 2, 3)
            for _ in range(width)
        ) + (9,)
        self.register_buffer("_card_roles", torch.tensor(card_roles, dtype=torch.long), persistent=False)
        self.register_buffer("_base_valid", torch.ones(3, dtype=torch.bool), persistent=False)

    def _role_weights(self) -> Tensor:
        return (self.type_embedding.weight[self._role_types]
                + self.owner_embedding.weight[self._role_owners]
                + self.tier_embedding.weight[self._role_tiers])

    def shared_encoder_parameters(self):
        """State encoder only; exclude action queries and all prediction heads."""
        modules = (self.context_encoder, self.player_encoder, self.card_encoder, self.noble_encoder,
                   self.type_embedding, self.owner_embedding, self.tier_embedding, self.blocks)
        if self.config.market_relations:
            modules += (self.market_relation_encoder,)
        return tuple(parameter for module in modules for parameter in module.parameters())

    def encode_state(self, batch: TorchDecisionBatch | TorchStateBatch) -> tuple[Tensor, Tensor]:
        global_features = batch.global_features
        batch_size = global_features.shape[0]
        opponent_features = global_features[:, self.opponent_indices]
        players = self.player_encoder(torch.cat((
            global_features[:, self.self_indices], opponent_features), dim=0)).split(batch_size)
        roles = self._role_weights()
        base = torch.cat((
            self.context_encoder(global_features[:, self.context_indices]).unsqueeze(1),
            players[0].unsqueeze(1), players[1].unsqueeze(1)), dim=1) + roles[:3].unsqueeze(0)

        card_sets = (
            (batch.market_t1, batch.market_t1_mask),
            (batch.market_t2, batch.market_t2_mask),
            (batch.market_t3, batch.market_t3_mask),
            (batch.self_reserved, batch.self_reserved_mask),
            (batch.opponent_reserved, batch.opponent_reserved_mask),
            (batch.pending_card.unsqueeze(1), batch.pending_card_mask.unsqueeze(1)),
        )
        card_features = torch.cat(tuple(features for features, _mask in card_sets), dim=1)
        card_mask = torch.cat(tuple(mask for _features, mask in card_sets), dim=1)
        encoded_cards = (self.card_encoder(torch.where(card_mask.unsqueeze(-1), card_features, 0))
                         + roles[self._card_roles])
        if self.config.market_relations:
            # Public market reservations use the same relation projection.
            # Self-known deck reservations retain their original private
            # features, without this additional public-card channel.
            public_mask = card_mask[:, :-1] & (card_features[:, :-1, _CARD_MARKET_SOURCE] > 0.5)
            relations = market_purchase_relations(
                card_features[:, :-1], public_mask, opponent_features,
                self.market_token_scales, self.market_gold_scale)
            encoded_cards = torch.cat((
                encoded_cards[:, :-1] + self.market_relation_encoder(relations),
                encoded_cards[:, -1:]), dim=1)
        encoded_cards = torch.where(card_mask.unsqueeze(-1), encoded_cards, 0)

        noble_valid = batch.nobles_mask
        encoded_nobles = (self.noble_encoder(torch.where(noble_valid.unsqueeze(-1), batch.nobles, 0))
                          + roles[8])
        encoded_nobles = torch.where(noble_valid.unsqueeze(-1), encoded_nobles, 0)
        valid = torch.cat((self._base_valid.expand(batch_size, -1), card_mask[:, :-1], noble_valid, card_mask[:, -1:]), dim=1)
        entities = torch.cat((base, encoded_cards[:, :-1], encoded_nobles, encoded_cards[:, -1:]), dim=1)
        for block in self.blocks:
            entities = block(entities, valid)
        return entities, valid

    def _actor_logits(self, prepared: TorchDecisionBatch, state: tuple[Tensor, Tensor]) -> Tensor:
        raw = torch.where(prepared.candidate_mask.unsqueeze(-1), prepared.candidate_features, 0)
        query = self.action_encoder(raw)
        memory, valid = state
        query = query + self.cross_attention(self.query_norm(query), self.memory_norm(memory), valid)
        return self.actor(query).squeeze(-1)

    def build_actor_projection(self):
        raise ValueError("entity_attention_v1 requires actor_projection=false")


@dataclass(frozen=True, slots=True)
class EntityAttentionAuxConfig:
    architecture: str = "entity_attention_aux_v1"
    feature_schema_version: str = FEATURE_SCHEMA_VERSION
    hidden: int = 128
    heads: int = 4
    layers: int = 2
    ffn_hidden: int = 512
    dropout: float = 0.0
    market_relations: bool = False
    value_readout: str = "global"
    predict_score: bool = True

    def __post_init__(self):
        if self.architecture != "entity_attention_aux_v1":
            raise ValueError("invalid auxiliary attention architecture")
        if type(self.predict_score) is not bool:
            raise ValueError("predict_score must be boolean")
        EntityAttentionConfig(feature_schema_version=self.feature_schema_version,
                              hidden=self.hidden, heads=self.heads, layers=self.layers,
                              ffn_hidden=self.ffn_hidden, dropout=self.dropout,
                              market_relations=self.market_relations, value_readout=self.value_readout)


class EntityAttentionAux(EntityAttention):
    """Duration and optional score heads; search consumes policy and win/loss value."""

    def __init__(self, config: EntityAttentionAuxConfig | None = None):
        config = config or EntityAttentionAuxConfig()
        super().__init__(EntityAttentionConfig(feature_schema_version=config.feature_schema_version,
                                              hidden=config.hidden, heads=config.heads, layers=config.layers,
                                              ffn_hidden=config.ffn_hidden, dropout=config.dropout,
                                              market_relations=config.market_relations, value_readout=config.value_readout))
        self.config = config
        self.score_head = _value_head(config.hidden, config.value_readout)
        self.remaining_turns_head = _value_head(config.hidden, config.value_readout)
        if not config.predict_score:
            # Consume the legacy score-head initialization draws so the remaining
            # head starts identically in matched dual-head/turns-only experiments.
            del self.score_head

    def forward_with_auxiliary(self, batch):
        prepared = self._prepare(batch)
        state = self.encode_state(prepared)
        return (self._actor_logits(prepared, state), self.critic(state).squeeze(-1),
                self.score_head(state).squeeze(-1) if self.config.predict_score else None,
                F.softplus(self.remaining_turns_head(state).squeeze(-1)))


@dataclass(frozen=True, slots=True)
class EntityAttentionPolicyValueConfig:
    """Inference-only composition of two unchanged entity-attention models.

    Omitted branch configs keep the original default entity_attention_v1
    branches, so earlier composition checkpoints load unchanged.
    """

    architecture: str = "entity_attention_policy_value_v1"
    feature_schema_version: str = FEATURE_SCHEMA_VERSION
    policy_branch: dict | None = None
    value_branch: dict | None = None

    def __post_init__(self):
        if self.architecture != "entity_attention_policy_value_v1":
            raise ValueError("invalid policy/value composition architecture")
        if self.feature_schema_version != FEATURE_SCHEMA_VERSION:
            raise ValueError("model feature schema mismatch")
        for branch in (self.policy_branch, self.value_branch):
            if branch is not None and branch.get("architecture") not in _COMPOSABLE_ARCHITECTURES:
                raise ValueError("composition branches must be entity_attention_v1 or entity_attention_continuation_v1")


# Continuation models inherit EntityAttention inference unchanged; their
# auxiliary heads are carried in the weights but never evaluated here.
_COMPOSABLE_ARCHITECTURES = ("entity_attention_v1", "entity_attention_continuation_v1")


def _composition_branch(config):
    if config is None:
        return EntityAttention()
    from .actor_critic import build_actor_critic
    return build_actor_critic(config)


class _SelectValue(nn.Module):
    def forward(self, state):
        return state[1]


class EntityAttentionPolicyValue(ActorCritic):
    """Keep each frozen branch's encoder and return policy(A), value(B).

    Compiled search calls encode_state/_actor_logits/critic directly, so the
    opaque state also carries B's value output. This preserves the same routing
    for eager, compiled, policy-only and state-only search entry points.
    """

    def __init__(self, config: EntityAttentionPolicyValueConfig | None = None):
        nn.Module.__init__(self)
        self.config = config or EntityAttentionPolicyValueConfig()
        self.policy_model = _composition_branch(self.config.policy_branch)
        self.value_model = _composition_branch(self.config.value_branch)
        self.critic = _SelectValue()

    def encode_state(self, batch: TorchDecisionBatch | TorchStateBatch):
        return (self.policy_model.encode_state(batch),
                self.value_model.critic(self.value_model.encode_state(batch)))

    def _actor_logits(self, prepared: TorchDecisionBatch, state):
        return self.policy_model._actor_logits(prepared, state[0])

    def _policy_logits_prepared(self, prepared, *, projection=None):
        if projection is not None:
            raise ValueError("policy/value composition requires actor_projection=false")
        return self.policy_model._policy_logits_prepared(prepared)

    def build_actor_projection(self):
        raise ValueError("policy/value composition requires actor_projection=false")
