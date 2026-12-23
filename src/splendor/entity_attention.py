"""Role-aware set attention over the unchanged observation/action schema."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .actor_critic import ActorCritic, TorchDecisionBatch, TorchStateBatch
from .features import (ACTION_FEATURE_NAMES, CARD_FEATURE_NAMES, FEATURE_SCHEMA,
                       FEATURE_SCHEMA_VERSION, GLOBAL_FEATURE_NAMES,
                       NOBLE_FEATURE_NAMES, SCALES)
from .model import GEM_COLORS


MARKET_RELATION_FEATURE_NAMES = (
    *(f"opponent_ordinary_deficit_{color}_scaled" for color in ("white", "blue", "green", "red", "black")),
    "opponent_gold_uncovered_deficit_scaled", "self_can_afford", "opponent_can_afford",
)
_CARD_KNOWN = CARD_FEATURE_NAMES.index("known")
_CARD_COST = CARD_FEATURE_NAMES.index("cost_white_scaled")
_CARD_GOLD = CARD_FEATURE_NAMES.index("gold_uncovered_deficit_scaled")
_CARD_MARKET_SOURCE = CARD_FEATURE_NAMES.index("source_market")
_INFERENCE_DTYPES = {
    "float32": torch.float32,
    "fp32": torch.float32,
    "tf32": torch.float32,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
}


def _layer_norm_inference(norm: nn.LayerNorm, value: Tensor) -> Tensor:
    """Run the sensitive normalization in its parameter precision."""

    weight = norm.weight
    if weight is None or weight.dtype == value.dtype:
        return norm(value)
    return norm(value.to(weight.dtype)).to(value.dtype)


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
    color_tokens: bool = False

    def __post_init__(self) -> None:
        if self.architecture != "entity_attention_v1":
            raise ValueError("EntityAttentionConfig requires entity_attention_v1")
        self._validate()

    def _validate(self) -> None:
        if self.feature_schema_version != FEATURE_SCHEMA_VERSION:
            raise ValueError("model feature schema mismatch")
        for name in ("hidden", "heads", "layers", "ffn_hidden"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"entity_attention_v1 {name} must be a positive integer")
        if self.hidden % self.heads:
            raise ValueError("entity_attention_v1 hidden must be divisible by heads")
        if type(self.market_relations) is not bool:
            raise ValueError("market_relations must be boolean")
        if type(self.color_tokens) is not bool:
            raise ValueError("color_tokens must be boolean")
        if self.value_readout not in ("global", "global_players_market", "global_players_all") and not (
                self.architecture == "entity_attention_v2" and self.value_readout == "value_token"):
            raise ValueError("invalid value_readout")
        if self.value_readout == "global_players_all" and not self.color_tokens:
            raise ValueError("global_players_all requires color_tokens")
        if self.dropout != 0:
            raise ValueError("entity_attention_v1 requires dropout0")


@dataclass(frozen=True, slots=True)
class EntityAttentionV2Config(EntityAttentionConfig):
    """Opt-in features. The v1 dataclass and serialized identities stay unchanged."""
    architecture: str = "entity_attention_v2"
    color_v2: bool = False
    structured_policy: bool | str = False  # True keeps the original residual checkpoint layout.

    def __post_init__(self):
        if self.architecture != "entity_attention_v2":
            raise ValueError("expected entity_attention_v2")
        self._validate()
        if type(self.color_v2) is not bool:
            raise ValueError("color_v2 must be boolean")
        if type(self.structured_policy) is not bool and self.structured_policy != "contextual":
            raise ValueError("structured_policy must be boolean or 'contextual'")
        if (self.color_v2 or self.structured_policy) and not self.color_tokens:
            raise ValueError("color_v2 and structured_policy require color_tokens")


@dataclass(frozen=True, slots=True)
class ColorV3Config(EntityAttentionV2Config):
    """Separate config keeps serialized V2 checkpoints unchanged."""
    color_v3: bool = True

    def __post_init__(self):
        EntityAttentionV2Config.__post_init__(self)
        if self.color_v3 is not True or not self.color_v2 or self.structured_policy:
            raise ValueError("Color V3 requires color_v3=true, color_v2=true and no structured policy")


class EntityAttentionLayer(nn.Module):
    def __init__(self, hidden: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.query = nn.Linear(hidden, hidden)
        self.key = nn.Linear(hidden, hidden)
        self.value = nn.Linear(hidden, hidden)
        self.output = nn.Linear(hidden, hidden)
        self._fused_ops = False
        self._fused_qkv_weight: Tensor | None = None
        self._fused_qkv_bias: Tensor | None = None
        self._fused_kv_weight: Tensor | None = None
        self._fused_kv_bias: Tensor | None = None

    def configure_inference(self, *, fused_entity_ops: bool) -> None:
        self._fused_ops = fused_entity_ops
        if not fused_entity_ops:
            self._fused_qkv_weight = self._fused_qkv_bias = None
            self._fused_kv_weight = self._fused_kv_bias = None
            return
        # Plain tensors are deliberately not registered: historical checkpoints
        # keep their exact query/key/value keys and training state is untouched.
        self._fused_qkv_weight = torch.cat(
            (self.query.weight, self.key.weight, self.value.weight), dim=0).detach().contiguous()
        self._fused_qkv_bias = torch.cat(
            (self.query.bias, self.key.bias, self.value.bias), dim=0).detach().contiguous()
        self._fused_kv_weight = torch.cat(
            (self.key.weight, self.value.weight), dim=0).detach().contiguous()
        self._fused_kv_bias = torch.cat(
            (self.key.bias, self.value.bias), dim=0).detach().contiguous()

    def forward(self, query: Tensor, memory: Tensor, valid: Tensor, *,
                self_attention: bool = False) -> Tensor:
        def split(x: Tensor) -> Tensor:
            return x.reshape(x.shape[0], x.shape[1], self.heads, -1).transpose(1, 2)
        if self._fused_ops and self._fused_qkv_weight is not None:
            if self_attention:
                qkv = F.linear(query, self._fused_qkv_weight, self._fused_qkv_bias)
                query_projection, key_projection, value_projection = qkv.chunk(3, dim=-1)
            else:
                query_projection = F.linear(query, self.query.weight, self.query.bias)
                kv = F.linear(memory, self._fused_kv_weight, self._fused_kv_bias)
                key_projection, value_projection = kv.chunk(2, dim=-1)
        else:
            query_projection = self.query(query)
            key_projection = self.key(memory)
            value_projection = self.value(memory)
        attended = F.scaled_dot_product_attention(
            split(query_projection), split(key_projection), split(value_projection),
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
        self._fused_ops = False

    def configure_inference(self, *, fused_entity_ops: bool) -> None:
        self._fused_ops = fused_entity_ops
        self.attention.configure_inference(fused_entity_ops=fused_entity_ops)

    def _ffn_forward(self, tokens: Tensor) -> Tensor:
        if self._fused_ops:
            first, _gelu, _dropout, second, _final_dropout = self.ffn
            # Explicit GEMM -> GELU -> GEMM pattern lets Inductor choose a
            # fused epilogue; no hand-written fused kernel is claimed.
            return F.linear(F.gelu(F.linear(tokens, first.weight, first.bias)),
                            second.weight, second.bias)
        return self.ffn(tokens)

    def forward(self, tokens: Tensor, valid: Tensor) -> Tensor:
        normalized = _layer_norm_inference(self.attention_norm, tokens)
        tokens = tokens + self.attention(normalized, normalized, valid, self_attention=True)
        normalized = _layer_norm_inference(self.ffn_norm, tokens)
        tokens = tokens + self._ffn_forward(normalized)
        return torch.where(valid.unsqueeze(-1), tokens, 0)


class GlobalValueHead(nn.Module):
    def __init__(self, hidden: int, outputs: int = 1, *, index: int = 0) -> None:
        super().__init__()
        self.index = index
        self.network = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden),
                                     nn.GELU(), nn.Linear(hidden, outputs))

    def forward(self, state: tuple[Tensor, Tensor]) -> Tensor:
        entities, _valid = state
        return self.network(entities[:, self.index].float())


class PlayersMarketValueHead(nn.Module):
    """Direct readout of global, self, opponent and masked mean market tokens."""
    def __init__(self, hidden: int, outputs: int = 1) -> None:
        super().__init__()
        self.network = nn.Sequential(nn.LayerNorm(4 * hidden), nn.Linear(4 * hidden, hidden),
                                     nn.GELU(), nn.Linear(hidden, outputs))

    def forward(self, state: tuple[Tensor, Tensor]) -> Tensor:
        entities, valid = state
        entities = entities.float()
        market_valid = valid[:, 3:15].unsqueeze(-1)
        market = torch.where(market_valid, entities[:, 3:15], 0).sum(1)
        market = market / market_valid.sum(1).clamp_min(1)
        return self.network(torch.cat((entities[:, 0], entities[:, 1], entities[:, 2], market), dim=-1))


class AllEntitiesValueHead(nn.Module):
    """Read every semantic entity group, including the five color tokens."""

    def __init__(self, hidden: int, outputs: int = 1) -> None:
        super().__init__()
        self.network = nn.Sequential(nn.LayerNorm(8 * hidden), nn.Linear(8 * hidden, hidden),
                                     nn.GELU(), nn.Linear(hidden, outputs))

    @staticmethod
    def _masked_mean(values: Tensor, valid: Tensor) -> Tensor:
        mask = valid.unsqueeze(-1)
        return torch.where(mask, values, 0).sum(1) / mask.sum(1).clamp_min(1)

    def forward(self, state: tuple[Tensor, Tensor]) -> Tensor:
        entities, valid = state
        entities = entities.float()
        market = self._masked_mean(entities[:, 3:15], valid[:, 3:15])
        self_reserved = self._masked_mean(entities[:, 15:18], valid[:, 15:18])
        opponent_reserved = self._masked_mean(entities[:, 18:21], valid[:, 18:21])
        nobles = self._masked_mean(entities[:, 21:24], valid[:, 21:24])
        colors = entities[:, 25:30].mean(1)
        return self.network(torch.cat((
            entities[:, 0], entities[:, 1], entities[:, 2], market,
            self_reserved, opponent_reserved, nobles, colors), dim=-1))


def _value_head(hidden: int, readout: str, outputs: int = 1) -> nn.Module:
    if readout == "value_token":
        return GlobalValueHead(hidden, outputs, index=25)
    if readout == "global":
        return GlobalValueHead(hidden, outputs)
    if readout == "global_players_market":
        return PlayersMarketValueHead(hidden, outputs)
    return AllEntitiesValueHead(hidden, outputs)


class EntityAttention(ActorCritic):
    """Same public model API, with one shared state encode and independent action queries."""
    def __init__(self, config: EntityAttentionConfig | None = None, *, branch: str = "joint") -> None:
        nn.Module.__init__(self)
        self.config = config or EntityAttentionConfig()
        self._inference_dtype = torch.float32
        self._fused_entity_ops = False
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
        gem_names = tuple(color.value for color in GEM_COLORS)
        global_color_names = (
            "bank_{}_scaled", "self_token_{}_scaled", "self_bonus_{}_scaled",
            "opponent_token_{}_scaled", "opponent_bonus_{}_scaled",
        )
        self.register_buffer("_color_global_indices", torch.tensor(tuple(
            tuple(GLOBAL_FEATURE_NAMES.index(name.format(color)) for color in gem_names)
            for name in global_color_names), dtype=torch.long), persistent=False)
        self.register_buffer("_card_public_mask", torch.tensor(tuple(
            name in ("valid", "known") or name.startswith(("tier_", "source_"))
            for name in CARD_FEATURE_NAMES
        ), dtype=torch.bool), persistent=False)
        self.register_buffer("_card_market_color_indices", torch.tensor(tuple(
            tuple(CARD_FEATURE_NAMES.index(name.format(color)) for color in gem_names)
            for name in ("cost_{}_scaled", "bonus_{}", "ordinary_deficit_{}_scaled")
        ), dtype=torch.long), persistent=False)
        self.register_buffer("_card_self_color_indices", torch.tensor(tuple(
            tuple(CARD_FEATURE_NAMES.index(name.format(color)) for color in gem_names)
            for name in ("cost_{}_scaled", "bonus_{}")
        ), dtype=torch.long), persistent=False)
        self.register_buffer("_card_opponent_color_indices", torch.tensor(tuple(
            tuple(CARD_FEATURE_NAMES.index(f"cost_{color}_scaled") for color in gem_names)
            for _name in ("cost_{}_scaled",)
        ), dtype=torch.long), persistent=False)
        self.register_buffer("_card_cost_color_indices", torch.tensor(
            tuple(CARD_FEATURE_NAMES.index(f"cost_{color}_scaled") for color in gem_names),
            dtype=torch.long), persistent=False)
        self.register_buffer("_card_bonus_color_indices", torch.tensor(
            tuple(CARD_FEATURE_NAMES.index(f"bonus_{color}") for color in gem_names),
            dtype=torch.long), persistent=False)
        noble_color_names = ("requirement_{}_scaled", "self_gap_{}_scaled", "opponent_gap_{}_scaled")
        self.register_buffer("_noble_color_indices", torch.tensor(tuple(
            tuple(NOBLE_FEATURE_NAMES.index(name.format(color)) for color in gem_names)
            for name in noble_color_names), dtype=torch.long), persistent=False)
        self.register_buffer("_action_color_indices", torch.tensor(tuple(
            tuple(ACTION_FEATURE_NAMES.index(name.format(color)) for color in gem_names)
            for name in ("take_{}_scaled", "payment_{}_scaled", "return_{}_scaled")
        ), dtype=torch.long), persistent=False)
        self.color_v3 = isinstance(self.config, ColorV3Config)
        if self.color_v3:
            from .color_features import ActionColorEncoder, LocalColorEncoder
            context_names = tuple(n for i, n in enumerate(GLOBAL_FEATURE_NAMES) if i not in own + other)
            self.context_groups = LocalColorEncoder(context_names)
            self.player_groups = LocalColorEncoder(tuple(GLOBAL_FEATURE_NAMES[i] for i in own))
            resources = len(global_color_names)
            self.card_groups = LocalColorEncoder(CARD_FEATURE_NAMES, resources + int(self.config.market_relations))
            self.noble_groups = LocalColorEncoder(NOBLE_FEATURE_NAMES, resources)
        self.context_encoder = nn.Linear(
            self.context_groups.output_dim if self.color_v3 else self.context_indices.numel(), hidden)
        self.player_encoder = nn.Linear(self.player_groups.output_dim if self.color_v3 else 14, hidden)
        self.card_encoder = nn.Linear(self.card_groups.output_dim if self.color_v3 else FEATURE_SCHEMA.card_dim, hidden)
        self.noble_encoder = nn.Linear(self.noble_groups.output_dim if self.color_v3 else FEATURE_SCHEMA.noble_dim, hidden)
        self.type_embedding = nn.Embedding(6, hidden)  # global/player/market/reserve/noble/pending
        self.owner_embedding = nn.Embedding(3, hidden)  # none/self/opponent
        self.tier_embedding = nn.Embedding(4, hidden)  # none/market T1/T2/T3
        self.blocks = nn.ModuleList(EntityBlock(self.config) for _ in range(self.config.layers))
        if branch not in ("joint", "policy", "value"):
            raise ValueError("invalid entity attention branch")
        self.has_actor = branch != "value"
        self.has_critic = branch != "policy"
        if self.has_actor:
            action_dim = FEATURE_SCHEMA.action_dim
            if self.color_v3:
                self.action_groups = ActionColorEncoder(ACTION_FEATURE_NAMES, hidden)
                action_dim = self.action_groups.output_dim
            self.action_encoder = nn.Sequential(nn.Linear(action_dim, hidden), nn.GELU())
            self.query_norm = nn.LayerNorm(hidden)
            self.memory_norm = nn.LayerNorm(hidden)
            self.cross_attention = EntityAttentionLayer(hidden, self.config.heads)
            self.actor = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))
        if self.has_critic:
            self.critic = _value_head(hidden, self.config.value_readout)
        if self.config.market_relations:
            relation_dim = len(MARKET_RELATION_FEATURE_NAMES)
            if self.color_v3:
                # Per-color opponent deficits enter the local card encoder.
                relation_dim -= len(GEM_COLORS)
            self.market_relation_encoder = nn.Linear(relation_dim, hidden, bias=False)
        v2 = isinstance(self.config, EntityAttentionV2Config)
        self.color_features_v2 = None
        if v2 and self.config.color_v2:
            from .color_features import ColorFeaturesV2
            self.color_features_v2 = ColorFeaturesV2()
        if self.config.color_tokens:
            width = 14 + (self.color_features_v2.extra_dim if self.color_features_v2 is not None else 0)
            self.color_encoder = nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, hidden))
            self.color_input_norm = nn.LayerNorm(hidden)
            self.color_id_embedding = nn.Embedding(5, hidden)
            self.card_cost_color_proj = nn.Linear(hidden, hidden, bias=False)
            self.card_bonus_color_proj = nn.Linear(hidden, hidden, bias=False)
            self.noble_req_color_proj = nn.Linear(hidden, hidden, bias=False)
            if self.color_v3:
                nn.init.normal_(self.color_id_embedding.weight, std=0.02)
            elif self.has_actor:
                self.action_take_color_proj = nn.Linear(hidden, hidden, bias=False)
                self.action_payment_color_proj = nn.Linear(hidden, hidden, bias=False)
                self.action_return_color_proj = nn.Linear(hidden, hidden, bias=False)
        self.structured_policy = None
        if v2 and self.config.structured_policy and self.has_actor:
            from .structured_policy import ContextualPolicy, StructuredPolicy
            head = ContextualPolicy if self.config.structured_policy == "contextual" else StructuredPolicy
            self.structured_policy = head(hidden)
        self.value_token = None
        if self.config.value_readout == "value_token":
            self.value_token = nn.Parameter(torch.empty(1, 1, hidden))
            nn.init.normal_(self.value_token, std=hidden ** -0.5)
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

    def configure_inference(self, *, precision: str, fused_entity_ops: bool) -> None:
        """Select inference-only numeric precision and merged frozen operators."""

        try:
            dtype = _INFERENCE_DTYPES[precision]
        except KeyError as error:
            raise ValueError(f"unsupported entity attention precision: {precision}") from error
        if type(fused_entity_ops) is not bool:
            raise ValueError("fused_entity_ops must be bool")
        # The copied frozen model keeps half-precision GEMMs/attention while
        # the sensitive normalization and prediction heads stay FP32.
        self.to(dtype)
        for block in self.blocks:
            block.attention_norm.to(torch.float32)
            block.ffn_norm.to(torch.float32)
        if self.has_actor:
            self.query_norm.float()
            self.memory_norm.float()
            self.actor.float()
            self.cross_attention.configure_inference(fused_entity_ops=fused_entity_ops)
            if self.structured_policy is not None:
                self.structured_policy.float()
        if self.has_critic:
            self.critic.float()
        if self.config.color_tokens:
            self.color_input_norm.to(torch.float32)
        for name in ("score_head", "remaining_turns_head"):
            head = getattr(self, name, None)
            if isinstance(head, nn.Module):
                head.to(torch.float32)
        self.market_token_scales = self.market_token_scales.float()
        self.market_gold_scale = self.market_gold_scale.float()
        self._inference_dtype = dtype
        self._fused_entity_ops = fused_entity_ops
        for block in self.blocks:
            block.configure_inference(fused_entity_ops=fused_entity_ops)

    def shared_encoder_parameters(self):
        """State encoder only; exclude action queries and all prediction heads."""
        modules = (self.context_encoder, self.player_encoder, self.card_encoder, self.noble_encoder,
                   self.type_embedding, self.owner_embedding, self.tier_embedding, self.blocks)
        if self.config.market_relations:
            modules += (self.market_relation_encoder,)
        if self.config.color_tokens:
            modules += (self.color_encoder, self.color_input_norm, self.color_id_embedding,
                        self.card_cost_color_proj, self.card_bonus_color_proj,
                        self.noble_req_color_proj)
        if self.color_v3:
            modules += (self.context_groups, self.player_groups, self.card_groups, self.noble_groups)
        tokens = () if self.value_token is None else (self.value_token,)
        return tokens + tuple(parameter for module in modules for parameter in module.parameters())

    def encode_state(self, batch: TorchDecisionBatch | TorchStateBatch) -> tuple[Tensor, Tensor]:
        global_features = batch.global_features
        compute_dtype = self._inference_dtype
        compute_global = (global_features if global_features.dtype == compute_dtype
                          else global_features.to(compute_dtype))
        batch_size = global_features.shape[0]
        opponent_features = global_features[:, self.opponent_indices]
        roles = self._role_weights()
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
        card_input = (card_features if card_features.dtype == compute_dtype
                      else card_features.to(compute_dtype))
        noble_valid = batch.nobles_mask
        noble_input = (batch.nobles if batch.nobles.dtype == compute_dtype
                       else batch.nobles.to(compute_dtype))
        card_encoder_input = torch.where(card_mask.unsqueeze(-1), card_input, 0)
        if self.config.color_tokens:
            card_known = card_mask & (card_input[..., _CARD_KNOWN] > 0.5)
            card_encoder_input = torch.where(
                card_known.unsqueeze(-1) | self._card_public_mask, card_encoder_input, 0)
            market_slots = 3 * FEATURE_SCHEMA.market_capacity
            self_start = market_slots
            opponent_start = self_start + FEATURE_SCHEMA.reserved_capacity
            market_values = torch.where(
                card_known[:, :market_slots, None, None],
                card_input[:, :market_slots, :][..., self._card_market_color_indices], 0).sum(1)
            self_values = torch.where(
                card_known[:, self_start:opponent_start, None, None],
                card_input[:, self_start:opponent_start, :][..., self._card_self_color_indices], 0).sum(1)
            opponent_values = torch.where(
                card_known[:, opponent_start:-1, None, None],
                card_input[:, opponent_start:-1, :][..., self._card_opponent_color_indices], 0).sum(1)
            noble_values = torch.where(
                noble_valid[:, :, None, None],
                noble_input[..., self._noble_color_indices], 0).sum(1)
            resources = compute_global[:, self._color_global_indices].transpose(1, 2)
            color_features = torch.cat((
                resources,
                market_values.transpose(1, 2) / 12.0,
                self_values.transpose(1, 2) / 3.0,
                opponent_values.transpose(1, 2) / 3.0,
                noble_values.transpose(1, 2) / 3.0,
            ), dim=-1)
            if self.color_features_v2 is not None:
                extra = self.color_features_v2(card_input[:, :market_slots], card_known[:, :market_slots], compute_global)
                color_features = torch.cat((color_features, extra), dim=-1)
            color_init = self.color_encoder(color_features)
            color_init = color_init + self.color_id_embedding.weight.unsqueeze(0)
            color_init = _layer_norm_inference(self.color_input_norm, color_init)
        context = compute_global[:, self.context_indices].unsqueeze(1)
        player_inputs = torch.stack((compute_global[:, self.self_indices],
                                     compute_global[:, self.opponent_indices]), dim=1)
        noble_inputs = torch.where(noble_valid.unsqueeze(-1), noble_input, 0)
        if self.config.market_relations:
            # Public market reservations use the same relation projection.
            # Self-known deck reservations retain their original private
            # features, without this additional public-card channel.
            public_mask = card_mask[:, :-1] & (card_features[:, :-1, _CARD_MARKET_SOURCE] > 0.5)
            relations = market_purchase_relations(
                card_features[:, :-1], public_mask, opponent_features,
                self.market_token_scales, self.market_gold_scale)
            if relations.dtype != compute_dtype:
                relations = relations.to(compute_dtype)
        if self.color_v3:
            opponent_deficit = None
            if self.config.market_relations:
                # The pending card is outside the public-market relation rows.
                opponent_deficit = F.pad(relations[..., :len(GEM_COLORS)], (0, 0, 0, 1))
                relations = relations[..., len(GEM_COLORS):]
            context = self.context_groups(context)
            player_inputs = self.player_groups(player_inputs)
            card_encoder_input = self.card_groups(card_encoder_input, resources, opponent_deficit)
            noble_inputs = self.noble_groups(noble_inputs, resources)
        base = torch.cat((self.context_encoder(context), self.player_encoder(player_inputs)), dim=1)
        base = base + roles[:3].unsqueeze(0)
        encoded_cards = self.card_encoder(card_encoder_input) + roles[self._card_roles]
        if self.config.color_tokens:
            card_costs_5 = torch.where(
                card_known.unsqueeze(-1), card_input[..., self._card_cost_color_indices], 0)
            card_bonus_5 = torch.where(
                card_known.unsqueeze(-1), card_input[..., self._card_bonus_color_indices], 0)
            encoded_cards = (
                encoded_cards
                + torch.einsum("bnc,bch->bnh", card_costs_5, self.card_cost_color_proj(color_init))
                + torch.einsum("bnc,bch->bnh", card_bonus_5, self.card_bonus_color_proj(color_init)))
        if self.config.market_relations:
            encoded_cards = torch.cat((
                encoded_cards[:, :-1] + self.market_relation_encoder(relations),
                encoded_cards[:, -1:]), dim=1)
        encoded_cards = torch.where(card_mask.unsqueeze(-1), encoded_cards, 0)

        encoded_nobles = self.noble_encoder(noble_inputs) + roles[8]
        if self.config.color_tokens:
            noble_req_5 = torch.where(
                noble_valid.unsqueeze(-1), noble_input[..., self._noble_color_indices[0]], 0)
            encoded_nobles = encoded_nobles + self.noble_req_color_proj(
                torch.einsum("bnc,bch->bnh", noble_req_5, color_init))
        encoded_nobles = torch.where(noble_valid.unsqueeze(-1), encoded_nobles, 0)
        valid = torch.cat((self._base_valid.expand(batch_size, -1), card_mask[:, :-1], noble_valid, card_mask[:, -1:]), dim=1)
        entities = torch.cat((base, encoded_cards[:, :-1], encoded_nobles, encoded_cards[:, -1:]), dim=1)
        if self.value_token is not None:
            # Preserve the 25 original slots and keep colors at the tail.
            entities = torch.cat((entities, self.value_token.expand(batch_size, -1, -1)), dim=1)
            valid = torch.cat((valid, valid.new_ones((batch_size, 1))), dim=1)
        if self.config.color_tokens:
            entities = torch.cat((entities, color_init), dim=1)
            valid = torch.cat((valid, valid.new_ones(
                (batch_size, len(GEM_COLORS)), dtype=torch.bool)), dim=1)
        for block in self.blocks:
            entities = block(entities, valid)
        return entities, valid

    def _actor_logits(self, prepared: TorchDecisionBatch, state: tuple[Tensor, Tensor]) -> Tensor:
        masked = torch.where(prepared.candidate_mask.unsqueeze(-1), prepared.candidate_features, 0)
        raw = masked.to(self._inference_dtype)
        memory, valid = state
        normalized_memory = _layer_norm_inference(self.memory_norm, memory)
        action_inputs = raw
        if self.color_v3:
            action_inputs = self.action_groups(raw, normalized_memory[:, -len(GEM_COLORS):])
        query = self.action_encoder(action_inputs)
        if self.config.color_tokens and not self.color_v3:
            color_out = memory[:, -len(GEM_COLORS):]
            take_5 = raw[..., self._action_color_indices[0]]
            pay_5 = raw[..., self._action_color_indices[1]]
            ret_5 = raw[..., self._action_color_indices[2]]
            # Bias-free projections commute with the weighted sum across colors.
            query = (
                query
                + torch.einsum("bkc,bch->bkh", take_5, self.action_take_color_proj(color_out))
                + torch.einsum("bkc,bch->bkh", pay_5, self.action_payment_color_proj(color_out))
                + torch.einsum("bkc,bch->bkh", ret_5, self.action_return_color_proj(color_out)))
        query = query + self.cross_attention(
            _layer_norm_inference(self.query_norm, query),
            normalized_memory, valid)
        logits = self.actor(query.float()).squeeze(-1).float()
        if self.structured_policy is not None:
            if self.config.structured_policy == "contextual":
                # Match original rows before any reduced-precision inference cast.
                logits = logits + self.structured_policy(masked, memory.float(), prepared)
            else:
                logits = logits + self.structured_policy(raw.float(), memory.float())
        return logits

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
    color_tokens: bool = False

    def __post_init__(self):
        if self.architecture != "entity_attention_aux_v1":
            raise ValueError("invalid auxiliary attention architecture")
        if type(self.predict_score) is not bool:
            raise ValueError("predict_score must be boolean")
        EntityAttentionConfig(feature_schema_version=self.feature_schema_version,
                              hidden=self.hidden, heads=self.heads, layers=self.layers,
                              ffn_hidden=self.ffn_hidden, dropout=self.dropout,
                              market_relations=self.market_relations, color_tokens=self.color_tokens,
                              value_readout=self.value_readout)


class EntityAttentionAux(EntityAttention):
    """Duration and optional score heads; search consumes policy and win/loss value."""

    def __init__(self, config: EntityAttentionAuxConfig | None = None):
        config = config or EntityAttentionAuxConfig()
        super().__init__(EntityAttentionConfig(feature_schema_version=config.feature_schema_version,
                                              hidden=config.hidden, heads=config.heads, layers=config.layers,
                                              ffn_hidden=config.ffn_hidden, dropout=config.dropout,
                                              market_relations=config.market_relations,
                                              color_tokens=config.color_tokens,
                                              value_readout=config.value_readout))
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

    def _value_prepared(self, prepared):
        return self.value_model._value_prepared(prepared)

    def configure_inference(self, *, precision: str, fused_entity_ops: bool) -> None:
        for branch in (self.policy_model, self.value_model):
            configure = getattr(branch, "configure_inference", None)
            if not callable(configure):
                raise ValueError(
                    "precision and fused_entity_ops require entity attention branches")
            configure(precision=precision, fused_entity_ops=fused_entity_ops)

    def _policy_logits_prepared(self, prepared, *, projection=None):
        if projection is not None:
            raise ValueError("policy/value composition requires actor_projection=false")
        return self.policy_model._policy_logits_prepared(prepared)

    def build_actor_projection(self):
        raise ValueError("policy/value composition requires actor_projection=false")


@dataclass(frozen=True, slots=True, kw_only=True)
class EntityAttentionDualConfig:
    policy_branch: dict
    value_branch: dict
    architecture: str = "entity_attention_dual_v1"
    feature_schema_version: str = FEATURE_SCHEMA_VERSION

    def __post_init__(self):
        from .actor_critic import model_config_from_dict
        if self.architecture != "entity_attention_dual_v1" or self.feature_schema_version != FEATURE_SCHEMA_VERSION:
            raise ValueError("invalid dual model architecture or schema")
        for branch in (self.policy_branch, self.value_branch):
            if branch.get("architecture") not in ("entity_attention_v1", "entity_attention_v2"):
                raise ValueError("dual branches require scalar entity attention")
            model_config_from_dict(branch)
        if self.value_branch.get("structured_policy"):
            raise ValueError("structured_policy belongs on the policy branch only")


class EntityAttentionDual(EntityAttentionPolicyValue):
    """Trainable disjoint towers with the same search ABI as frozen composition."""

    def __init__(self, config: EntityAttentionDualConfig):
        from .actor_critic import model_config_from_dict
        nn.Module.__init__(self)
        self.config = config
        self.policy_model = EntityAttention(model_config_from_dict(config.policy_branch), branch="policy")
        self.value_model = EntityAttention(model_config_from_dict(config.value_branch), branch="value")
        self.critic = _SelectValue()
