"""Relabel model inputs and color identities together, without changing the catalog."""
from dataclasses import replace

import numpy as np
import torch

from splendor.actor_critic import build_actor_critic
from splendor.engine import GameEngine
from splendor.features import (
    ACTION_FEATURE_NAMES, CARD_FEATURE_NAMES, GLOBAL_FEATURE_NAMES, NOBLE_FEATURE_NAMES,
    collate_encoded_decisions, encode_decision,
)
from splendor.model import GEM_COLORS


def test_color_v3_consistent_color_relabeling():
    batch = collate_encoded_decisions([encode_decision(GameEngine.new(i).decision()) for i in (1, 2)])
    colors = [c.value for c in GEM_COLORS]
    order = [2, 0, 4, 1, 3]
    fields = {
        "global_features": GLOBAL_FEATURE_NAMES,
        "nobles": NOBLE_FEATURE_NAMES,
        "candidate_features": ACTION_FEATURE_NAMES,
        **dict.fromkeys(("market_t1", "market_t2", "market_t3", "self_reserved",
                         "opponent_reserved", "pending_card"), CARD_FEATURE_NAMES),
    }
    rng = np.random.default_rng(42)
    original, relabeled = {}, {}
    for field, names in fields.items():
        data = getattr(batch, field).copy()
        indices = list(range(len(names)))
        # Exercise even normally empty columns, e.g. payment and target noble.
        for i, name in enumerate(names):
            for j, color in enumerate(colors):
                if color in name.split("_"):
                    indices[i] = names.index(name.replace(color, colors[order[j]]))
                    data[..., i] = rng.random(data.shape[:-1])
            if "gold" in name:
                data[..., i] = 0.2
        original[field] = data
        relabeled[field] = data[..., indices]

    torch.manual_seed(17)
    model = build_actor_critic(dict(
        architecture="entity_attention_v2", hidden=16, ffn_hidden=32, layers=1, heads=2,
        market_relations=True, color_tokens=True, color_v2=True, color_v3=True,
        value_readout="global_players_market",
    )).eval().requires_grad_(False)
    before = model(replace(batch, **original))
    identities = model.color_id_embedding.weight
    identities.copy_(identities[order])
    after = model(replace(batch, **relabeled))
    torch.testing.assert_close(before, after, rtol=1e-4, atol=1e-5)


def test_v3_local_features_ignore_identity_and_actions_use_normalized_memory():
    torch.manual_seed(19)
    batch = collate_encoded_decisions([encode_decision(GameEngine.new(7).decision())])
    model = build_actor_critic(dict(
        architecture="entity_attention_v2", hidden=32, ffn_hidden=64, layers=1, heads=2,
        market_relations=True, color_tokens=True, color_v2=True, color_v3=True,
    )).eval().requires_grad_(False)
    local, memory, action = [], [], []
    for encoder in (model.context_groups, model.player_groups, model.card_groups, model.noble_groups):
        encoder.register_forward_hook(lambda m, args, output: local.append(output.clone()))
    model.memory_norm.register_forward_hook(lambda m, args, output: memory.append(output))
    model.action_groups.register_forward_pre_hook(lambda m, args: action.append(args[1]))
    assert 0.01 < model.color_id_embedding.weight.std() < 0.03
    model(batch)
    model.color_id_embedding.weight.normal_()
    model(batch)
    assert len(local) == 8 and len(memory) == len(action) == 2
    for first, second in zip(local[:4], local[4:]):
        torch.testing.assert_close(first, second, rtol=0, atol=0)
    for tokens, colors in zip(memory, action):
        torch.testing.assert_close(colors, tokens[:, -5:], rtol=0, atol=0)
    assert not torch.allclose(action[0], action[1])
    assert not hasattr(model, "action_take_color_proj")
