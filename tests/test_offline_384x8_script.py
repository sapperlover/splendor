"""Verify 384x8 color_v2 model preset and offline launcher contract."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from run_384x8_offline_color_v2_20261222 import MODEL_PRESET, build_config
from splendor.actor_critic import build_actor_critic, decision_state_batch
from splendor.alphazero_recording import read_json, write_json
from splendor.engine import GameEngine
from splendor.features import collate_encoded_decisions, encode_decision
from splendor.mcts_policy import MCTSConfig
from splendor.native_policy import NativeChancePUCTSearchPolicy
from test_offline_mixed_budget import mixed
from test_value_outcome import archived_config


def test_384x8_color_v2_preset_forward_bf16_and_native_search():
    cfg = read_json(MODEL_PRESET)
    assert (cfg["architecture"], cfg["hidden"], cfg["heads"], cfg["layers"], cfg["ffn_hidden"]) == (
        "entity_attention_v2", 384, 8, 8, 1152,
    )
    assert cfg["color_tokens"] is True and cfg["color_v2"] is True
    assert cfg["market_relations"] is True and cfg["value_readout"] == "global_players_market"

    model = build_actor_critic(cfg)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert 12_500_000 < params < 14_500_000

    request = GameEngine.new(11).decision()
    batch = collate_encoded_decisions([encode_decision(request)])
    logits, value = model(batch)
    assert torch.isfinite(logits).all() and torch.isfinite(value).all()
    (logits[:, 0].sum() + value.sum()).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)

    model.eval().requires_grad_(False)
    model.configure_inference(precision="bf16", fused_entity_ops=True)
    bf16_logits, bf16_value = model(batch)
    assert torch.isfinite(bf16_logits).all() and torch.isfinite(bf16_value).all()
    torch.testing.assert_close(bf16_value, model.value_from_state(decision_state_batch(batch)))

    policy = NativeChancePUCTSearchPolicy(
        model,
        config=MCTSConfig(simulations=2, determinizations=1, root_noise_fraction=0.0, seed=73),
    )
    assert policy.search(request).simulations == 2


def test_384x8_build_config_inherits_base_and_applies_overrides(archived_config, tmp_path):
    base_run = tmp_path / "base_run"
    rel = base_run / "relations"
    rel.mkdir(parents=True)
    write_json(rel / "config.json", asdict(archived_config))

    cfg, base_path = build_config(
        base_run,
        loader_workers=6,
        learning_rate=5e-5,
        weight_decay=2e-4,
        compile_training=True,
    )
    assert base_path == (rel / "config.json").resolve()
    assert cfg.model_config == read_json(MODEL_PRESET)
    assert cfg.training_workers == 4
    assert cfg.loader_workers == 6
    assert cfg.learner.learning_rate == 5e-5
    assert cfg.learner.weight_decay == 2e-4
    assert cfg.compile_training is True
