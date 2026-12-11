from __future__ import annotations

import copy
from dataclasses import asdict, replace
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from splendor.actor_critic import ActorCritic, TorchStateBatch, build_actor_critic, tensorize_batch
from splendor.alphazero_train import AlphazeroLearner, LearnerConfig
from splendor.contracts import DecisionRequest
from splendor.entity_attention import (AllEntitiesValueHead, EntityAttention,
                                       EntityAttentionAuxConfig, EntityAttentionConfig)
from splendor.features import (ACTION_FEATURE_NAMES, CARD_FEATURE_NAMES,
                               GLOBAL_FEATURE_NAMES, NOBLE_FEATURE_NAMES,
                               collate_encoded_decisions, encode_decision)
from splendor.model import GEM_COLORS
from splendor.observation import build_observation
from splendor.rng import DeterministicRng
from splendor.rules import legal_actions
from splendor.search_inference import FrozenSearchInference, InferenceConfig
from splendor.selfplay_data import STATE_FIELDS, SelfPlaySample, collate_selfplay_samples
from splendor.value_auxiliary import add_auxiliary_heads
from splendor.value_outcome import EntityAttentionWDL, EntityAttentionWDLConfig, OutcomeLearner


ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs/entity_attention_v1"
COLOR_128 = json.loads((CONFIG_DIR / "model_relations_color_128x2.json").read_text())
COLOR_256 = json.loads((CONFIG_DIR / "model_relations_color_256x4.json").read_text())
PARAMETER_COUNTS = {128: 767874, 256: 4557058}
COLORS = tuple(color.value for color in GEM_COLORS)


@pytest.fixture(autouse=True, scope="module")
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def decision(initial_state, catalog):
    request = DecisionRequest(build_observation(initial_state, 0, catalog), legal_actions(initial_state, catalog))
    encoded = encode_decision(request)
    return request, encoded, tensorize_batch(collate_encoded_decisions([encoded]))


def _small_color_model(*, seed: int = 17) -> EntityAttention:
    torch.manual_seed(seed)
    return build_actor_critic({
        "architecture": "entity_attention_v1", "hidden": 32, "heads": 4,
        "layers": 2, "ffn_hidden": 64, "market_relations": True,
        "color_tokens": True, "value_readout": "global_players_all",
    }).eval()


def _set_global(batch, name: str, value: float):
    features = batch.global_features.clone()
    features[:, GLOBAL_FEATURE_NAMES.index(name)] = value
    return features


def _card_set(cards, mask, row: int, *, valid: bool = True, known: bool = True):
    cards = cards.clone()
    mask = mask.clone()
    mask[0, row] = valid
    cards[0, row, CARD_FEATURE_NAMES.index("valid")] = float(valid)
    cards[0, row, CARD_FEATURE_NAMES.index("known")] = float(known)
    return cards, mask


def _put_card(cards, row: int, name: str, values):
    for color, value in zip(COLORS, values):
        cards[0, row, CARD_FEATURE_NAMES.index(name.format(color))] = value


def _put_noble(nobles, row: int, name: str, values):
    for color, value in zip(COLORS, values):
        nobles[0, row, NOBLE_FEATURE_NAMES.index(name.format(color))] = value


def _known_card_features(decision):
    _, _, batch = decision
    market_t1, market_t1_mask = _card_set(
        torch.zeros_like(batch.market_t1), torch.zeros_like(batch.market_t1_mask), 0)
    market_t2, market_t2_mask = _card_set(
        torch.zeros_like(batch.market_t2), torch.zeros_like(batch.market_t2_mask), 1)
    market_t3, market_t3_mask = torch.zeros_like(batch.market_t3), torch.zeros_like(batch.market_t3_mask)
    self_reserved, self_reserved_mask = _card_set(
        torch.zeros_like(batch.self_reserved), torch.zeros_like(batch.self_reserved_mask), 0)
    opponent_reserved, opponent_reserved_mask = _card_set(
        torch.zeros_like(batch.opponent_reserved), torch.zeros_like(batch.opponent_reserved_mask), 0)
    opponent_reserved, opponent_reserved_mask = _card_set(
        opponent_reserved, opponent_reserved_mask, 1, known=False)
    nobles, nobles_mask = torch.zeros_like(batch.nobles), torch.zeros_like(batch.nobles_mask)
    nobles[0, 0, NOBLE_FEATURE_NAMES.index("valid")] = 1
    nobles_mask[0, 0] = True
    pending_card = torch.full_like(batch.pending_card, float("nan"))
    pending_card_mask = torch.zeros_like(batch.pending_card_mask)

    market_t1[0, 0, CARD_FEATURE_NAMES.index("bonus_white")] = 1
    _put_card(market_t1, 0, "cost_{}_scaled", (0.1, 0.2, 0.3, 0.4, 0.5))
    _put_card(market_t1, 0, "ordinary_deficit_{}_scaled", (1.1, 1.2, 1.3, 1.4, 1.5))
    market_t2[0, 1, CARD_FEATURE_NAMES.index("bonus_blue")] = 1
    _put_card(market_t2, 1, "cost_{}_scaled", (1.0, 2.0, 3.0, 4.0, 5.0))
    _put_card(market_t2, 1, "ordinary_deficit_{}_scaled", (0.5, 0.6, 0.7, 0.8, 0.9))
    self_reserved[0, 0, CARD_FEATURE_NAMES.index("bonus_green")] = 1
    _put_card(self_reserved, 0, "cost_{}_scaled", (2.0, 4.0, 6.0, 8.0, 10.0))
    _put_card(opponent_reserved, 0, "cost_{}_scaled", (3.0, 6.0, 9.0, 12.0, 15.0))
    # Unknown dark reservation, padded market/self slots and an invalid noble all
    # contain NaNs. Only the two known opponent cost values may reach color tokens.
    opponent_reserved[0, 1] = float("nan")
    opponent_reserved[0, 1, CARD_FEATURE_NAMES.index("valid")] = 1
    opponent_reserved[0, 1, CARD_FEATURE_NAMES.index("known")] = 0
    opponent_reserved[0, 1, CARD_FEATURE_NAMES.index("source_market")] = 0
    opponent_reserved[0, 1, CARD_FEATURE_NAMES.index("source_deck")] = 1
    opponent_reserved[0, 1, CARD_FEATURE_NAMES.index("tier_1")] = 1
    opponent_reserved[0, 1, CARD_FEATURE_NAMES.index("tier_2")] = 0
    opponent_reserved[0, 1, CARD_FEATURE_NAMES.index("tier_3")] = 0
    market_t1[0, 2] = float("nan")
    market_t2[0, 3] = float("nan")
    market_t3[0, 0] = float("nan")
    self_reserved[0, 2] = float("nan")
    opponent_reserved[0, 2] = float("nan")
    nobles[0, 1] = float("nan")
    _put_noble(nobles, 0, "requirement_{}_scaled", (1.0, 2.0, 3.0, 4.0, 5.0))
    _put_noble(nobles, 0, "self_gap_{}_scaled", (5.0, 4.0, 3.0, 2.0, 1.0))
    _put_noble(nobles, 0, "opponent_gap_{}_scaled", (0.5, 1.0, 1.5, 2.0, 2.5))

    global_features = torch.zeros_like(batch.global_features)
    for index, color in enumerate(COLORS):
        global_features[:, GLOBAL_FEATURE_NAMES.index(f"bank_{color}_scaled")] = 0.01 * (index + 1)
        global_features[:, GLOBAL_FEATURE_NAMES.index(f"self_token_{color}_scaled")] = 0.02 * (index + 1)
        global_features[:, GLOBAL_FEATURE_NAMES.index(f"self_bonus_{color}_scaled")] = 0.03 * (index + 1)
        global_features[:, GLOBAL_FEATURE_NAMES.index(f"opponent_token_{color}_scaled")] = 0.04 * (index + 1)
        global_features[:, GLOBAL_FEATURE_NAMES.index(f"opponent_bonus_{color}_scaled")] = 0.05 * (index + 1)

    batch = replace(
        batch, global_features=global_features,
        market_t1=market_t1, market_t1_mask=market_t1_mask,
        market_t2=market_t2, market_t2_mask=market_t2_mask,
        market_t3=market_t3, market_t3_mask=market_t3_mask,
        self_reserved=self_reserved, self_reserved_mask=self_reserved_mask,
        opponent_reserved=opponent_reserved, opponent_reserved_mask=opponent_reserved_mask,
        nobles=nobles, nobles_mask=nobles_mask,
        pending_card=pending_card, pending_card_mask=pending_card_mask,
    )
    expected = torch.zeros(5, 14)
    expected[:, 0] = torch.arange(1, 6) * 0.01
    expected[:, 1] = torch.arange(1, 6) * 0.02
    expected[:, 2] = torch.arange(1, 6) * 0.03
    expected[:, 3] = torch.arange(1, 6) * 0.04
    expected[:, 4] = torch.arange(1, 6) * 0.05
    expected[:, 5] = (torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5])
                      + torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])) / 12.0
    expected[:, 6] = (torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0])
                      + torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0])) / 12.0
    expected[:, 7] = (torch.tensor([1.1, 1.2, 1.3, 1.4, 1.5])
                      + torch.tensor([0.5, 0.6, 0.7, 0.8, 0.9])) / 12.0
    expected[:, 8] = torch.tensor([2.0, 4.0, 6.0, 8.0, 10.0]) / 3.0
    expected[:, 9] = torch.tensor([0.0, 0.0, 1.0, 0.0, 0.0]) / 3.0
    expected[:, 10] = torch.tensor([3.0, 6.0, 9.0, 12.0, 15.0]) / 3.0
    expected[:, 11] = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0]) / 3.0
    expected[:, 12] = torch.tensor([5.0, 4.0, 3.0, 2.0, 1.0]) / 3.0
    expected[:, 13] = torch.tensor([0.5, 1.0, 1.5, 2.0, 2.5]) / 3.0
    return batch, expected.unsqueeze(0)


def test_color_config_validation_and_legacy_parameter_surface(decision):
    for invalid in (1, 0, "true", None):
        with pytest.raises(ValueError, match="color_tokens"):
            EntityAttentionConfig(color_tokens=invalid)
    with pytest.raises(ValueError, match="global_players_all"):
        EntityAttentionConfig(value_readout="global_players_all")
    with pytest.raises(ValueError, match="global_players_all"):
        EntityAttentionAuxConfig(value_readout="global_players_all")

    legacy_configs = (
        (json.loads((CONFIG_DIR / "model_relations_128x2.json").read_text()), 583682),
        (json.loads((CONFIG_DIR / "model_relations_256x4.json").read_text()), 3828226),
    )
    for config, expected in legacy_configs:
        torch.manual_seed(23)
        first = build_actor_critic(config)
        torch.manual_seed(23)
        second = build_actor_critic(config | {"color_tokens": False})
        assert first.trainable_parameter_count() == expected
        assert not any("color_" in name for name, _ in first.named_parameters())
        assert first.state_dict().keys() == second.state_dict().keys()
        for name, value in first.state_dict().items():
            torch.testing.assert_close(value, second.state_dict()[name], rtol=0, atol=0)
        with torch.inference_mode():
            left = first(decision[2])
            right = second(decision[2])
        for a, b in zip(left, right):
            torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_color_features_are_exactly_the_fourteen_named_inputs(decision):
    batch, expected = _known_card_features(decision)
    model = _small_color_model()
    captured = []
    handle = model.color_encoder.register_forward_hook(
        lambda _module, args, _output: captured.append(args[0].detach().clone()))
    with torch.inference_mode():
        entities, valid = model.encode_state(batch)
        logits, value = model(batch)
    handle.remove()
    assert captured[0].shape == (1, 5, 14)
    torch.testing.assert_close(captured[0], expected, rtol=0, atol=1e-6)
    assert entities.shape == (1, 30, 32)
    assert valid.shape == (1, 30) and valid[:, 25:30].all()
    assert entities[:, :25].shape[1] == 25
    assert torch.isfinite(logits).all() and torch.isfinite(value).all()


def _poison_batch(decision, fill: float, *, dark_tier: str = "tier_1"):
    _, _, batch = decision
    arrays = {}
    for name in ("market_t1", "market_t2", "market_t3", "self_reserved", "opponent_reserved"):
        arrays[name] = getattr(batch, name).clone()
        arrays[name + "_mask"] = getattr(batch, name + "_mask").clone()
    nobles, nobles_mask = batch.nobles.clone(), batch.nobles_mask.clone()
    pending = batch.pending_card.clone()
    pending_mask = batch.pending_card_mask.clone()
    for name in ("market_t1", "market_t2", "market_t3", "self_reserved", "opponent_reserved"):
        cards, mask = arrays[name], arrays[name + "_mask"]
        for row in range(cards.shape[1]):
            if not mask[0, row]:
                cards[0, row] = fill
    for row in range(nobles.shape[1]):
        if not nobles_mask[0, row]:
            nobles[0, row] = fill
    if not pending_mask[0]:
        pending[0] = fill

    opponent = arrays["opponent_reserved"]
    opponent_mask = arrays["opponent_reserved_mask"]
    dark = next(row for row in range(opponent.shape[1]) if not opponent_mask[0, row])
    opponent_mask[0, dark] = True
    opponent[0, dark] = fill
    opponent[0, dark, CARD_FEATURE_NAMES.index("valid")] = 1
    opponent[0, dark, CARD_FEATURE_NAMES.index("known")] = 0
    opponent[0, dark, CARD_FEATURE_NAMES.index("source_market")] = 0
    opponent[0, dark, CARD_FEATURE_NAMES.index("source_deck")] = 1
    for tier in ("tier_1", "tier_2", "tier_3"):
        opponent[0, dark, CARD_FEATURE_NAMES.index(tier)] = 0
    opponent[0, dark, CARD_FEATURE_NAMES.index(dark_tier)] = 1

    candidates = torch.nn.functional.pad(batch.candidate_features, (0, 0, 0, 2), value=fill)
    candidate_mask = torch.nn.functional.pad(batch.candidate_mask, (0, 2))
    return replace(
        batch, **arrays, nobles=nobles, nobles_mask=nobles_mask,
        pending_card=pending, pending_card_mask=pending_mask,
        candidate_features=candidates, candidate_mask=candidate_mask,
    ), dark


def test_unknown_dark_reserve_and_padding_cannot_affect_features_outputs_or_gradients(decision):
    model = _small_color_model()
    reference = copy.deepcopy(model)
    original_width = decision[2].candidate_mask.shape[1]

    def run(current, fill):
        batch, _dark = _poison_batch(decision, fill)
        captured = []
        handle = current.color_encoder.register_forward_hook(
            lambda _module, args, _output: captured.append(args[0].detach().clone()))
        current.zero_grad(set_to_none=True)
        logits, value = current(batch)
        loss = logits[:, :original_width].square().mean() + value.square().mean()
        loss.backward()
        handle.remove()
        gradients = {name: parameter.grad.detach().clone()
                     for name, parameter in current.named_parameters() if parameter.grad is not None}
        return captured[0], logits[:, :original_width], value, gradients

    nan_features, nan_logits, nan_value, nan_grads = run(model, float("nan"))
    finite_features, finite_logits, finite_value, finite_grads = run(reference, 137.5)
    for value in (nan_features, nan_logits, nan_value):
        assert torch.isfinite(value).all()
    torch.testing.assert_close(nan_features, finite_features, rtol=0, atol=0)
    torch.testing.assert_close(nan_logits, finite_logits, rtol=0, atol=0)
    torch.testing.assert_close(nan_value, finite_value, rtol=0, atol=0)
    assert nan_grads.keys() == finite_grads.keys()
    for name, gradient in nan_grads.items():
        assert torch.isfinite(gradient).all()
        torch.testing.assert_close(gradient, finite_grads[name], rtol=0, atol=0)

    tier1_batch, dark = _poison_batch(decision, float("nan"), dark_tier="tier_1")
    tier3_batch, _ = _poison_batch(decision, float("nan"), dark_tier="tier_3")
    with torch.no_grad():
        tier1_logits, tier1_value = model(tier1_batch)
        tier3_logits, tier3_value = model(tier3_batch)
    assert not torch.allclose(tier1_logits[:, :original_width], tier3_logits[:, :original_width],
                              rtol=0, atol=1e-8)
    assert not torch.allclose(tier1_value, tier3_value, rtol=0, atol=1e-8)

    captured = []
    handle = model.card_encoder.register_forward_pre_hook(
        lambda _module, args: captured.append(args[0].detach().clone()))
    with torch.no_grad():
        model.encode_state(tier1_batch)
    handle.remove()
    dark_card = 3 * 4 + 3 + dark
    encoder_input = captured[0][:, dark_card]
    for public_name, expected in (
            ("valid", 1), ("known", 0), ("tier_1", 1),
            ("source_market", 0), ("source_deck", 1)):
        assert encoder_input[0, CARD_FEATURE_NAMES.index(public_name)] == expected


def test_all_entities_value_head_masks_nan_slots_and_produces_group_gradients():
    torch.manual_seed(31)
    head = AllEntitiesValueHead(16)
    entities = torch.randn(2, 30, 16, requires_grad=True)
    valid = torch.zeros(2, 30, dtype=torch.bool)
    valid[:, 0:3] = True
    valid[:, 3:6] = True
    valid[:, 15:17] = True
    valid[:, 18] = True
    valid[:, 21:23] = True
    valid[:, 25:30] = True
    poisoned = entities.detach().clone()
    poisoned[~valid] = float("nan")
    entities.data.copy_(poisoned)
    output = head((entities, valid))
    assert output.shape == (2, 1) and torch.isfinite(output).all()
    output.square().sum().backward()
    assert entities.grad is not None and torch.isfinite(entities.grad).all()
    for index in (0, 1, 2, 3, 4, 5, 15, 16, 18, 21, 22, 25, 26, 27, 28, 29):
        assert entities.grad[:, index].abs().sum() > 0
    assert torch.count_nonzero(entities.grad[~valid]) == 0

    changed = entities.detach().clone()
    changed[~valid] = -999.0
    torch.testing.assert_close(head((changed, valid)), output, rtol=0, atol=0)
    empty_market = valid.clone()
    empty_market[:, 3:15] = False
    empty_values = changed.clone()
    empty_values[:, 3:15] = float("nan")
    empty_output = head((empty_values, empty_market))
    assert torch.isfinite(empty_output).all()


def test_full_new_parameter_gradient_flow_and_shared_encoder_boundary(decision):
    _, _, base = decision
    candidate_count = base.candidate_mask.shape[1]
    assert candidate_count >= 6
    candidates = torch.zeros_like(base.candidate_features)
    candidate_mask = torch.zeros_like(base.candidate_mask)
    candidate_mask[:, :6] = True
    for row in range(6):
        candidates[0, row, ACTION_FEATURE_NAMES.index("phase_main_action")] = 1
    for row, action_type in enumerate((
            "type_take_distinct", "type_buy_market", "type_pay",
            "type_return_tokens", "type_reserve_deck", "type_claim_noble")):
        candidates[0, row, ACTION_FEATURE_NAMES.index(action_type)] = 1
    for color, value in zip(COLORS, (0.25, 0.5, 0.75, 1.0, 1.25)):
        candidates[0, 0, ACTION_FEATURE_NAMES.index(f"take_{color}_scaled")] = value
        candidates[0, 1, ACTION_FEATURE_NAMES.index(f"payment_{color}_scaled")] = value + 0.1
        candidates[0, 2, ACTION_FEATURE_NAMES.index(f"return_{color}_scaled")] = value + 0.2
    batch, _ = _known_card_features(decision)
    batch = replace(batch, candidate_features=candidates, candidate_mask=candidate_mask)
    model = _small_color_model()
    projection_shapes = []
    handles = [
        projection.register_forward_pre_hook(
            lambda _module, args: projection_shapes.append(args[0].shape))
        for projection in (
            model.card_cost_color_proj, model.card_bonus_color_proj,
            model.action_take_color_proj, model.action_payment_color_proj,
            model.action_return_color_proj,
        )
    ]
    logits, value = model(batch)
    for handle in handles:
        handle.remove()
    assert projection_shapes == [(1, len(COLORS), model.config.hidden)] * len(handles)
    loss = logits[:, :6].square().mean() + value.square().mean()
    loss.backward()

    action_names = {
        "action_take_color_proj.weight", "action_payment_color_proj.weight",
        "action_return_color_proj.weight",
    }
    state_names = {
        "color_encoder.0.weight", "color_encoder.0.bias", "color_encoder.2.weight",
        "color_encoder.2.bias", "color_input_norm.weight", "color_input_norm.bias",
        "color_id_embedding.weight", "card_cost_color_proj.weight",
        "card_bonus_color_proj.weight", "noble_req_color_proj.weight",
    }
    named_parameters = dict(model.named_parameters())
    shared = {name for name, parameter in named_parameters.items()
              if any(parameter is item for item in model.shared_encoder_parameters())}
    assert state_names <= shared
    assert not action_names & shared
    for name, parameter in model.named_parameters():
        if name in state_names | action_names:
            assert parameter.grad is not None, name
            assert torch.isfinite(parameter.grad).all(), name
            assert parameter.grad.abs().sum() > 0, name


def test_presets_subclasses_and_readout_families(decision):
    _, _, batch = decision
    for config, hidden in ((COLOR_128, 128), (COLOR_256, 256)):
        model = build_actor_critic(config)
        assert model.trainable_parameter_count() == PARAMETER_COUNTS[hidden]
        assert isinstance(model.critic, AllEntitiesValueHead)
        with torch.inference_mode():
            logits, value = model(batch)
        assert torch.isfinite(logits).all() and torch.isfinite(value).all()

    base = build_actor_critic(COLOR_128).eval()
    auxiliary = add_auxiliary_heads(base).eval()
    assert auxiliary.config.color_tokens is True
    assert auxiliary.config.value_readout == "global_players_all"
    assert isinstance(auxiliary.score_head, AllEntitiesValueHead)
    assert isinstance(auxiliary.remaining_turns_head, AllEntitiesValueHead)
    with torch.inference_mode():
        reference = base(batch)
        actual = auxiliary.forward_with_auxiliary(batch)
    torch.testing.assert_close(reference[0], actual[0], rtol=0, atol=0)
    torch.testing.assert_close(reference[1], actual[1], rtol=0, atol=0)
    assert torch.isfinite(actual[2]).all() and torch.isfinite(actual[3]).all()

    wdl = build_actor_critic(COLOR_128 | {"architecture": "entity_attention_wdl_v1"})
    assert isinstance(wdl, EntityAttentionWDL)
    assert wdl.config.color_tokens is True and wdl.config.value_readout == "global_players_all"
    with torch.inference_mode():
        logits, value, outcome_logits = wdl.forward_with_wdl(batch)
    assert torch.isfinite(logits).all() and torch.isfinite(value).all()
    assert torch.isfinite(outcome_logits).all() and outcome_logits.shape[1] == 3

    continuation = build_actor_critic(COLOR_128 | {
        "architecture": "entity_attention_continuation_v1",
        "predict_shortterm_value": True,
    })
    assert continuation.config.color_tokens is True
    assert continuation.config.value_readout == "global_players_all"
    with torch.inference_mode():
        logits, value, predictions = continuation.forward_with_continuation(batch)
    assert torch.isfinite(logits).all() and torch.isfinite(value).all()
    assert torch.isfinite(predictions["shortterm_value"]).all()

    progress = build_actor_critic(COLOR_128 | {"architecture": "entity_attention_progress_v1"})
    assert progress.config.color_tokens is True
    assert progress.config.value_readout == "global_players_all"
    with torch.inference_mode():
        logits, value, progress_logits = progress.forward_with_progress(batch)
    assert torch.isfinite(logits).all() and torch.isfinite(value).all()
    assert torch.isfinite(progress_logits).all()


def _selfplay_sample(encoded):
    width = encoded.candidate_features.shape[0]
    arrays = {name: np.asarray(getattr(encoded, name))[None, ...] for name in STATE_FIELDS}
    arrays.update(
        candidate_offsets=np.array([0, width], dtype=np.int64),
        candidate_features=encoded.candidate_features,
        policy_target=np.full(width, 1.0 / width, dtype=np.float32),
        behavior_policy=np.full(width, 1.0 / width, dtype=np.float32),
        value_target=np.array([1], dtype=np.int8),
        policy_weight=np.array([1.0], dtype=np.float32),
        value_weight=np.array([1.0], dtype=np.float32),
        decision_index=np.array([0], dtype=np.int32),
        player_id=np.array([0], dtype=np.int8),
    )
    return SelfPlaySample(arrays, {"game_id": 0}, 0)


def test_checkpoint_roundtrip_and_outcome_learner_short_step(decision, tmp_path):
    _, encoded, _ = decision
    torch.manual_seed(41)
    model = build_actor_critic(COLOR_128 | {"architecture": "entity_attention_wdl_v1"})
    checkpoint = tmp_path / "color_wdl.pt"
    model.save_weights(checkpoint)
    restored = ActorCritic.load_weights(checkpoint)
    assert isinstance(restored, EntityAttentionWDL)
    assert restored.config.color_tokens is True
    assert restored.config.value_readout == "global_players_all"
    assert asdict(restored.config) == asdict(model.config)
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, restored.state_dict()[name], rtol=0, atol=0)

    batch = collate_selfplay_samples([_selfplay_sample(encoded)])
    learner = OutcomeLearner(
        restored, LearnerConfig(device="cpu", batch_size=1, history_batch_size=1,
                                learning_rate=1e-4, checkpoint_every_steps=1,
                                validation_batch_size=1),
        sampling_rng=DeterministicRng(7),
    )
    record = learner.train_step(batch, references=batch.references, value_batch=batch)
    assert math.isfinite(record["total_loss"])
    assert record["total_train_step"] == 1
    for parameter in learner.model.parameters():
        assert parameter.grad is None or torch.isfinite(parameter.grad).all()


def test_base_entity_attention_training_checkpoint_resume(decision, tmp_path):
    _, encoded, _ = decision
    torch.manual_seed(43)
    config = LearnerConfig(device="cpu", batch_size=1, history_batch_size=1,
                           learning_rate=1e-4, checkpoint_every_steps=1,
                           validation_batch_size=1)
    learner = AlphazeroLearner(
        build_actor_critic(COLOR_128), config, sampling_rng=DeterministicRng(13))
    identity = {"digest": "entity-attention-color-base"}
    learner.round_index = 3
    learner.round_steps_target = 5
    learner.replay_identity = identity
    learner.parent_checkpoint = {"path": "unit-test", "sha256": "unit-test"}
    batch = collate_selfplay_samples([_selfplay_sample(encoded)])
    record = learner.train_step(batch, references=batch.references)
    assert math.isfinite(record["total_loss"])

    checkpoint = tmp_path / "base_color.pt"
    learner.save(checkpoint)
    resumed = AlphazeroLearner.resume(
        checkpoint, config, replay_identity=identity, round_index=3, round_steps_target=5)
    assert asdict(resumed.model.config) == asdict(learner.model.config)
    for name, value in learner.model.state_dict().items():
        torch.testing.assert_close(value, resumed.model.state_dict()[name], rtol=0, atol=0)

    with torch.inference_mode():
        expected = learner.model(batch.decisions)
        actual = resumed.model(batch.decisions)
    for left, right in zip(expected, actual):
        torch.testing.assert_close(left, right, rtol=0, atol=0)

    reference_record = learner.train_step(batch, references=batch.references)
    resumed_record = resumed.train_step(batch, references=batch.references)
    assert math.isfinite(reference_record["total_loss"]) and math.isfinite(resumed_record["total_loss"])
    for name, value in learner.model.state_dict().items():
        torch.testing.assert_close(value, resumed.model.state_dict()[name], rtol=0, atol=0)


@pytest.mark.parametrize("precision", ["fp32", "bf16", "fp16"])
@pytest.mark.parametrize("fused", [False, True])
def test_cpu_inference_precision_and_fused_ops_keep_norm_fp32(decision, precision, fused):
    _, _, batch = decision
    model = _small_color_model()
    model.configure_inference(precision=precision, fused_entity_ops=fused)
    assert model.color_input_norm.weight.dtype == torch.float32
    assert model.color_input_norm.bias.dtype == torch.float32
    with torch.inference_mode():
        logits, value = model(batch)
        state = TorchStateBatch(**{name: getattr(batch, name) for name in TorchStateBatch.__dataclass_fields__})
        state_value = model.value_from_state(state)
    assert torch.isfinite(logits).all() and torch.isfinite(value).all()
    assert torch.isfinite(state_value).all()
    torch.testing.assert_close(state_value, value, rtol=0, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("precision", ["bf16", "fp16"])
@pytest.mark.parametrize("fused", [False, True])
def test_cuda_half_precision_color_tokens_finite(decision, precision, fused):
    _, _, batch = decision
    model = _small_color_model().cuda()
    model.configure_inference(precision=precision, fused_entity_ops=fused)
    assert model.color_input_norm.weight.dtype == torch.float32
    with torch.inference_mode():
        logits, value = model(batch.to("cuda"))
    assert torch.isfinite(logits).all() and torch.isfinite(value).all()
    torch.cuda.synchronize()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("precision", ["fp32", "bf16"])
def test_cuda_color_tokens_native_cudagraph_capture(decision, precision):
    from splendor.mcts_policy import MCTSConfig as SearchConfig
    from splendor.native_policy import _default_catalog, _extension, _native_catalog

    request, encoded, _ = decision
    model = _small_color_model().cuda().requires_grad_(False)
    width = max(32, len(encoded.candidate_actions))
    evaluator = FrozenSearchInference(
        model, device="cuda", config=InferenceConfig(
            mode="compiled", candidate_buckets=(width,), batch_buckets=(2,),
            compile_mode="native-cudagraph", compile_failure_policy="fail_fast",
            precision=precision, fused_entity_ops=True, native_transport="reused"))
    evaluator.warmup_native((width,), rows=2)
    catalog = _native_catalog(_default_catalog())
    jobs = [_extension().SearchJob(
        catalog, request, SearchConfig(simulations=1, determinizations=1, root_noise_fraction=0.0),
        700 + index, 12345, False, 0.0) for index in range(2)]
    probe = _extension().NativeBatch(catalog, False, 1, width)
    transfer = evaluator.new_native_transfer(
        state_only=False, capacity=2, width=width,
        float_stride=probe.float_stride(), mask_stride=probe.mask_stride())
    batch = _extension().NativeBatch(
        catalog, False, 2, width, transfer.float_staging, transfer.mask_staging)
    for job in jobs:
        batch.fill(job)
    handle = transfer.begin_policy_value(batch)
    handle.finish()
    assert evaluator.stats.native_graph_captures >= 1
    assert evaluator.stats.native_graph_replays >= 1
    assert np.isfinite(transfer.out_numpy[:2]).all()
    torch.cuda.synchronize()


def test_compile_frozen_inference_and_native_mcts_smoke(decision):
    _, encoded, batch = decision
    model = _small_color_model().requires_grad_(False)
    reference = FrozenSearchInference(model, device="cpu", config=InferenceConfig(mode="eager"))
    fused = FrozenSearchInference(
        model, device="cpu", config=InferenceConfig(mode="eager", fused_entity_ops=True))
    expected = reference.policy_value_encoded([encoded])[0]
    actual = fused.policy_value_encoded([encoded])[0]
    np.testing.assert_allclose(actual[0], expected[0], rtol=0, atol=8e-5)
    assert abs(actual[1] - expected[1]) <= 8e-6

    width = encoded.candidate_features.shape[0]
    compiled = FrozenSearchInference(
        model, device="cpu", config=InferenceConfig(
            mode="compiled", candidate_buckets=(width,), batch_buckets=(1,),
            compile_failure_policy="fail_fast", fused_entity_ops=True))
    compiled_result = compiled.policy_value_encoded([encoded])[0]
    assert np.isfinite(compiled_result[0]).all() and math.isfinite(compiled_result[1])
    np.testing.assert_allclose(compiled_result[0], expected[0], rtol=0, atol=2e-4)
    assert abs(compiled_result[1] - expected[1]) <= 2e-5

    from splendor.mcts_policy import MCTSConfig
    from splendor.native_policy import NativeChancePUCTSearchPolicy
    request = decision[0]
    policy = NativeChancePUCTSearchPolicy(
        model, config=MCTSConfig(simulations=2, determinizations=1, root_noise_fraction=0.0, seed=71))
    result = policy.search(request)
    assert len(result.policy_target) == len(encoded.candidate_actions)
    assert np.isfinite(result.policy_target).all() and result.simulations == 2

