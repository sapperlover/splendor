from dataclasses import asdict, replace
import json
from pathlib import Path
import runpy
import sys

import numpy as np
import pytest
import torch

from splendor.actor_critic import build_actor_critic, decision_state_batch
from splendor.alphazero_checkpoint import load_alphazero_checkpoint
from splendor.alphazero_train import AlphazeroLearner, LearnerConfig
from splendor.attention_variants import dual_config, export_dual_selection, fork_checkpoint
from splendor.engine import GameEngine
from splendor.features import collate_encoded_decisions, encode_decision
from splendor.mcts_policy import MCTSConfig
from splendor.native_policy import NativeChancePUCTSearchPolicy
from splendor.offline_outcome import OutcomeOfflineConfig, prepare_inputs, run
from splendor.offline_scratch import select_checkpoint
from splendor.opponent_pool import load_frozen_actor_critic_checkpoint
from splendor.random_budget_iteration import Config, check, run as online
from splendor.rng import DeterministicRng
from test_offline_mixed_budget import mixed
from test_random_budget_iteration import driver_case
from test_value_outcome import archived_config, assert_same_checkpoint

BASE = dict(architecture="entity_attention_v1", hidden=16, ffn_hidden=32, layers=1, heads=2,
            color_tokens=True, market_relations=True, value_readout="global_players_market")
V2 = BASE | dict(architecture="entity_attention_v2", color_v2=True, structured_policy="contextual",
                 value_readout="value_token")


V3 = BASE | dict(architecture="entity_attention_v2", color_v2=True, color_v3=True)


@pytest.fixture
def batch():
    return collate_encoded_decisions([encode_decision(GameEngine.new(seed).decision()) for seed in (1, 2)])


@pytest.mark.parametrize("config", [BASE, V2, V3, dual_config(BASE), dual_config(V2)])
def test_forward_and_branch_isolation(batch, config):
    model = build_actor_critic(config)
    logits, values = model(batch)
    torch.testing.assert_close(model.policy_logits(batch), logits)
    torch.testing.assert_close(model.value_from_state(decision_state_batch(batch)), values)
    torch.testing.assert_close(model.value_only(batch), values)
    if "policy_branch" in config:
        p, v = model.policy_model, model.value_model
        assert not hasattr(v, "actor") and not hasattr(p, "critic")
        logits[:, 0].sum().backward()
        assert all(t.grad is None for t in v.parameters())
        assert p.blocks[0].attention_norm.weight.grad is not None
        model.zero_grad(set_to_none=True)
        values.sum().backward()
        assert all(t.grad is None for t in p.parameters())
        assert v.blocks[0].attention_norm.weight.grad is not None
        if config["value_branch"]["value_readout"] == "value_token":
            assert v.value_token.grad.abs().sum() > 0
    model.eval().requires_grad_(False)
    model.configure_inference(precision="float32", fused_entity_ops=True)
    again = model(batch)
    torch.testing.assert_close(again, (logits.detach(), values.detach()), atol=1e-5, rtol=1e-4)


def test_all_presets_and_native_search():
    presets = runpy.run_path("scripts/prepare_256x4_variants_20261214.py")["MODELS"]
    request = GameEngine.new(3).decision()
    for arm, cfg in presets.items():
        model = build_actor_critic(cfg).eval().requires_grad_(False)
        for branch in ([model.policy_model, model.value_model] if "policy_branch" in cfg else [model]):
            assert (branch.config.hidden, len(branch.blocks)) == (256, 4)
        scores, value = model(collate_encoded_decisions([encode_decision(request)]))
        assert torch.isfinite(scores).all() and torch.isfinite(value).all()
        if arm in ("combined", "color_v3"):
            policy = NativeChancePUCTSearchPolicy(model, config=MCTSConfig(
                simulations=2, determinizations=1, root_noise_fraction=0.0, seed=71))
            assert policy.search(request).simulations == 2


def test_fork_preserves_outputs_rng_and_independent_moments(tmp_path, batch):
    cfg = LearnerConfig(device="cpu")
    original = AlphazeroLearner(build_actor_critic(BASE), cfg, sampling_rng=DeterministicRng(39))
    logits, values = original.model(batch)
    (logits.sum() + values.sum()).backward()
    original.optimizer.step()
    source = tmp_path / "source.pt"
    original.save(source)
    dest = tmp_path / "dual.pt"
    fork_checkpoint(source, dest, dual=True, structured=True)
    with pytest.raises(FileExistsError):
        fork_checkpoint(source, dest, dual=True)
    payload = load_alphazero_checkpoint(dest)
    old = load_alphazero_checkpoint(source)
    assert payload.sampling_rng_state == old.sampling_rng_state
    assert torch.equal(payload.torch_cpu_rng_state, old.torch_cpu_rng_state)
    dual = AlphazeroLearner.resume(dest, cfg, replay_identity={}, round_index=0, round_steps_target=0)
    torch.testing.assert_close(dual.model(batch), original.model(batch), atol=0, rtol=0)
    p = dual.model.policy_model.context_encoder.weight
    v = dual.model.value_model.context_encoder.weight
    for name in ("exp_avg", "exp_avg_sq", "step"):
        a, b = [dual.optimizer.state[x][name] for x in (p, v)]
        assert a.data_ptr() != b.data_ptr()
        assert torch.equal(a, b) and torch.equal(a, original.optimizer.state[original.model.context_encoder.weight][name])
    p.grad, v.grad = torch.full_like(p, 100.), torch.full_like(v, 1e-5)
    before = v.grad.clone()
    _, norms = dual._clip_gradients(np.ones(1), np.ones(1))
    assert norms["policy_grad_norm"] > 1 and p.grad.norm() <= 1.00001
    assert torch.equal(v.grad, before)


def test_missing_lambda_targets_skip_value_moments(archived_config, tmp_path):
    from splendor.offline_mixed_budget import make_batch_drawer
    from splendor.offline_outcome import initialize
    from splendor.selfplay_data import collate_selfplay_samples

    cfg = replace(archived_config, model_config=dual_config(V2))
    index, pool, identity, _, plan = prepare_inputs(cfg, tmp_path / "masked")
    learner = initialize(cfg, identity, plan["steps_target"])
    learner.outcome_targets = np.ones(8, np.float32)
    learner.outcome_offsets = {(0, 0): 0, (1, 0): 4}
    draw = make_batch_drawer(index, pool, 4)(DeterministicRng(92))
    policy = collate_selfplay_samples(draw.samples)
    value = collate_selfplay_samples(draw.value_samples)
    learner.train_step(policy, references=draw.references, value_batch=value)
    v = learner.model.value_model.value_token
    p = learner.model.policy_model.context_encoder.weight
    before = v.detach().clone()
    learner.outcome_target_mask = np.zeros(8, bool)
    row = learner.train_step(policy, references=draw.references, value_batch=value)
    assert row["value_grad_norm"] == 0 and torch.equal(v, before)
    assert learner.optimizer.state[v]["step"] == 1 and learner.optimizer.state[p]["step"] == 2


def test_dual_online_lambda_and_resume(tmp_path, monkeypatch):
    cfg = driver_case(tmp_path, monkeypatch, outcome_lambda=0.8)
    raw = cfg.to_dict()
    raw["learner"]["value_learning_rate"] = 1e-5
    with pytest.raises(ValueError, match="value_learning_rate"):
        check(Config.from_dict(raw))
    raw["initial_checkpoint"] = fork_checkpoint(Path(cfg.initial_checkpoint["path"]), tmp_path / "dual.pt", dual=True)
    cfg = Config.from_dict(raw)
    root = tmp_path / "online"
    online(cfg, root, rounds=2, max_steps_this_session=1)
    online(cfg, root, rounds=2)
    for i in range(2):
        folder = root / "rounds" / f"round-{i:03d}"
        payload = load_alphazero_checkpoint(folder / "checkpoints/final.pt")
        assert [x["lr"] for x in payload.optimizer_state_dict["param_groups"]] == [2e-5, 1e-5]
        updates = [x for x in map(json.loads, (folder / "training_metrics.jsonl").read_text().splitlines())
                   if x["event"] == "train_step"]
        assert len(updates) == 2
        for row in updates:
            assert row["training_mode"] == "dual" and row["policy_grad_norm"] > 0
            assert row["value_grad_norm"] > 0 and row["value_learning_rate"] == 1e-5


def test_prepare_online_inputs(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import run_256x4_online_r42_lambda06_20261207 as source
    from online_256x4_ablation_20261202 import evaluation_template

    cfg = driver_case(tmp_path, monkeypatch, outcome_lambda=0.6)
    def tiny_parent(directory, destination):
        raw = cfg.to_dict()
        raw["evaluation_anchor"] = cfg.initial_checkpoint
        for key, name in (("greedy", "greedy_cloud_eager_r43"), ("search", "online_search_a_fpu_r37")):
            raw[key + "_evaluation"] = evaluation_template(f"evaluation_{name}.json", cfg.initial_checkpoint, "old")
            raw[key + "_evaluation_every_rounds"] = 6
        return raw

    monkeypatch.setattr(source, "prepare_inputs", tiny_parent)
    script = "scripts/prepare_256x4_variants_20261214.py"
    for arm in ("dual", "relations"):
        dest = tmp_path / arm
        monkeypatch.setattr(sys, "argv", [script, "online", "--arm", arm, "--output", str(dest)])
        runpy.run_path(script, run_name="__main__")
        generated = Config.from_dict(json.loads((dest / "config.json").read_text()))
        check(generated)
        assert generated.outcome_lambda == 0.8 and generated.training_workers == 4
        assert generated.greedy_evaluation_every_rounds == generated.search_evaluation_every_rounds == 1
        assert generated.greedy_evaluation["execution"]["search_workers"] == 14
        assert generated.search_evaluation["execution"]["search_workers"] == 12
        for panel in (generated.greedy_evaluation, generated.search_evaluation):
            assert panel["pairs"] == 2000 and panel["execution"]["total_active_games"] == 4000
        assert (dest / "dual.pt").exists() == (arm == "dual")


def test_prepare_offline_inputs(archived_config, tmp_path, monkeypatch):
    base = tmp_path / "base.json"
    base.write_text(json.dumps(asdict(archived_config)))
    dest = tmp_path / "inputs"
    script = "scripts/prepare_256x4_variants_20261214.py"
    monkeypatch.setattr(sys, "argv", [script, "offline", "--arm", "combined", "--base-config",
                                     str(base), "--output", str(dest)])
    runpy.run_path(script, run_name="__main__")
    cfg = OutcomeOfflineConfig.from_dict(json.loads((dest / "config.json").read_text()))
    assert cfg.model_config["policy_branch"]["structured_policy"]
    assert cfg.model_config["value_branch"]["value_readout"] == "value_token"
    assert cfg.training_workers == 4
    assert replace(cfg, training_workers=archived_config.training_workers,
                   model_config=archived_config.model_config) == archived_config


def test_dual_offline_complete_and_resume(archived_config, tmp_path, monkeypatch, batch):
    import splendor.offline_outcome as entry
    monkeypatch.setattr(entry, "source_identity", lambda *_: {"test": True})
    raw = asdict(archived_config)
    raw.update(model_config=dual_config(V2))
    raw["learner"]["value_learning_rate"] = 3e-5
    cfg = OutcomeOfflineConfig.from_dict(raw)
    full, resumed = tmp_path / "full", tmp_path / "resume"
    run(cfg, full)
    run(cfg, resumed, max_steps_this_session=4)
    run(replace(cfg, training_workers=4), resumed)
    assert_same_checkpoint(full / "checkpoints/final.pt", resumed / "checkpoints/final.pt")
    selection = select_checkpoint(cfg, full, input_preparer=prepare_inputs)
    selected = export_dual_selection(full, selection)
    frozen = load_frozen_actor_critic_checkpoint(Path(selected["checkpoint"]))
    for branch, metric in (("policy", "policy_kl"), ("value", "value_loss")):
        row = min(selection["candidates"], key=lambda x: (x["metrics"][metric], x["step"]))
        source = load_alphazero_checkpoint(row["checkpoint"]).build_model().eval().requires_grad_(False)
        index = 0 if branch == "policy" else 1
        torch.testing.assert_close(frozen(batch)[index], source(batch)[index], atol=0, rtol=0)


def test_contextual_routing_before_bfloat16_cast_and_legacy_config(batch):
    from splendor.features import ACTION_FEATURE_NAMES
    from splendor.structured_policy import ContextualPolicy, StructuredPolicy

    legacy = build_actor_critic(V2 | {"structured_policy": True})
    assert isinstance(legacy.structured_policy, StructuredPolicy)
    model = build_actor_critic(V2).eval().requires_grad_(False)
    head = model.structured_policy
    assert isinstance(head, ContextualPolicy)
    model.configure_inference(precision="bfloat16", fused_entity_ops=False)
    prepared = model._prepare(batch)
    state = model.encode_state(prepared)
    # Give every market slot a known nonzero signal, leaving the actor fixed.
    memory, _ = state
    memory[:, 3:15, 0] = 2
    before = model._actor_logits(prepared, state)
    head.cards.weight[2, 0] = 1
    delta = model._actor_logits(prepared, state) - before
    reserve = prepared.candidate_features[..., ACTION_FEATURE_NAMES.index("type_reserve_market")]
    assert reserve.sum() == 24
    torch.testing.assert_close(delta, 2 * reserve)
    shuffled = replace(prepared, candidate_features=prepared.candidate_features.flip(1),
                       candidate_mask=prepared.candidate_mask.flip(1))
    torch.testing.assert_close(model._actor_logits(shuffled, state), (before + delta).flip(1))


def test_color_v3_offline_checkpoint(archived_config, tmp_path, batch, monkeypatch):
    import splendor.offline_outcome as entry
    monkeypatch.setattr(entry, "source_identity", lambda *_: {"test": True})
    cfg = replace(archived_config, model_config=V3)
    run(cfg, tmp_path / "v3")
    model = load_alphazero_checkpoint(tmp_path / "v3/checkpoints/final.pt").build_model()
    assert model.config.color_v3
    local = model.card_groups.local[0].weight
    action = model.action_groups.projection.weight
    shared = {id(p) for p in model.shared_encoder_parameters()}
    assert id(local) in shared and id(action) not in shared
    scores, value = model(batch)
    for result in (scores[:, 0], value):
        grad, = torch.autograd.grad(result.sum(), local, retain_graph=True)
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0
    grad, = torch.autograd.grad(scores[:, 0].sum(), action, retain_graph=True)
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0
    assert torch.autograd.grad(value.sum(), action, allow_unused=True)[0] is None
    model.eval().requires_grad_(False)
    model.configure_inference(precision="bf16", fused_entity_ops=True)
    scores, value = model(batch)
    assert torch.isfinite(scores).all() and torch.isfinite(value).all()
    torch.testing.assert_close(value, model.value_from_state(decision_state_batch(batch)))
