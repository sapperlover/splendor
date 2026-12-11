"""Collection inference precision, fused entity ops and shared config identity."""

from pathlib import Path

import numpy as np
import pytest
import torch

from splendor.actor_critic import ActorCritic, ActorCriticConfig
from splendor.benchmark_search import fixed_requests
from splendor.entity_attention import EntityAttention, EntityAttentionConfig
from splendor.features import encode_decision, encode_decision_state
from splendor.mcts_policy import MCTSConfig
from splendor.opponent_pool import load_frozen_actor_critic_checkpoint
from splendor.search_inference import (
    CompiledForward, FrozenSearchInference, InferenceConfig, _tf32_enabled,
)
from splendor.selfplay_fast import ExecutionConfig, FastSelfPlayConfig

ROOT = Path(__file__).resolve().parents[1]
R36_CHECKPOINT = ROOT / "runtime/kirameki_256x4_r36_s1024n4_fpu_20261208/checkpoints/final.pt"


def _tf32_state():
    matmul = torch.backends.cuda.matmul
    conv = getattr(torch.backends.cudnn, "conv", None)
    if hasattr(matmul, "fp32_precision") and conv is not None and hasattr(conv, "fp32_precision"):
        return "fp32_precision", matmul.fp32_precision, conv.fp32_precision
    return "allow_tf32", matmul.allow_tf32, torch.backends.cudnn.allow_tf32


def _fast_config(tmp_path: Path, execution: ExecutionConfig) -> FastSelfPlayConfig:
    checkpoint = tmp_path / "weights.pt"
    checkpoint.write_bytes(b"config-validation-only")
    return FastSelfPlayConfig(
        protocol="mcts-selfplay-v2", run_id="precision-unit", round_index=0,
        checkpoint=str(checkpoint), num_games=1, seed=7,
        search_config=MCTSConfig(simulations=1, determinizations=1),
        execution=execution, validation_fraction=0.0,
    )


def _small_entity() -> EntityAttention:
    torch.manual_seed(20261210)
    model = EntityAttention(EntityAttentionConfig(
        hidden=32, heads=4, layers=2, ffn_hidden=64,
        market_relations=True, value_readout="global_players_market"))
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(torch.randn_like(parameter) * 0.02)
    return model.eval().requires_grad_(False)


def _fixed_inputs(count: int = 2):
    requests = [request for _name, request, _trace in fixed_requests()[:count]]
    return ([encode_decision(request) for request in requests],
            [encode_decision_state(request) for request in requests])


def test_execution_shared_fields_keep_old_manifest_identity(tmp_path):
    base = _fast_config(tmp_path, ExecutionConfig())
    raw = base.to_dict()
    for name in ("leaf_cache_rows", "compact_candidate_transport", "fused_entity_ops"):
        assert name not in raw["execution"]
    # ``precision`` predates these fields; keeping it preserves old fingerprints.
    assert raw["execution"]["precision"] == "float32"
    assert FastSelfPlayConfig.from_dict(raw) == base

    enabled = _fast_config(tmp_path, ExecutionConfig(
        backend="native_cuda_pool", workers=1, batch_interface="native",
        native_transport="reused", leaf_cache_rows=24,
        compact_candidate_transport=True, fused_entity_ops=True, precision="bf16"))
    raw = enabled.to_dict()
    assert raw["execution"]["precision"] == "bfloat16"
    assert raw["execution"]["leaf_cache_rows"] == 24
    assert raw["execution"]["compact_candidate_transport"] is True
    assert raw["execution"]["fused_entity_ops"] is True
    assert FastSelfPlayConfig.from_dict(raw) == enabled


def test_execution_precision_and_shared_field_validation():
    for value in ("tf32", "bfloat16", "float16"):
        with pytest.raises(ValueError, match="CUDA backend"):
            ExecutionConfig(backend="batched_cpu", precision=value)
    with pytest.raises(ValueError, match="precision"):
        ExecutionConfig(precision="fast-math")
    with pytest.raises(ValueError, match="fused_entity_ops"):
        ExecutionConfig(fused_entity_ops=1)
    with pytest.raises(ValueError, match="leaf_cache_rows"):
        ExecutionConfig(leaf_cache_rows=1)
    with pytest.raises(ValueError, match="leaf_cache_rows"):
        ExecutionConfig(leaf_cache_rows=-1)
    with pytest.raises(ValueError, match="compact_candidate_transport"):
        ExecutionConfig(compact_candidate_transport=True)
    with pytest.raises(ValueError, match="compact_candidate_transport"):
        ExecutionConfig(compact_candidate_transport=1)
    with pytest.raises(ValueError, match="precision"):
        ExecutionConfig(precision=32)
    ExecutionConfig(backend="native_cuda_pool", workers=1, batch_interface="native",
                    native_transport="reused", leaf_cache_rows=8,
                    compact_candidate_transport=True)


def test_inference_precision_aliases_and_default_serialization():
    assert InferenceConfig().to_dict().get("precision") is None
    assert "fused_entity_ops" not in InferenceConfig().to_dict()
    assert InferenceConfig(precision="fp32").precision == "float32"
    assert InferenceConfig(precision="bf16").precision == "bfloat16"
    assert InferenceConfig(precision="fp16").precision == "float16"
    assert InferenceConfig(precision="tf32").to_dict()["precision"] == "tf32"
    assert InferenceConfig(fused_entity_ops=True).to_dict()["fused_entity_ops"] is True
    with pytest.raises(ValueError, match="precision"):
        InferenceConfig(precision="fp8")
    with pytest.raises(ValueError, match="fused_entity_ops"):
        InferenceConfig(fused_entity_ops="yes")


def test_tf32_context_restores_global_backend_state():
    before = _tf32_state()
    with _tf32_enabled():
        enabled = _tf32_state()
        assert enabled == (before[0], "tf32", "tf32")
    assert _tf32_state() == before


def test_fused_entity_ops_match_fp32_and_leave_checkpoint_keys_unchanged():
    model = _small_entity()
    before = {name: value.detach().clone() for name, value in model.state_dict().items()}
    encoded, states = _fixed_inputs()
    reference = FrozenSearchInference(
        model, device="cpu", config=InferenceConfig(mode="eager"))
    fused = FrozenSearchInference(
        model, device="cpu", config=InferenceConfig(mode="eager", fused_entity_ops=True))

    expected = reference.policy_value_encoded(encoded)
    actual = fused.policy_value_encoded(encoded)
    for (expected_logits, expected_value), (logits, value) in zip(expected, actual):
        np.testing.assert_allclose(logits, expected_logits, rtol=0, atol=3e-5)
        assert abs(value - expected_value) <= 3e-6

    expected_values = reference.value_only_encoded(states)
    actual_values = fused.value_only_encoded(states)
    np.testing.assert_allclose(actual_values, expected_values, rtol=0, atol=3e-6)

    after = model.state_dict()
    assert set(after) == set(before)
    for name in before:
        torch.testing.assert_close(after[name], before[name], rtol=0, atol=0)
    # Merged QKV/KV tensors stay outside the checkpoint namespace.
    assert set(fused.model.state_dict()) == set(before)
    assert fused.model.blocks[0].attention._fused_qkv_weight is not None


def test_compiled_fused_entity_ops_match_fp32_on_cpu(monkeypatch, tmp_path):
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "inductor"))
    original = torch.compile
    compile_calls = []

    def fake_compile(function, **kwargs):
        compile_calls.append(kwargs)
        return original(function, backend="eager", dynamic=kwargs.get("dynamic"))

    monkeypatch.setattr(torch, "compile", fake_compile)
    torch._dynamo.reset()
    try:
        model = _small_entity()
        encoded, states = _fixed_inputs()
        reference = FrozenSearchInference(
            model, device="cpu", config=InferenceConfig())
        compiled = FrozenSearchInference(
            model, device="cpu", config=InferenceConfig(
                mode="compiled", candidate_buckets=(32,), fused_entity_ops=True,
                compile_failure_policy="fail_fast"))
        expected = reference.policy_value_encoded(encoded)
        actual = compiled.policy_value_encoded(encoded)
        for (expected_logits, expected_value), (logits, value) in zip(expected, actual):
            np.testing.assert_allclose(logits, expected_logits, rtol=0, atol=3e-5)
            assert abs(value - expected_value) <= 3e-6
        np.testing.assert_allclose(
            compiled.value_only_encoded(states),
            reference.value_only_encoded(states), rtol=0, atol=3e-6)
        assert compiled.stats.to_dict()["compile"]["compiled_calls"]
        assert compile_calls
        for kwargs in compile_calls:
            assert "mode" not in kwargs
            assert kwargs["options"] == {
                "max_autotune_gemm": True,
                "epilogue_fusion": True,
            }
    finally:
        torch._dynamo.reset()


def test_compiled_fused_native_cudagraph_uses_default_options_only(monkeypatch):
    import torch._inductor

    compile_calls = []

    def fake_compile(function, **kwargs):
        compile_calls.append(kwargs)
        return function

    monkeypatch.setattr(torch, "compile", fake_compile)
    compiled = CompiledForward(
        None, projection=None, buckets=(32,), compile_mode="native-cudagraph",
        batch_buckets=(2,), fused_entity_ops=True)
    compiled._compile("policy_value:32", 32, lambda width, *_tensors: width)

    assert len(compile_calls) == 1
    kwargs = compile_calls[0]
    assert "mode" not in kwargs
    assert kwargs["dynamic"] is False
    expected = torch._inductor.list_mode_options("default", False)
    expected.update({"max_autotune_gemm": True, "epilogue_fusion": True})
    assert kwargs["options"] == expected
    assert "triton.cudagraphs" not in kwargs["options"]


def test_bfloat16_entity_structure_keeps_sensitive_modules_fp32():
    import copy

    from splendor.actor_critic import tensorize_batch
    from splendor.features import collate_encoded_decisions

    model = _small_entity()
    encoded, _states = _fixed_inputs(1)
    half = copy.deepcopy(model)
    half.configure_inference(precision="bfloat16", fused_entity_ops=True)
    assert half.blocks[0].attention.query.weight.dtype == torch.bfloat16
    assert half.blocks[0].attention_norm.weight.dtype == torch.float32
    assert half.actor[1].weight.dtype == torch.float32
    assert half.critic.network[1].weight.dtype == torch.float32
    with torch.inference_mode():
        entities, _valid = half.encode_state(
            tensorize_batch(collate_encoded_decisions(encoded)))
    assert entities.dtype == torch.bfloat16
    assert torch.isfinite(entities).all()


def test_fp32_old_actor_critic_still_runs_and_rejects_unsupported_options():
    torch.manual_seed(31)
    model = ActorCritic(ActorCriticConfig(
        state_hidden=16, actor_hidden=8, critic_hidden=8,
        card_hidden=4, noble_hidden=4)).eval().requires_grad_(False)
    encoded, states = _fixed_inputs(1)
    evaluator = FrozenSearchInference(model, device="cpu", config=InferenceConfig())
    logits, value = evaluator.policy_value_encoded(encoded)[0]
    assert len(logits) == len(encoded[0].candidate_actions)
    assert np.isfinite(value)
    assert isinstance(evaluator.value_only_encoded(states), tuple)
    with pytest.raises(ValueError, match="require an entity attention model"):
        FrozenSearchInference(model, device="cpu",
                              config=InferenceConfig(fused_entity_ops=True))
    with pytest.raises(ValueError, match="requires a CUDA device"):
        FrozenSearchInference(model, device="cpu",
                              config=InferenceConfig(precision="bfloat16"))


@pytest.mark.skipif(not R36_CHECKPOINT.is_file(), reason="real R36 checkpoint is unavailable")
def test_real_r36_checkpoint_small_batch_fp32_and_fused_ops():
    model = load_frozen_actor_critic_checkpoint(R36_CHECKPOINT, device="cpu")
    assert isinstance(model, EntityAttention)
    encoded, states = _fixed_inputs(2)
    reference = FrozenSearchInference(model, device="cpu", config=InferenceConfig())
    fused = FrozenSearchInference(
        model, device="cpu", config=InferenceConfig(fused_entity_ops=True))
    for expected, actual in zip(reference.policy_value_encoded(encoded),
                                fused.policy_value_encoded(encoded)):
        np.testing.assert_allclose(actual[0], expected[0], rtol=0, atol=8e-5)
        assert abs(actual[1] - expected[1]) <= 8e-6
    for expected_value, actual_value in zip(reference.value_only_encoded(states),
                                            fused.value_only_encoded(states)):
        assert abs(actual_value - expected_value) <= 8e-6


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_cuda_precision_modes_fp32_io_and_tf32_isolation():
    model = _small_entity().cuda()
    encoded, states = _fixed_inputs(1)
    reference = FrozenSearchInference(
        model, device="cuda", config=InferenceConfig(mode="eager"))
    expected = reference.policy_value_encoded(encoded)[0]
    expected_value = reference.value_only_encoded(states)[0]

    tf32_before = _tf32_state()
    tf32 = FrozenSearchInference(
        model, device="cuda", config=InferenceConfig(mode="eager", precision="tf32"))
    actual = tf32.policy_value_encoded(encoded)[0]
    assert _tf32_state() == tf32_before
    np.testing.assert_allclose(actual[0], expected[0], rtol=0, atol=2e-2)
    assert abs(actual[1] - expected[1]) <= 2e-3

    for precision, dtype, tolerance in (
            ("bfloat16", torch.bfloat16, 3e-2),
            ("float16", torch.float16, 2e-2)):
        evaluator = FrozenSearchInference(
            model, device="cuda", config=InferenceConfig(mode="eager", precision=precision))
        logits, value = evaluator.policy_value_encoded(encoded)[0]
        state_value = evaluator.value_only_encoded(states)[0]
        assert np.isfinite(logits).all() and np.isfinite(value) and np.isfinite(state_value)
        np.testing.assert_allclose(logits, expected[0], rtol=0, atol=tolerance)
        assert abs(value - expected[1]) <= tolerance
        assert abs(state_value - expected_value) <= tolerance
        assert evaluator.model.blocks[0].attention.query.weight.dtype == dtype
        assert evaluator.model.blocks[0].attention_norm.weight.dtype == torch.float32
        assert evaluator.model.actor[1].weight.dtype == torch.float32
        assert evaluator.model.critic.network[1].weight.dtype == torch.float32
    torch.cuda.synchronize()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_cuda_tf32_native_cudagraph_capture_restores_backend_state():
    from splendor.mcts_policy import MCTSConfig as SearchConfig
    from splendor.native_policy import _default_catalog, _extension, _native_catalog

    model = _small_entity().cuda()
    requests = [request for _name, request, _trace in fixed_requests()[:2]]
    width = max(32, max(len(encode_decision(request).candidate_actions)
                        for request in requests))
    evaluator = FrozenSearchInference(
        model, device="cuda", config=InferenceConfig(
            mode="compiled", candidate_buckets=(width,), batch_buckets=(2,),
            compile_mode="native-cudagraph", compile_failure_policy="fail_fast",
            precision="tf32", native_transport="reused"))
    evaluator.warmup_native((width,), rows=2)
    catalog = _native_catalog(_default_catalog())
    jobs = [_extension().SearchJob(
        catalog, request, SearchConfig(simulations=1, determinizations=1,
                                       root_noise_fraction=0.0),
        500 + index, 12345, False, 0.0) for index, request in enumerate(requests)]
    probe = _extension().NativeBatch(catalog, False, 1, width)
    transfer = evaluator.new_native_transfer(
        state_only=False, capacity=2, width=width,
        float_stride=probe.float_stride(), mask_stride=probe.mask_stride())
    batch = _extension().NativeBatch(
        catalog, False, 2, width, transfer.float_staging, transfer.mask_staging)
    for job in jobs:
        batch.fill(job)
    tf32_before = _tf32_state()
    handle = transfer.begin_policy_value(batch)
    handle.finish()
    assert _tf32_state() == tf32_before
    assert evaluator.stats.native_graph_captures >= 1
    assert evaluator.stats.native_graph_replays >= 1
    assert np.isfinite(transfer.out_numpy[:2]).all()
    torch.cuda.synchronize()
