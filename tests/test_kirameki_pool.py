"""Tests for native PyTorch ONNX Kirameki executor and unified multi-worker pool."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

from splendor.actor_critic import ActorCritic, ActorCriticConfig
from splendor.evaluation import (
    FixedEvaluationConfig,
    SerializablePolicySpec,
    run_fixed_evaluation,
)
from splendor.features import FEATURE_SCHEMA_VERSION
from splendor.kirameki_engine import KiramekiEngineBridge, settings_from_mapping
from splendor.kirameki_onnx_torch import KiramekiTorchEvaluator
from splendor.ppo import TRAINING_CHECKPOINT_FORMAT_VERSION
from splendor.replay import RULESET_ID

pytest.importorskip("splendor._native_search")

ROOT = Path(__file__).resolve().parent.parent
ENGINE_DIR = ROOT / "runtime" / "kirameki_engine_20261208"


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("kirameki_pool_ckpt") / "tiny.pt"
    with torch.random.fork_rng():
        torch.manual_seed(42)
        model = ActorCritic(
            ActorCriticConfig(
                card_hidden=8,
                noble_hidden=8,
                state_hidden=16,
                actor_hidden=16,
                critic_hidden=16,
            )
        ).eval()
    torch.save(
        {
            "format_version": TRAINING_CHECKPOINT_FORMAT_VERSION,
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "metadata": {"rules_version": RULESET_ID},
            "model_config": asdict(model.config),
            "model_state_dict": model.state_dict(),
        },
        path,
    )
    return path


def test_kirameki_pool_config_templates_parse():
    for name in (
        "pool_boshen_s800n1_2000pairs.json",
        "pool_boshen_greedy_2000pairs.json",
        "pool_phoenix_greedy_2000pairs.json",
        "pool_phoenix_s20000_500pairs.json",
    ):
        raw = json.loads((ROOT / "configs" / "kirameki" / name).read_text(encoding="utf-8"))
        cfg = FixedEvaluationConfig.from_dict(raw)
        assert cfg.workers == 1
        assert cfg.policy_b.kind == "kirameki"
        assert cfg.policy_b.kirameki["backend"] == "torch_cuda"


@pytest.mark.parametrize(
    "level_id,onnx_rel",
    [
        ("bga1000-v5", "engine/h128l3_long100k.d6d7f012ff.onnx"),
        ("phoenix-v1", "engine/h384l8_v4v5.9d2be2d02e.onnx"),
    ],
)
def test_onnx_torch_matches_cpu_and_legal_softmax(level_id: str, onnx_rel: str):
    onnx_path = ENGINE_DIR / onnx_rel
    if not onnx_path.exists():
        pytest.skip(f"missing {onnx_path}")
    ev_cpu = KiramekiTorchEvaluator(onnx_path, device="cpu", compile_mode=None)
    rng = np.random.default_rng(123)
    states = rng.standard_normal((4, 316)).astype(np.float32)
    logits, value = ev_cpu.evaluate_raw(states)
    assert logits.shape == (4, 3049)
    assert value.shape == (4,)
    assert np.all(np.isfinite(logits)) and np.all(np.isfinite(value))

    legal_ids = np.array([0, 5, 17, 100, 1, 2, 3, 200, 300, 10, 20, 30, 40], dtype=np.int32)
    offsets = np.array([0, 4, 7, 9, 13], dtype=np.int32)
    priors, val2 = ev_cpu.evaluate_legal(states, legal_ids, offsets, return_logits=False)
    leg_logits, _ = ev_cpu.evaluate_legal(states, legal_ids, offsets, return_logits=True)
    assert np.allclose(value, val2, atol=1e-6)
    for r in range(4):
        s, e = int(offsets[r]), int(offsets[r + 1])
        expected_l = logits[r, legal_ids[s:e]]
        assert np.allclose(leg_logits[s:e], expected_l, atol=1e-6)
        ex = np.exp(expected_l - expected_l.max())
        assert np.allclose(priors[s:e], ex / ex.sum(), atol=1e-6)

    if torch.cuda.is_available():
        ev_cuda = KiramekiTorchEvaluator(
            onnx_path, device="cuda", batch_buckets=(4, 16), compile_mode="cudagraph"
        )
        c_logits, c_val = ev_cuda.evaluate_raw(states)
        assert float(np.max(np.abs(c_logits - logits))) < 1e-4
        assert float(np.max(np.abs(c_val - value))) < 1e-5
        c_priors, c_val2 = ev_cuda.evaluate_legal(states, legal_ids, offsets, return_logits=False)
        assert float(np.max(np.abs(c_priors - priors))) < 1e-5
        assert float(np.max(np.abs(c_val2 - val2))) < 1e-5


def test_pool_greedy_matches_wasm_and_resumes(tmp_path: Path, tiny_checkpoint: Path):
    if not (ENGINE_DIR / "manifest.json").exists():
        pytest.skip("Kirameki assets missing")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    backend = "torch_cuda" if device == "cuda" else "torch_cpu"

    out_pool = tmp_path / "pool_greedy" / "summary.json"
    cfg_pool = FixedEvaluationConfig(
        policy_a=SerializablePolicySpec.greedy_checkpoint("tiny_greedy", tiny_checkpoint),
        policy_b=SerializablePolicySpec(
            name="boshen_greedy",
            kind="kirameki",
            kirameki={
                "engine_dir": str(ENGINE_DIR),
                "level_id": "bga1000-v5",
                "backend": backend,
                "ponder_mode": "disabled",
                "mode": "greedy",
                "active_games": 4,
                "pool_workers": 2,
                "inference_batch_size": 16,
                "kirameki_compile_mode": "cudagraph" if device == "cuda" else None,
            },
        ),
        game_seeds=(2026122100, 2026122101),
        workers=1,
        device=device,
        bootstrap_resamples=0,
    )
    summary_pool = run_fixed_evaluation(cfg_pool, out_pool).summary
    assert summary_pool["passed"] is True
    assert summary_pool["completed_pairs"] == 2
    assert summary_pool["valid_games"] == 4
    assert summary_pool["policy_a_stats"]["simulations"] == 0
    assert summary_pool["policy_b_stats"]["simulations"] == 0

    # Compare move-for-move against original wasm_cpu batched greedy!
    out_ref = tmp_path / "ref_greedy" / "summary.json"
    cfg_ref = FixedEvaluationConfig(
        policy_a=SerializablePolicySpec.greedy_checkpoint("tiny_greedy", tiny_checkpoint),
        policy_b=SerializablePolicySpec(
            name="boshen_greedy",
            kind="kirameki",
            kirameki={
                "engine_dir": str(ENGINE_DIR),
                "level_id": "bga1000-v5",
                "backend": "wasm_cpu",
                "ponder_mode": "disabled",
                "mode": "greedy",
                "active_games": 4,
                "inference_batch_size": 16,
            },
        ),
        game_seeds=(2026122100, 2026122101),
        workers=1,
        device="cpu",
        bootstrap_resamples=0,
    )
    summary_ref = run_fixed_evaluation(cfg_ref, out_ref).summary
    assert summary_ref["passed"] is True
    for p_idx in range(2):
        for g_idx in range(2):
            assert (
                summary_pool["pairs"][p_idx]["games"][g_idx]["kirameki"]["site_moves"]
                == summary_ref["pairs"][p_idx]["games"][g_idx]["kirameki"]["site_moves"]
            )

    # Verify --resume skips completed pairs without altering logs
    games_dir = out_pool.parent / f"{out_pool.name}.games"
    before_hashes = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(games_dir.glob("pair-*.jsonl"))
    }
    resumed = run_fixed_evaluation(cfg_pool, out_pool, resume=True).summary
    assert resumed["completed_pairs"] == 2
    after_hashes = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(games_dir.glob("pair-*.jsonl"))
    }
    assert before_hashes == after_hashes


@pytest.mark.parametrize(
    "level_id,sims,leaf_batch",
    [
        ("bga1000-v5", 16, 8),
        ("phoenix-v1", 64, 64),
    ],
)
def test_pool_turn_search_smoke_both_levels(
    tmp_path: Path, tiny_checkpoint: Path, level_id: str, sims: int, leaf_batch: int
):
    if not (ENGINE_DIR / "manifest.json").exists():
        pytest.skip("Kirameki assets missing")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    backend = "torch_cuda" if device == "cuda" else "torch_cpu"

    out = tmp_path / f"pool_{level_id}" / "summary.json"
    cfg = FixedEvaluationConfig(
        policy_a=SerializablePolicySpec.mcts_checkpoint(
            "tiny_mcts",
            tiny_checkpoint,
            search_backend="native",
            search_config={
                "simulations": 8,
                "determinizations": 1,
                "fpu_reduction": 0.3,
                "c_puct": 1.0,
                "root_noise_fraction": 0.0,
                "seed": 77,
            },
        ),
        policy_b=SerializablePolicySpec(
            name=f"kirameki_{level_id}",
            kind="kirameki",
            kirameki={
                "engine_dir": str(ENGINE_DIR),
                "level_id": level_id,
                "backend": backend,
                "ponder_mode": "disabled",
                "mode": "turn_search",
                "active_games": 4,
                "pool_workers": 2,
                "local_microbatch": 16,
                "local_max_batch_size": 32,
                "inference_batch_size": max(64, leaf_batch * 2),
                "kirameki_compile_mode": "cudagraph" if device == "cuda" else None,
                "tuning": {
                    level_id: {
                        "mateProbeMs": 0,
                        "simulations": sims,
                        "leafBatch": leaf_batch,
                    }
                },
            },
        ),
        game_seeds=(2026122100, 2026122101),
        workers=1,
        device=device,
        bootstrap_resamples=0,
    )
    summary = run_fixed_evaluation(cfg, out).summary
    assert summary["passed"] is True
    assert summary["completed_pairs"] == 2
    assert summary["valid_games"] == 4
    assert summary["policy_b_stats"]["mate_probe_calls"] == 0
    assert summary["policy_b_stats"]["search_decisions"] > 0
    assert summary["policy_b_stats"]["simulations"] == (
        sims * summary["policy_b_stats"]["search_decisions"]
    )
    assert summary["policy_a_stats"]["simulations"] == (
        8 * summary["policy_a_stats"]["searchable_decisions"]
    )
