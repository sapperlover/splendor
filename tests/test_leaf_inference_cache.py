"""Exact bounded leaf-row cache tests and a real spawned owner smoke."""
from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
import torch

from splendor.actor_critic import ActorCritic
from splendor.benchmark_search import fixed_requests
from splendor.features import FEATURE_SCHEMA_VERSION
from splendor.mcts_policy import MCTSConfig
from splendor.multiworker_gpu import collect
from splendor.native_policy import _default_catalog, _extension, _native_catalog
from splendor.opponent_pool import load_frozen_actor_critic_checkpoint
from splendor.ppo import TRAINING_CHECKPOINT_FORMAT_VERSION
from splendor.replay import RULESET_ID
from splendor.search_inference import FrozenSearchInference, InferenceConfig, InferenceStats
from splendor.selfplay_data import game_path, load_game
from splendor.selfplay_fast import ExecutionConfig, FastSelfPlayConfig, _sha256


def _policy_fixture(rows: int = 4) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    state_floats, action_dim, width = 3, 2, 4
    float_stride = state_floats + width * action_dim
    mask_stride = 2 + width
    floats = np.arange(rows * float_stride, dtype=np.float32).reshape(rows, float_stride)
    masks = np.zeros((rows, mask_stride), dtype=np.bool_)
    for row in range(rows):
        masks[row, :2] = (True, False)
    masks[0, 2:5] = (True, True, False)
    if rows > 1:
        masks[1, 2:5] = (True, True, True)
    if rows > 2:
        masks[2, 2:5] = (True, True, False)
        floats[2] = floats[0]
        masks[2] = masks[0]
    if rows > 3:
        masks[3, 2:5] = (True, False, False)
    # Beyond the two live candidates this byte is padding and must not key the row.
    if rows > 2:
        floats[2, state_floats + 2 * action_dim:] = 999.0
    return floats, masks, np.full(rows, width, dtype=np.int32)


def _restore_policy(cache, miss: np.ndarray | None, rows: int, result_width: int = 5) -> np.ndarray:
    output = np.empty((rows, result_width), dtype=np.float32)
    cache.restore_policy_fused(miss, output)
    return output


def test_exact_same_batch_and_existing_hits_restore_original_order():
    native = _extension()
    cache = native.NativeLeafCache(8)
    floats, masks, widths = _policy_fixture()
    original_floats, original_masks = floats.copy(), masks.copy()
    prepared = cache.prepare(floats, masks, widths, 4, 11, 6, 3, 2, 2, 5, "identity-a")
    assert prepared["logical_rows"] == 4
    assert prepared["unique_rows"] == 3
    assert prepared["miss_rows"] == 3
    assert prepared["same_batch_duplicate_rows"] == 1
    miss = np.array([[10, 11, 12, 13, 1], [20, 21, 22, 23, 2], [30, 31, 32, 33, 3]],
                    dtype=np.float32)
    restored = _restore_policy(cache, miss, 4)
    np.testing.assert_array_equal(restored[[0, 2]], miss[[0, 0]])
    np.testing.assert_array_equal(restored[[1, 3]], miss[[1, 2]])

    prepared = cache.prepare(original_floats[:3], original_masks[:3], widths[:3],
                             3, 11, 6, 3, 2, 2, 5, "identity-a")
    assert prepared["miss_rows"] == 0
    assert prepared["same_batch_duplicate_rows"] == 1
    assert prepared["existing_cache_hit_rows"] == 2
    restored = _restore_policy(cache, None, 3)
    np.testing.assert_array_equal(restored[[0, 2]], miss[[0, 0]])
    np.testing.assert_array_equal(restored[1], miss[1])


def test_buffers_require_c_contiguous_float32_and_aabb_compaction_is_stable():
    native = _extension()
    floats, masks, widths = _policy_fixture(2)
    staging = np.zeros((2, 22), dtype=np.float32)
    with pytest.raises(TypeError):
        native.NativeLeafCache(4).prepare(
            staging[:, ::2], masks, widths, 2, 11, 6, 3, 2, 2, 5, "identity-a")

    cache = native.NativeLeafCache(4)
    prepared = cache.prepare(
        np.concatenate((floats[:1], floats[:1], floats[1:], floats[1:])),
        np.concatenate((masks[:1], masks[:1], masks[1:], masks[1:])),
        np.concatenate((widths[:1], widths[:1], widths[1:], widths[1:])),
        4, 11, 6, 3, 2, 2, 5, "identity-a")
    assert prepared["unique_rows"] == 2
    assert prepared["miss_rows"] == 2
    assert prepared["same_batch_duplicate_rows"] == 2

    miss = np.array([[10, 11, 12, 13, 1], [20, 21, 22, 23, 2]], dtype=np.float32)
    with pytest.raises(TypeError):
        cache.restore_policy_fused(miss, np.empty((4, 10), dtype=np.float32)[:, ::2])
    with pytest.raises(TypeError):
        cache.restore_policy_fused(miss.astype(np.float64),
                                   np.empty((4, 5), dtype=np.float32))
    with pytest.raises(TypeError):
        cache.restore_policy_parts(
            np.empty((2, 10), dtype=np.float32)[:, ::2],
            np.array([1, 2], dtype=np.float32), np.empty((4, 5), dtype=np.float32))
    output = np.empty((4, 5), dtype=np.float32)
    cache.restore_policy_fused(miss, output)
    np.testing.assert_array_equal(output, miss[[0, 0, 1, 1]])

    value_cache = native.NativeLeafCache(4)
    value_floats = np.arange(8, dtype=np.float32).reshape(2, 4)
    value_masks = np.zeros((2, 2), dtype=np.bool_)
    value_masks[0, 0] = value_masks[1, 0] = True
    value_masks[1, 1] = True
    value_cache.prepare(value_floats, value_masks, np.zeros(2, dtype=np.int32),
                        2, 4, 2, 4, 2, 0, 1, "value")
    with pytest.raises(TypeError):
        value_cache.restore_value(np.array([7, 9], dtype=np.float32),
                                  np.empty(4, dtype=np.float32)[::2])
    with pytest.raises(TypeError):
        value_cache.restore_value(np.array([7, 9], dtype=np.float64),
                                  np.empty(2, dtype=np.float32))
    values = np.array([7, 9], dtype=np.float32)
    value_output = np.empty(2, dtype=np.float32)
    value_cache.restore_value(values, value_output)
    np.testing.assert_array_equal(value_output, values)


def test_cache_isolates_exact_content_identity_and_width_and_is_bounded():
    native = _extension()
    cache = native.NativeLeafCache(2)
    floats, masks, widths = _policy_fixture(1)
    cache.prepare(floats, masks, widths, 1, 11, 6, 3, 2, 2, 5, "identity-a")
    _restore_policy(cache, np.array([[1, 2, 3, 4, 5]], dtype=np.float32), 1)

    changed = floats.copy()
    changed[0, 0] = np.nextafter(changed[0, 0], np.float32(np.inf))
    prepared = cache.prepare(changed, masks, widths, 1, 11, 6, 3, 2, 2, 5, "identity-a")
    assert prepared["miss_rows"] == 1
    assert prepared["existing_cache_hit_rows"] == 0
    _restore_policy(cache, np.array([[6, 7, 8, 9, 10]], dtype=np.float32), 1)

    prepared = cache.prepare(floats, masks, widths, 1, 11, 6, 3, 2, 2, 5, "identity-b")
    assert prepared["existing_cache_hit_rows"] == 0
    _restore_policy(cache, np.array([[11, 12, 13, 14, 15]], dtype=np.float32), 1)

    narrow = np.array([3], dtype=np.int32)
    prepared = cache.prepare(floats, masks, narrow, 1, 11, 6, 3, 2, 2, 5, "identity-a")
    assert prepared["existing_cache_hit_rows"] == 0
    _restore_policy(cache, np.array([[16, 17, 18, 19, 20]], dtype=np.float32), 1)
    stats = cache.stats()
    assert stats["capacity_rows"] == 2
    assert stats["cached_rows"] == 2


def test_value_only_cache_restores_rows_and_distinguishes_mask_bytes():
    native = _extension()
    cache = native.NativeLeafCache(4)
    floats = np.arange(8, dtype=np.float32).reshape(2, 4)
    masks = np.zeros((2, 2), dtype=np.bool_)
    masks[0] = (True, False)
    masks[1] = (True, True)
    widths = np.zeros(2, dtype=np.int32)
    prepared = cache.prepare(floats, masks, widths, 2, 4, 2, 4, 2, 0, 1, "value")
    assert prepared["miss_rows"] == 2
    output = np.empty(2, dtype=np.float32)
    cache.restore_value(np.array([7.0, 9.0], dtype=np.float32), output)
    np.testing.assert_array_equal(output, [7.0, 9.0])
    prepared = cache.prepare(floats[:1], masks[:1], widths[:1], 1, 4, 2, 4, 2, 0, 1, "value")
    assert prepared["existing_cache_hit_rows"] == 1
    cache.restore_value(None, output[:1])
    np.testing.assert_array_equal(output[:1], [7.0])


_FIXED_CPU_CHECKPOINT = (
    Path(__file__).resolve().parents[1] /
    "runtime/kirameki_256x4_r36_s1024n4_fpu_20261208/checkpoints/final.pt"
)


@pytest.mark.skipif(not _FIXED_CPU_CHECKPOINT.is_file(),
                    reason="local fixed-root checkpoint is unavailable")
def test_fixed_root_real_cpu_forward_runs_only_on_unique_rows():
    torch.set_num_threads(1)
    model = load_frozen_actor_critic_checkpoint(_FIXED_CPU_CHECKPOINT, device="cpu")
    evaluator = FrozenSearchInference(
        model, device="cpu", config=InferenceConfig(mode="eager"))
    native = _extension()
    catalog = _native_catalog(_default_catalog())
    requests = [item[1] for item in fixed_requests()[:2]]
    row_requests = [requests[0], requests[0], requests[1], requests[1]]
    widths = np.array([len(request.legal_actions) for request in row_requests],
                      dtype=np.int32)
    width = int(widths.max())
    probe = native.NativeBatch(catalog, False, 1, width)
    float_stride, mask_stride = probe.float_stride(), probe.mask_stride()
    floats = np.empty((len(row_requests), float_stride), dtype=np.float32)
    masks = np.empty((len(row_requests), mask_stride), dtype=np.bool_)
    batch = native.NativeBatch(catalog, False, len(row_requests), width,
                               floats.reshape(-1), masks.reshape(-1))
    config = MCTSConfig(simulations=2, determinizations=1, root_noise_fraction=0.0)
    for index, request in enumerate(row_requests):
        job = native.SearchJob(catalog, request, config, 0, 123 + index, False, 0.0)
        assert batch.fill(job) == 1
    rows = batch.row_count()
    layout = batch.packed()
    base_float, candidate_elements = next(
        (offset, count) for name, offset, count, _ in layout["float_fields"]
        if name == "candidate_features")
    base_mask = next(offset for name, offset, _, _ in layout["mask_fields"]
                     if name == "candidate_mask")
    action_dim = candidate_elements // width
    cache = native.NativeLeafCache(8)
    prepared = cache.prepare(floats.reshape(-1), masks.reshape(-1), widths, rows,
                             float_stride, mask_stride, base_float, base_mask,
                             action_dim, width + 1, "fixed-root-cpu")
    assert prepared["logical_rows"] == rows
    miss_rows = int(prepared["miss_rows"])
    assert miss_rows < rows

    def arrays_for(row_count: int) -> dict[str, object]:
        values: dict[str, object] = {"feature_schema_version": FEATURE_SCHEMA_VERSION}
        for name, offset, count, shape in layout["float_fields"]:
            view = floats[:row_count, offset:offset + count]
            values[name] = view.reshape((row_count, *shape)) if shape else view.reshape(row_count)
        for name, offset, count, shape in layout["mask_fields"]:
            view = masks[:row_count, offset:offset + count]
            values[name] = view.reshape((row_count, *shape)) if shape else view.reshape(row_count)
        return values

    logits, values = evaluator.policy_value_native(arrays_for(miss_rows))
    assert evaluator.stats.positions == miss_rows
    fused = np.concatenate((logits, values[:, None]), axis=1)
    output = np.empty((rows, width + 1), dtype=np.float32)
    cache.restore_policy_fused(fused, output)
    assert np.isfinite(output).all()
    np.testing.assert_array_equal(output[0], output[1])
    np.testing.assert_array_equal(output[2], output[3])


class _FixedHandle:
    def __init__(self, evaluator, sink, state_only: bool, width: int) -> None:
        self.evaluator, self.sink = evaluator, sink
        self.state_only, self.width = state_only, width

    def done(self) -> bool:
        return False

    def discard(self) -> None:
        pass

    def finish(self) -> None:
        rows = self.sink.row_count()
        if self.state_only:
            self.sink.submit(None, np.zeros(rows, dtype=np.float32))
        else:
            self.sink.submit_fused(np.zeros((rows, self.width + 1), dtype=np.float32))
        self.evaluator.stats.batches += 1
        self.evaluator.stats.positions += rows
        self.evaluator.stats.batch_sizes[rows] += 1


class _FixedTransfer:
    def __init__(self, evaluator, capacity: int, width: int,
                 float_stride: int, mask_stride: int) -> None:
        self.evaluator, self.width = evaluator, width
        self.float_staging = np.empty(capacity * float_stride, dtype=np.float32)
        self.mask_staging = np.empty(capacity * mask_stride, dtype=np.bool_)

    def begin_policy_value(self, sink):
        return _FixedHandle(self.evaluator, sink, False, self.width)

    def begin_value_only(self, sink):
        return _FixedHandle(self.evaluator, sink, True, self.width)


class _FixedOwner:
    device = torch.device("cpu")

    def __init__(self) -> None:
        self.stats = InferenceStats(config={"mode": "fixed"})

    def warmup_native(self, widths):
        return 0.0

    def new_native_transfer(self, *, state_only, capacity, width, float_stride, mask_stride):
        return _FixedTransfer(self, capacity, width, float_stride, mask_stride)


def _checkpoint(path: Path) -> Path:
    model = ActorCritic()
    torch.save({
        "format_version": TRAINING_CHECKPOINT_FORMAT_VERSION,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "metadata": {"rules_version": RULESET_ID},
        "model_config": asdict(model.config),
        "model_state_dict": model.state_dict(),
    }, path)
    return path


def _config(checkpoint: Path) -> FastSelfPlayConfig:
    return FastSelfPlayConfig(
        protocol="mcts-selfplay-v2", run_id="leaf-cache-unit", round_index=0,
        checkpoint=str(checkpoint), num_games=3, seed=43434,
        search_config=MCTSConfig(
            simulations=3, determinizations=3, seed=9931,
            root_noise_fraction=0.0, dirichlet_alpha=0.3,
            fold_forced_phases=True, max_simulation_transitions=128),
        execution=ExecutionConfig(
            backend="native_cuda_pool", workers=1, engine_mode="fast",
            batch_interface="native", max_batch_size=2,
            active_games_per_worker=2, search_workers=3, total_active_games=2,
            local_microbatch=2, shared_slots=2, shared_candidate_width=128,
            max_batch_wait_ms=1, pipeline_slots=2,
            inference_mode="compiled", batch_buckets=(2,)),
        validation_fraction=0.0,
    )


def _with_cache_rows(config: FastSelfPlayConfig, rows: int) -> FastSelfPlayConfig:
    return replace(config, execution=replace(config.execution, leaf_cache_rows=rows))


def test_spawned_pool_cache_preserves_games_and_reduces_forward_rows(tmp_path: Path):
    checkpoint = _checkpoint(tmp_path / "weights.pt")
    base = _config(checkpoint)
    baseline_root = tmp_path / "baseline"
    cached_root = tmp_path / "cached"
    baseline_results, baseline = collect(
        _with_cache_rows(base, 0), baseline_root, (0, 1, 2), "leaf-cache",
        _sha256(checkpoint), evaluator=_FixedOwner())
    cached_results, cached = collect(
        _with_cache_rows(base, 4096), cached_root, (0, 1, 2), "leaf-cache",
        _sha256(checkpoint), evaluator=_FixedOwner())

    assert sum(len(item["completed"]) for item in baseline_results) == 3
    assert sum(len(item["completed"]) for item in cached_results) == 3
    assert baseline["leaf_cache"]["enabled"] is False
    cache = cached["leaf_cache"]
    assert cache["enabled"] is True
    assert cache["logical_rows"] > cache["physical_rows"]
    assert cache["physical_rows"] == cached["inference"]["logical_model_positions"]
    assert (cache["physical_rows"] + cache["same_batch_duplicate_rows"] +
            cache["existing_cache_hit_rows"] == cache["logical_rows"])
    assert cache["graph_rows"] >= cache["physical_rows"]
    assert cache["graph_padding_rows"] == cache["graph_rows"] - cache["physical_rows"]
    assert cache["graph_padding_rows"] > 0

    for game_id in range(3):
        actual, actual_metadata = load_game(game_path(cached_root, game_id))
        expected, expected_metadata = load_game(game_path(baseline_root, game_id))
        assert actual_metadata["trace"] == expected_metadata["trace"]
        for name in ("root_visit_counts", "simulation_budgets", "policy_target",
                     "chosen_candidate_index", "per_world_root_visit_counts"):
            np.testing.assert_array_equal(actual[name], expected[name], err_msg=name)
