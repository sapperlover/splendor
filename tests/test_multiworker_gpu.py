"""Real spawned search and shared slot tests with a deterministic owner."""
from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path
import uuid

import numpy as np
import pytest
import torch

from splendor.actor_critic import ActorCritic
from splendor.benchmark_search import fixed_requests
from splendor.features import FEATURE_SCHEMA_VERSION
from splendor.mcts_policy import MCTSConfig
from splendor.multiworker_gpu import SlotNames, _Slot, collect
from splendor.native_policy import _default_catalog, _extension, _native_catalog
from splendor.ppo import TRAINING_CHECKPOINT_FORMAT_VERSION
from splendor.replay import RULESET_ID
from splendor.search_inference import FixedValueSearchInference, InferenceStats
from splendor.selfplay_data import game_path, load_game
from splendor.selfplay_fast import (
    ExecutionConfig, FastSelfPlayConfig, _GameSession, _TurnLimitReached, _collect_group, _sha256,
)


class _FixedHandle:
    def __init__(self, evaluator, sink, state_only, width):
        self.evaluator = evaluator
        self.sink = sink
        self.state_only = state_only
        self.width = width

    def done(self):
        return False  # keep it in flight until the other bank is prepared

    def discard(self):
        pass

    def finish(self):
        rows = self.sink.row_count()
        if self.state_only:
            self.sink.submit(None, np.zeros(rows, dtype=np.float32))
        else:
            self.sink.submit_fused(np.zeros((rows, self.width + 1), dtype=np.float32))
        stats = self.evaluator.stats
        stats.batches += 1
        stats.positions += rows
        stats.batch_sizes[rows] += 1


class _FixedTransfer:
    def __init__(self, evaluator, capacity, width, float_stride, mask_stride):
        self.evaluator = evaluator
        self.width = width
        self.float_staging = np.empty(capacity * float_stride, dtype=np.float32)
        self.mask_staging = np.empty(capacity * mask_stride, dtype=np.bool_)

    def begin_policy_value(self, sink):
        return _FixedHandle(self.evaluator, sink, False, self.width)

    def begin_value_only(self, sink):
        return _FixedHandle(self.evaluator, sink, True, self.width)


class _FixedOwner:
    device = torch.device("cpu")

    def __init__(self):
        self.stats = InferenceStats(config={"mode": "fixed"})

    def new_native_transfer(self, *, state_only, capacity, width, float_stride, mask_stride):
        return _FixedTransfer(self, capacity, width, float_stride, mask_stride)


class _TruncatedOriginalSession(_GameSession):
    def ensure_job(self):
        if self.game_id == 0 and self.seed_attempt == 0:
            raise _TurnLimitReached("forced original-attempt truncation")
        super().ensure_job()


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


def _config(checkpoint: Path, *, backend="native_cuda_pool", games=3, workers=3,
            active=2, batch=2, micro=2, slots=2, simulations=3, determinizations=2):
    return FastSelfPlayConfig(
        protocol="mcts-selfplay-v2", run_id="pool-unit", round_index=0,
        checkpoint=str(checkpoint), num_games=games, seed=43434,
        search_config=MCTSConfig(
            simulations=simulations, determinizations=determinizations,
            seed=9931, root_noise_fraction=0.25, dirichlet_alpha=0.3,
            fold_forced_phases=True, max_simulation_transitions=128),
        execution=ExecutionConfig(
            backend=backend, workers=1, engine_mode="fast", batch_interface="native",
            max_batch_size=batch, active_games_per_worker=active,
            search_workers=workers, total_active_games=active,
            local_microbatch=micro, shared_slots=slots, shared_candidate_width=128,
            max_batch_wait_ms=1),
        validation_fraction=0.0,
    )


def test_shared_layout_multiple_real_rows_and_padding():
    catalog = _native_catalog(_default_catalog())
    requests = [item[1] for item in fixed_requests()[:2]]
    jobs = [_extension().SearchJob(catalog, request, MCTSConfig(
        simulations=2, determinizations=1, root_noise_fraction=0.0),
        123 + index, 101, False, 0.0) for index, request in enumerate(requests)]
    src_probe = _extension().NativeBatch(catalog, False, 1, 32)
    dst_probe = _extension().NativeBatch(catalog, False, 1, 48)
    tag = f"spgpu_test_{uuid.uuid4().hex}"
    names = SlotNames(tag + "_f", tag + "_m", tag + "_r",
                      2 * src_probe.float_stride(), 2 * src_probe.mask_stride(), 2 * 33)
    slot = _Slot(names, create=True)
    try:
        batch = _extension().NativeBatch(catalog, False, 2, 32, slot.floats, slot.masks)
        assert sum(batch.fill(job) for job in jobs) == 2
        original = batch.arrays()
        dest = _FixedTransfer(_FixedOwner(), 2, 48, dst_probe.float_stride(), dst_probe.mask_stride())
        layout = dst_probe.packed()
        _extension().gather_packed_rows(
            slot.floats, slot.masks, dest.float_staging, dest.mask_staging, 0, 0, 2,
            src_probe.float_stride(), src_probe.mask_stride(),
            dst_probe.float_stride(), dst_probe.mask_stride())
        float_rows = dest.float_staging.reshape(2, dst_probe.float_stride())
        mask_rows = dest.mask_staging.reshape(2, dst_probe.mask_stride())
        for name, offset, count, shape in layout["float_fields"]:
            actual = float_rows[:, offset:offset + count].reshape(2, *shape)
            expected = np.asarray(original[name])
            np.testing.assert_array_equal(actual[:, :expected.shape[1]] if name == "candidate_features" else actual,
                                          expected)
            if name == "candidate_features":
                assert not actual[:, 32:].any()
        for name, offset, count, shape in layout["mask_fields"]:
            actual = mask_rows[:, offset:offset + count].reshape(2, *shape)
            expected = np.asarray(original[name])
            np.testing.assert_array_equal(actual[:, :expected.shape[1]] if name == "candidate_mask" else actual,
                                          expected)
            if name == "candidate_mask":
                assert not actual[:, 32:].any()
        del original, batch
    finally:
        slot.close()
        slot.unlink()


def test_native_dispatch_preserves_split_offsets_and_checks_padded_logits():
    dispatch = _extension().dispatch_packed_rows
    output = np.arange(20, dtype=np.float32).reshape(4, 5)
    results = np.full(12, -1, dtype=np.float32)
    assert dispatch(output, results, 1, 2, 2, 4, 2) == -1
    np.testing.assert_array_equal(results, [-1, -1, -1, -1, -1, -1, 5, 6, 9, 10, 11, 14])
    output[2, 3] = np.inf  # Checked although it is a padded logit for this worker.
    assert dispatch(output, results, 1, 0, 2, 4, 2) == 2
    values = np.array([0, 1, np.nan], dtype=np.float32)
    assert dispatch(values, results, 1, 0, 2, 0, 0) == 2


def test_parallel_archive_validation_reuses_current_manifest_and_checks_stamp(tmp_path, monkeypatch):
    from splendor import alphazero_replay
    from splendor.alphazero_replay import ReplayRun, build_replay_index
    from splendor.search_training import SearchBudgetRandomization
    from splendor.selfplay_data import VerifiedCollection
    from splendor.selfplay_fast import generate, validate_run

    root = tmp_path / "run"
    cfg = replace(
        _config(_checkpoint(tmp_path / "model.pt"), backend="native_cpu", games=2, simulations=8),
        budget_randomization=SearchBudgetRandomization(low_simulations=4),
    )
    verified = VerifiedCollection()
    generate(cfg, root, validation_workers=2, verified=verified)
    serial = validate_run(root, replay=True)
    parallel = generate(cfg, root, resume=True, validation_workers=2, verified=verified)
    assert parallel["validation_workers"] == 2
    for key in ("samples", "policy_samples", "simulations", "p0_wins", "p1_wins", "draws",
                "low_budget_decisions", "full_budget_decisions"):
        assert serial[key] == parallel[key]
    run = ReplayRun(cfg.round_index, cfg.run_id, root)
    expected = build_replay_index([run], max_games=2, validation_workers=2).games

    def unexpected_read(*args):
        pytest.fail("replay indexing reopened an already verified NPZ")

    monkeypatch.setattr(alphazero_replay, "_read_game_metadata", unexpected_read)
    monkeypatch.setattr(alphazero_replay, "load_game", unexpected_read)
    assert build_replay_index([run], max_games=2, verified=verified).games == expected
    expected[0].path.touch()
    with pytest.raises(ValueError, match="archive changed after validation"):
        build_replay_index([run], max_games=2, verified=verified)
    with np.load(expected[0].path, allow_pickle=False) as archive:
        invalid = {key: archive[key] for key in archive.files}
    invalid["candidate_features"][0, 0] = np.nan
    np.savez_compressed(expected[0].path, **invalid)
    with pytest.raises(ValueError, match="nonfinite candidate features"):
        validate_run(root, validation_workers=2, verified=verified)
    assert verified.manifest is None and not verified.archives


def test_pool_replaces_only_truncated_seed_and_validates_resume(tmp_path):
    import json

    from splendor.selfplay_fast import _atomic_json, _game_seed, build_manifest, generate

    cfg = _config(_checkpoint(tmp_path / "model.pt"), games=2, active=2, simulations=2, determinizations=1)
    root = tmp_path / "pool"
    manifest = build_manifest(cfg)
    _atomic_json(root / "manifest.json", manifest)
    collect(cfg, root, (0, 1), manifest["semantic_fingerprint"], manifest["checkpoint_identity"]["sha256"],
            evaluator=_FixedOwner(), session_factory=_TruncatedOriginalSession, retry_attempts={})

    summary = generate(cfg, root, resume=True, validation_workers=2)
    assert summary["completed_games"] == 2
    assert summary["turn_limit_retries"] == summary["turn_limit_recovered_games"] == 1
    _, replacement = load_game(game_path(root, 0))
    _, ordinary = load_game(game_path(root, 1))
    assert replacement["game_seed_attempt"] == 1 and replacement["game_seed"] == _game_seed(cfg, 0, 1)
    assert "game_seed_attempt" not in ordinary and ordinary["game_seed"] == _game_seed(cfg, 1)
    assert replacement["status"] == ordinary["status"] == "natural_terminal"
    log = root / "turn_limit_retries" / "game-000000.json"
    original = json.loads(log.read_text())
    assert original["attempts"][0]["scene"]["game_seed"] == _game_seed(cfg, 0)
    assert original["attempts"][0]["next_game_seed"] == replacement["game_seed"]
    log.unlink()
    # Losing the retry log makes the replacement seed unattributable.  The
    # resume scan must quarantine that archive and re-collect the game rather
    # than failing the whole run or silently keeping unverifiable metadata.
    from splendor.selfplay_fast import _cleanup_and_scan_committed, _retry_attempts
    attempts = _retry_attempts(root, cfg, manifest["semantic_fingerprint"])
    complete, _, _ = _cleanup_and_scan_committed(root, cfg, manifest, attempts)
    assert set(complete) == {1}
    assert list((root / "games" / ".corrupt_quarantine").glob("game-000000.npz.*.corrupt"))


def test_nonpool_resumes_a_seed_logged_before_retry_started(tmp_path, monkeypatch):
    from splendor import selfplay_fast

    cfg = _config(_checkpoint(tmp_path / "model.pt"), backend="native_cpu", games=2,
                  active=2, simulations=2, determinizations=1)
    root = tmp_path / "serial"
    monkeypatch.setattr(selfplay_fast, "_GameSession", _TruncatedOriginalSession)
    record = selfplay_fast._record_turn_limit

    def interrupt_after_record(*args, **kwargs):
        record(*args, **kwargs)
        raise InterruptedError("stop after durable retry log")

    monkeypatch.setattr(selfplay_fast, "_record_turn_limit", interrupt_after_record)
    with pytest.raises(InterruptedError, match="durable retry log"):
        selfplay_fast.generate(cfg, root, retry_turn_limits=True)
    monkeypatch.setattr(selfplay_fast, "_record_turn_limit", record)
    summary = selfplay_fast.generate(cfg, root, resume=True, retry_turn_limits=True, validation_workers=2)
    assert summary["completed_games"] == 2
    assert summary["turn_limit_retries"] == summary["turn_limit_recovered_games"] == 1
    _, metadata = load_game(game_path(root, 0))
    assert metadata["game_seed_attempt"] == 1


@pytest.mark.parametrize("pipeline_slots", [1, 2])
def test_spawned_pool_matches_single_worker_fixed_evaluator(tmp_path, pipeline_slots):
    from dataclasses import replace
    checkpoint = _checkpoint(tmp_path / "weights.pt")
    pool = _config(checkpoint, games=3, workers=3, active=2, batch=2,
                   micro=2, slots=2, simulations=3, determinizations=2)
    pool = replace(pool, execution=replace(pool.execution, pipeline_slots=pipeline_slots))
    reference = _config(checkpoint, backend="native_cpu", games=3, workers=1, active=2,
                        batch=2, simulations=3, determinizations=2)
    pooled_root = tmp_path / "pooled"
    reference_root = tmp_path / "reference"
    results, owner = collect(pool, pooled_root, (0, 1, 2), "controlled", _sha256(checkpoint),
                             evaluator=_FixedOwner())
    _collect_group(reference, reference_root, (0, 1, 2), "controlled", _sha256(checkpoint),
                   evaluator=FixedValueSearchInference())
    assert sum(len(item["completed"]) for item in results) == 3
    assert owner["actual_search_workers"] == 2
    assert owner["actual_active_limit"] == 2
    assert owner["inference"]["physical_model_batches"] > 0
    assert set(game_id for worker in owner["workers"] for game_id in worker["game_ids"]) == {0, 1, 2}
    for game_id in range(3):
        actual, actual_metadata = load_game(game_path(pooled_root, game_id))
        expected, expected_metadata = load_game(game_path(reference_root, game_id))
        assert actual_metadata["trace"] == expected_metadata["trace"]
        for name in ("root_visit_counts", "simulation_budgets", "policy_target",
                     "chosen_candidate_index", "per_world_root_visit_counts"):
            np.testing.assert_array_equal(actual[name], expected[name], err_msg=name)


@pytest.mark.parametrize("widening", [None, {"k": 0.25, "alpha": 0.5}])
def test_chance_selfplay_pool_matches_reference_and_records_diagnostics(tmp_path, widening):
    from dataclasses import replace
    checkpoint = _checkpoint(tmp_path / "weights.pt")
    pool = replace(_config(checkpoint, games=2, workers=2, active=2, simulations=5, determinizations=1),
                   search_backend="native_chance", chance_widening=widening, record_search_diagnostics=True)
    reference = replace(pool, execution=replace(pool.execution, backend="native_cpu"))
    collect(pool, tmp_path / "pool", (0, 1), "chance", _sha256(checkpoint), evaluator=_FixedOwner())
    _collect_group(reference, tmp_path / "reference", (0, 1), "chance", _sha256(checkpoint),
                   evaluator=FixedValueSearchInference())
    for gid in (0, 1):
        actual, meta = load_game(game_path(tmp_path / "pool", gid))
        expected, expected_meta = load_game(game_path(tmp_path / "reference", gid))
        assert meta["trace"] == expected_meta["trace"]
        for name in ("root_visit_counts", "policy_target", "chosen_candidate_index"):
            np.testing.assert_array_equal(actual[name], expected[name])
        assert len(meta["search_diagnostics"]) == meta["decision_count"]
        for row, reference_row in zip(meta["search_diagnostics"], expected_meta["search_diagnostics"]):
            for key in ("simulations", "tree_depth_sum", "terminal_hits"):
                assert row["stats"][key] == reference_row["stats"][key]
            assert row["chance"]["root_hidden_samples"] == row["stats"]["simulations"]


def test_chance_selfplay_config_identity_and_invalid_combinations(tmp_path):
    from dataclasses import replace
    from splendor.selfplay_fast import build_manifest
    base = _config(_checkpoint(tmp_path / "weights.pt"), determinizations=1)
    raw = base.to_dict()
    assert not ({"search_backend", "chance_widening", "record_search_diagnostics"} & raw.keys())
    assert FastSelfPlayConfig.from_dict(raw) == base
    chance = replace(base, search_backend="native_chance", chance_widening={"k": .25, "alpha": .5})
    assert FastSelfPlayConfig.from_dict(chance.to_dict()) == chance
    assert build_manifest(base)["semantic_fingerprint"] != build_manifest(chance)["semantic_fingerprint"]
    assert build_manifest(chance)["versions"]["search"] == "sampled-chance-pw-puct-native-v1"
    with pytest.raises(ValueError, match="determinizations=1"):
        replace(chance, search_config=MCTSConfig(simulations=5, determinizations=2))
    with pytest.raises(ValueError, match="requires native_chance"):
        replace(base, chance_widening={"k": .25, "alpha": .5})
    with pytest.raises(ValueError, match="native execution"):
        replace(chance, execution=ExecutionConfig())


@pytest.mark.parametrize("workers,active,games,batch", [
    (1, 1, 2, 3), (3, 7, 8, 5), (3, 7, 3, 5), (4, 2, 2, 3),
])
def test_generic_worker_and_active_limits(tmp_path, workers, active, games, batch):
    checkpoint = _checkpoint(tmp_path / "weights.pt")
    config = _config(checkpoint, games=games, workers=workers, active=active,
                     batch=batch, micro=2, simulations=1, determinizations=1)
    results, owner = collect(config, tmp_path / "games", tuple(range(games)),
                             "controlled", _sha256(checkpoint), evaluator=_FixedOwner())
    assert sum(len(item["completed"]) for item in results) == games
    assert owner["actual_search_workers"] == min(workers, active, games)
    assert owner["actual_active_limit"] == min(active, games)
    assert sum(item["peak_active_games"] for item in results) <= min(active, games)


def test_workers_pad_shared_writes_to_candidate_buckets_for_contiguous_owner_gather(tmp_path):
    from splendor.multiworker_gpu import _batch_trigger

    checkpoint = _checkpoint(tmp_path / "weights.pt")
    config = _config(checkpoint, games=3, workers=3, active=3, batch=4,
                     micro=4, slots=2, simulations=2, determinizations=1)
    config = replace(config, execution=replace(
        config.execution, candidate_buckets=(16, 32, 48, 64)))
    _, owner = collect(config, tmp_path / "games", (0, 1, 2), "aligned",
                       _sha256(checkpoint), evaluator=_FixedOwner())

    widths = {
        int(width)
        for worker in owner["worker_row_statistics"]
        for width in worker["descriptor_width_rows"]
    }
    assert widths <= {0, 16, 32, 48, 64, 128}
    assert owner["owner_gather_contiguous_parts"] > 0
    # Mixed compiled bucket widths (e.g. 48 + 64) must still coalesce into a full
    # batch immediately instead of stalling on max_batch_wait_ms.
    mixed_pending = [
        {"event": ("batch", (0, 0, 1, 128, "policy", 64, 0)), "offset": 0, "completed": 0},
        {"event": ("batch", (1, 0, 1, 128, "policy", 48, 0)), "offset": 0, "completed": 0},
        {"event": ("batch", (2, 0, 1, 128, "policy", 48, 0)), "offset": 0, "completed": 0},
        {"event": ("batch", (3, 0, 1, 128, "policy", 48, 0)), "offset": 0, "completed": 0},
    ]
    assert _batch_trigger(mixed_pending, {0, 1, 2, 3}, {}, 500, 64, 0.0, 1.0) == "full"


def test_fourteen_worker_pool_starts_and_completes_controlled_games(tmp_path):
    checkpoint = _checkpoint(tmp_path / "weights.pt")
    games = tuple(range(14))
    config = _config(checkpoint, games=len(games), workers=14, active=len(games),
                     batch=7, micro=2, slots=1, simulations=1, determinizations=1)
    results, owner = collect(config, tmp_path / "games", games, "pool14",
                             _sha256(checkpoint), evaluator=_FixedOwner())
    assert owner["actual_search_workers"] == 14
    assert 0 < sum(worker["peak_active_games"] for worker in results) <= 14
    assert {game["game_id"] for worker in results for game in worker["completed"]} == set(games)


def test_full_round_admission_is_independent_of_gpu_batch_limit(tmp_path, monkeypatch):
    checkpoint = _checkpoint(tmp_path / "weights.pt")
    config = _config(checkpoint, games=1000, workers=8, active=1000,
                     batch=500, micro=64, slots=1, simulations=1, determinizations=1)
    monkeypatch.setattr(_FixedOwner, "warmup_native", lambda self, buckets: 0.0, raising=False)
    results, owner = collect(config, tmp_path / "games", tuple(range(1000)),
                             "admission-window", _sha256(checkpoint), evaluator=_FixedOwner(),
                             benchmark_seconds=0.25, warmup_seconds=0.1)
    assert owner["actual_active_limit"] == 1000
    assert owner["global_max_batch"] == 500
    assert [item["peak_active_games"] for item in sorted(results, key=lambda item: item["worker_id"])] == [125] * 8


def test_value_only_n_gt_one_matches_reference(tmp_path):
    checkpoint = _checkpoint(tmp_path / "weights.pt")
    from dataclasses import replace
    pool = _config(checkpoint, games=2, workers=2, active=2, batch=3,
                   micro=1, slots=2, simulations=4, determinizations=2)
    pool = replace(pool, search_config=replace(pool.search_config,
                                              max_simulation_transitions=1))
    reference = replace(pool, execution=replace(pool.execution, backend="native_cpu"))
    pooled_root = tmp_path / "pooled"
    reference_root = tmp_path / "reference"
    results, owner = collect(pool, pooled_root, (0, 1), "controlled", _sha256(checkpoint),
                             evaluator=_FixedOwner())
    _collect_group(reference, reference_root, (0, 1), "controlled", _sha256(checkpoint),
                   evaluator=FixedValueSearchInference())
    assert sum(item["counters"]["native_value_rows"] for item in results) > 0
    for game_id in range(2):
        actual, _ = load_game(game_path(pooled_root, game_id))
        expected, _ = load_game(game_path(reference_root, game_id))
        for name in ("root_visit_counts", "simulation_budgets", "policy_target",
                     "chosen_candidate_index", "per_world_root_visit_counts"):
            np.testing.assert_array_equal(actual[name], expected[name], err_msg=name)


class _NaNHandle(_FixedHandle):
    def finish(self):
        rows = self.sink.row_count()
        if self.state_only:
            self.sink.submit(None, np.full(rows, np.nan, dtype=np.float32))
        else:
            self.sink.submit_fused(np.full((rows, self.width + 1), np.nan, dtype=np.float32))


class _NaNTransfer(_FixedTransfer):
    def begin_policy_value(self, sink):
        return _NaNHandle(self.evaluator, sink, False, self.width)

    def begin_value_only(self, sink):
        return _NaNHandle(self.evaluator, sink, True, self.width)


class _NaNOwner(_FixedOwner):
    def new_native_transfer(self, *, state_only, capacity, width, float_stride, mask_stride):
        return _NaNTransfer(self, capacity, width, float_stride, mask_stride)


@pytest.mark.parametrize("pipeline_slots", [1, 2])
def test_owner_failure_cleans_processes_and_shared_segments(tmp_path, pipeline_slots):
    import multiprocessing as mp
    from dataclasses import replace
    import glob
    checkpoint = _checkpoint(tmp_path / "weights.pt")
    config = _config(checkpoint, games=2, workers=2, active=2,
                     simulations=1, determinizations=1)
    config = replace(config, execution=replace(config.execution, pipeline_slots=pipeline_slots))
    from splendor.selfplay_fast import _atomic_json, build_manifest, validate_run
    root = tmp_path / "games"
    _atomic_json(root / "manifest.json", build_manifest(config))
    before = set(glob.glob("/dev/shm/spgpu_*"))
    with pytest.raises(ValueError, match="nonfinite pooled output"):
        collect(config, root, (0, 1), "controlled", _sha256(checkpoint),
                evaluator=_NaNOwner())
    assert (tmp_path / "games" / "failures" / "owner.json").is_file()
    worker_scenes = list((tmp_path / "games" / "failures").glob("worker-*.json"))
    assert worker_scenes
    import json
    reports = [json.loads(path.read_text()) for path in worker_scenes]
    assert any(slot["rows"] for report in reports for slot in report["outstanding"])
    validation = validate_run(root)
    assert validation["batch_failures"] == 1
    assert validation["failed_games"] == validation["exceptions"] > 0
    assert len(validation["batch_failure_game_ids"]) == len(set(validation["batch_failure_game_ids"]))
    assert set(validation["batch_failure_game_ids"]).issubset({0, 1})
    assert set(glob.glob("/dev/shm/spgpu_*")) == before
    assert not any(child.name.startswith("native-search-") for child in mp.active_children())


@pytest.mark.parametrize("phase", ["startup", "queue_put", "reply_wait", "feeder_join"])
def test_killed_owner_does_not_leave_workers_or_shared_segments(tmp_path, phase):
    """SIGKILL bypasses the owner's finally; its children must still exit."""
    import json
    import os
    import select
    import signal
    import subprocess
    import sys
    import time
    from multiprocessing.shared_memory import SharedMemory

    checkpoint = _checkpoint(tmp_path / "weights.pt")
    settings = tmp_path / "config.json"
    settings.write_text(json.dumps(_config(checkpoint, games=1, workers=1, active=1,
                                          batch=1, micro=1, slots=1,
                                          simulations=1, determinizations=1).to_dict()))
    program = tmp_path / "owner.py"
    program.write_text('''
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from splendor.multiworker_gpu import SlotNames, _Slot, _worker, _watch_owner
from splendor.native_policy import _default_catalog, _extension, _native_catalog
from splendor.selfplay_fast import FastSelfPlayConfig, _sha256

class NotifyingQueue:
    def __init__(self, queue, marker, phase):
        self.queue, self.marker, self.phase = queue, marker, phase

    def put(self, event, *args, **kwargs):
        trigger = 'hello' if self.phase == 'queue_put' else 'blocked'
        if event[0] == trigger:
            self.marker.write_text(event[0])
        return self.queue.put(event, *args, **kwargs)

def blocked_feeder(ready, marker, parent_pid):
    _watch_owner(parent_pid)
    ready.put(b'x' * 1_000_000)
    marker.write_text('feeder_join')
    # Returning waits for the feeder, whose reader is deliberately idle.

def main():
    config = FastSelfPlayConfig.from_dict(json.loads(Path(sys.argv[1]).read_text()))
    root, tag, phase = Path(sys.argv[2]), sys.argv[3], sys.argv[4]
    root.mkdir()
    marker = root / 'phase'
    catalog = _native_catalog(_default_catalog())
    probe = _extension().NativeBatch(catalog, False, 1, 128)
    names = SlotNames(tag + '_f', tag + '_m', tag + '_r',
                      probe.float_stride(), probe.mask_stride(), 129)
    slot = _Slot(names, create=True)
    ctx = mp.get_context('spawn')
    tasks, replies = ctx.Queue(), ctx.Queue()
    ready = ctx.Queue(maxsize=1 if phase == 'queue_put' else 64)
    if phase == 'queue_put':
        ready.put(('occupied',))
    tasks.put(0)
    tasks.put(None)
    if phase == 'feeder_join':
        child = ctx.Process(target=blocked_feeder, args=(ready, marker, os.getpid()))
    else:
        child = ctx.Process(target=_worker, args=(
            config, root, 0, 1, (names,), tasks,
            NotifyingQueue(ready, marker, phase), replies,
            'controlled', _sha256(Path(config.checkpoint)), os.getpid()))
    child.start()
    if phase != 'startup':
        deadline = time.monotonic() + 15
        while not marker.exists():
            if not child.is_alive() or time.monotonic() > deadline:
                raise RuntimeError('worker did not reach the requested phase')
            time.sleep(.01)
        time.sleep(.05)
    print(json.dumps({'pid': child.pid, 'segments': [names.floats, names.masks, names.results]}),
          flush=True)
    while True:
        time.sleep(1)

if __name__ == '__main__':
    main()
''')
    owner = subprocess.Popen(
        [sys.executable, str(program), str(settings), str(tmp_path / "collection"),
         f"spgpu_exit_{uuid.uuid4().hex}", phase],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True,
    )
    segments = []
    try:
        assert select.select([owner.stdout], [], [], 20)[0], "owner startup timed out"
        line = owner.stdout.readline()
        assert line, owner.stderr.read()
        details = json.loads(line)
        segments = details["segments"]
        owner.kill()
        assert owner.wait(timeout=5) == -signal.SIGKILL
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            stat = Path(f"/proc/{details['pid']}/stat")
            if not stat.exists() or stat.read_text().rsplit(")", 1)[1].split()[0] == "Z":
                break
            time.sleep(.02)
        else:
            pytest.fail(f"worker survived its killed owner in phase {phase}")
        while any(Path("/dev/shm", name).exists() for name in segments):
            assert time.monotonic() < deadline, "shared tracker did not unlink the segments"
            time.sleep(.02)
        owner.communicate(timeout=5)
    finally:
        # The test owns this isolated group; clean it even when the regression fails.
        try:
            os.killpg(owner.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        owner.wait(timeout=5)
        for name in segments:
            try:
                segment = SharedMemory(name)
            except FileNotFoundError:
                continue
            segment.close()
            segment.unlink()


@pytest.mark.parametrize("pipeline_slots", [1, 2])
def test_worker_failure_preserves_original_error_and_cleans_up(tmp_path, pipeline_slots):
    import multiprocessing as mp
    from dataclasses import replace
    import glob
    checkpoint = _checkpoint(tmp_path / "weights.pt")
    config = replace(_config(checkpoint, games=2, workers=2, active=2,
                             simulations=1, determinizations=1),
                     max_completed_turns=1)
    config = replace(config, execution=replace(config.execution, pipeline_slots=pipeline_slots))
    before = set(glob.glob("/dev/shm/spgpu_*"))
    with pytest.raises(RuntimeError, match="engineering turn limit"):
        collect(config, tmp_path / "games", (0, 1), "controlled", _sha256(checkpoint),
                evaluator=_FixedOwner())
    assert list((tmp_path / "games" / "failures").glob("worker-*.json"))
    assert set(glob.glob("/dev/shm/spgpu_*")) == before
    assert not any(child.name.startswith("native-search-") for child in mp.active_children())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_real_cuda_pool_complete_games_and_checked_replay(tmp_path):
    from splendor.selfplay_fast import generate, validate_run
    checkpoint = Path("runs/5c_main_seed1/checkpoints/local_005000000_lifetime_005512112.pt").resolve()
    if not checkpoint.is_file():
        pytest.skip("production checkpoint unavailable")
    config = _config(checkpoint, games=2, workers=2, active=2, batch=3,
                     micro=2, simulations=2, determinizations=1)
    root = tmp_path / "cuda"
    summary = generate(config, root)
    assert summary["completed_games"] == 2
    assert summary["inference"]["physical_model_batches"] > 0
    assert validate_run(root, replay=True)["failed_games"] == 0
    status = __import__("json").loads((root / "status.json").read_text())
    assert status["gpu_owner"]["actual_search_workers"] == 2
    assert len(status["worker_compile"]) == 1


def test_above_compile_bucket_uses_bounded_fallback(tmp_path):
    from dataclasses import replace
    checkpoint = _checkpoint(tmp_path / "weights.pt")
    config = _config(checkpoint, games=1, workers=1, active=1, batch=3,
                     simulations=1, determinizations=1)
    config = replace(config, execution=replace(config.execution, candidate_buckets=(16,)))
    results, owner = collect(config, tmp_path / "games", (0,), "controlled",
                             _sha256(checkpoint), evaluator=_FixedOwner())
    assert len(results[0]["completed"]) == 1
    assert "128" in owner["width_histogram"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_real_gpu_pooled_logits_and_values_match_reference(tmp_path):
    from splendor.multiworker_gpu import _OutputSink
    from splendor.opponent_pool import load_frozen_actor_critic_checkpoint
    from splendor.search_inference import FrozenSearchInference, InferenceConfig
    checkpoint = Path("runs/5c_main_seed1/checkpoints/local_005000000_lifetime_005512112.pt").resolve()
    if not checkpoint.is_file():
        pytest.skip("production checkpoint unavailable")
    catalog = _native_catalog(_default_catalog())
    requests = [item[1] for item in fixed_requests()[:2]]
    jobs = [_extension().SearchJob(catalog, request, MCTSConfig(
        simulations=2, determinizations=1, root_noise_fraction=0.0),
        919 + index, 101, False, 0.0) for index, request in enumerate(requests)]
    source = _extension().NativeBatch(catalog, False, 1, 32)
    target = _extension().NativeBatch(catalog, False, 1, 48)
    tag = f"spgpu_test_{uuid.uuid4().hex}"
    names = SlotNames(tag + "_f", tag + "_m", tag + "_r",
                      2 * source.float_stride(), 2 * source.mask_stride(), 2 * 33)
    slot = _Slot(names, create=True)
    try:
        batch = _extension().NativeBatch(catalog, False, 2, 32, slot.floats, slot.masks)
        assert sum(batch.fill(job) for job in jobs) == 2
        model = load_frozen_actor_critic_checkpoint(checkpoint, device="cuda")
        evaluator = FrozenSearchInference(model, device="cuda",
                                          config=InferenceConfig(mode="eager", native_transport="reused"))
        transfer = evaluator.new_native_transfer(
            state_only=False, capacity=2, width=48,
            float_stride=target.float_stride(), mask_stride=target.mask_stride())
        layout = target.packed()
        _extension().gather_packed_rows(
            slot.floats, slot.masks, transfer.float_staging, transfer.mask_staging, 0, 0, 2,
            source.float_stride(), source.mask_stride(),
            target.float_stride(), target.mask_stride())
        sink = _OutputSink(2, layout)
        transfer.begin_policy_value(sink).finish()
        assert sink.output is not None
        expected_logits, expected_values = evaluator.policy_value_native(batch.arrays())
        mask = batch.arrays()["candidate_mask"]
        for row in range(2):
            count = int(mask[row].sum())
            np.testing.assert_allclose(sink.output[row, :count],
                                       expected_logits[row, :count], rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(sink.output[row, 48], expected_values[row],
                                       rtol=1e-5, atol=1e-5)
        del batch, transfer, sink
    finally:
        slot.close()
        slot.unlink()


def test_slot_generation_rejects_stale_and_duplicate_replies():
    from splendor.multiworker_gpu import _checked_result
    outstanding = {0: (2, object())}
    assert _checked_result(outstanding, 4, 0, 2) == outstanding[0]
    with pytest.raises(RuntimeError, match="stale or duplicate"):
        _checked_result(outstanding, 4, 0, 1)
    del outstanding[0]
    with pytest.raises(RuntimeError, match="stale or duplicate"):
        _checked_result(outstanding, 4, 0, 2)


@pytest.mark.parametrize("pipeline_slots", [1, 2])
def test_microbatch_split_across_owner_batches_preserves_search(tmp_path, pipeline_slots, monkeypatch):
    import time
    from types import SimpleNamespace

    from splendor import multiworker_gpu

    clock_offset = 0.0
    monkeypatch.setattr(multiworker_gpu, "time",
                        SimpleNamespace(perf_counter=lambda: time.perf_counter() + clock_offset))
    checkpoint = _checkpoint(tmp_path / "weights.pt")
    pool = _config(checkpoint, games=2, workers=1, active=2, batch=1,
                   micro=4, slots=2, simulations=3, determinizations=3)
    pool = replace(pool, execution=replace(pool.execution, pipeline_slots=pipeline_slots))
    class CheckedTransfer(_FixedTransfer):
        def begin_policy_value(self, sink):
            return self.checked(super().begin_policy_value(sink))

        def begin_value_only(self, sink):
            return self.checked(super().begin_value_only(sink))

        def checked(self, handle):
            nonlocal clock_offset
            # Force the periodic supply sample while split requests remain queued.
            clock_offset += 6.0
            floats, masks = self.float_staging.copy(), self.mask_staging.copy()
            original_finish = handle.finish
            def finish():
                np.testing.assert_array_equal(self.float_staging, floats)
                np.testing.assert_array_equal(self.mask_staging, masks)
                original_finish()
            handle.finish = finish
            return handle

    class CheckedOwner(_FixedOwner):
        def new_native_transfer(self, **kwargs):
            kwargs.pop("state_only")
            return CheckedTransfer(self, **kwargs)
    reference = _config(checkpoint, backend="native_cpu", games=2, workers=1,
                        active=2, batch=1, simulations=3, determinizations=3)
    pooled_root = tmp_path / "pooled"
    reference_root = tmp_path / "reference"
    results, owner = collect(pool, pooled_root, (0, 1), "controlled", _sha256(checkpoint),
                             evaluator=CheckedOwner())
    _collect_group(reference, reference_root, (0, 1), "controlled", _sha256(checkpoint),
                   evaluator=FixedValueSearchInference())
    assert owner["inference"]["physical_model_batches"] > results[0]["counters"]["native_batch_batches"]
    assert any(sample["pending_slots"] and sample["pending_rows"] for sample in owner["supply_series"])
    if pipeline_slots == 2:
        assert owner["batches_prepared_while_inflight"] > 0
    for game_id in range(2):
        actual, _ = load_game(game_path(pooled_root, game_id))
        expected, _ = load_game(game_path(reference_root, game_id))
        for name in ("root_visit_counts", "simulation_budgets", "policy_target",
                     "chosen_candidate_index", "per_world_root_visit_counts"):
            np.testing.assert_array_equal(actual[name], expected[name], err_msg=name)


def test_formal_collection_reports_each_committed_game(tmp_path):
    checkpoint = _checkpoint(tmp_path / "weights.pt")
    config = _config(checkpoint, games=2, workers=2, active=2,
                     simulations=1, determinizations=1)
    progress = []
    collect(config, tmp_path / "games", (0, 1), "controlled", _sha256(checkpoint),
            progress_callback=lambda done, total: progress.append((done, total)),
            evaluator=_FixedOwner())
    assert progress == [(1, 2), (2, 2)]


def test_gather_two_worker_layouts_with_different_row_strides():
    catalog = _native_catalog(_default_catalog())
    requests = [item[1] for item in fixed_requests()[:2]]
    slots = []
    batches = []
    try:
        for worker_id, width in enumerate((32, 48)):
            probe = _extension().NativeBatch(catalog, False, 1, width)
            tag = f"spgpu_test_{uuid.uuid4().hex}_{worker_id}"
            names = SlotNames(tag + "_f", tag + "_m", tag + "_r",
                              probe.float_stride(), probe.mask_stride(), width + 1)
            slot = _Slot(names, create=True)
            slots.append(slot)
            batch = _extension().NativeBatch(catalog, False, 1, width,
                                             slot.floats, slot.masks)
            job = _extension().SearchJob(
                catalog, requests[worker_id],
                MCTSConfig(simulations=2, determinizations=1, root_noise_fraction=0.0),
                100 + worker_id, 222, False, 0.0)
            assert batch.fill(job) == 1
            batches.append(batch)
        target = _extension().NativeBatch(catalog, False, 1, 48)
        dest = _FixedTransfer(_FixedOwner(), 2, 48, target.float_stride(), target.mask_stride())
        layout = target.packed()
        base_float = next(item[1] for item in layout["float_fields"] if item[0] == "candidate_features")
        base_mask = next(item[1] for item in layout["mask_fields"] if item[0] == "candidate_mask")
        for row, source in enumerate(batches):
            _extension().gather_packed_rows(
                slots[row].floats, slots[row].masks, dest.float_staging, dest.mask_staging, 0, row, 1,
                source.float_stride(), source.mask_stride(),
                target.float_stride(), target.mask_stride())
        float_rows = dest.float_staging.reshape(2, target.float_stride())
        mask_rows = dest.mask_staging.reshape(2, target.mask_stride())
        for row, batch in enumerate(batches):
            arrays = batch.arrays()
            for name, offset, count, _shape in layout["float_fields"]:
                expected = np.asarray(arrays[name])[0].reshape(-1)
                np.testing.assert_array_equal(float_rows[row, offset:offset + len(expected)],
                                              expected, err_msg=f"worker {row} {name}")
            for name, offset, count, _shape in layout["mask_fields"]:
                expected = np.asarray(arrays[name])[0].reshape(-1)
                np.testing.assert_array_equal(mask_rows[row, offset:offset + len(expected)],
                                              expected, err_msg=f"worker {row} {name}")
        assert not float_rows[0, base_float + 32 * 82:].any()
        assert not mask_rows[0, base_mask + 32:].any()
        del arrays, batch, source, batches
    finally:
        for slot in slots:
            slot.close()
            slot.unlink()


def test_large_unclaimed_queue_failure_exits_process(tmp_path):
    """The first failed game must not leave a feeder flushing 20,000 IDs."""
    from dataclasses import replace
    import json
    import subprocess
    import sys

    checkpoint = _checkpoint(tmp_path / "weights.pt")
    config = replace(_config(checkpoint, games=20_000, workers=1, active=1,
                             simulations=1, determinizations=1), max_completed_turns=1)
    settings = tmp_path / "config.json"
    settings.write_text(json.dumps(config.to_dict()), encoding="utf-8")
    program = """
import json
import sys
from pathlib import Path
from splendor.multiworker_gpu import FixedPoolOwner, collect
from splendor.selfplay_fast import FastSelfPlayConfig, build_manifest
config = FastSelfPlayConfig.from_dict(json.loads(Path(sys.argv[1]).read_text()))
manifest = build_manifest(config)
try:
    collect(config, Path(sys.argv[2]), tuple(range(config.num_games)),
            manifest['semantic_fingerprint'], manifest['checkpoint_identity']['sha256'],
            evaluator=FixedPoolOwner())
except RuntimeError as error:
    assert 'engineering turn limit' in str(error)
    print('CAUGHT', flush=True)
else:
    raise AssertionError('expected turn-limit failure')
"""
    completed = subprocess.run(
        [sys.executable, "-c", program, str(settings), str(tmp_path / "collection")],
        capture_output=True, text=True, timeout=15,
    )
    assert completed.returncode == 0, completed.stderr
    assert "CAUGHT" in completed.stdout


def test_pool_failure_reports_are_validated_once_per_game(tmp_path):
    from dataclasses import replace
    from splendor.multiworker_gpu import FixedPoolOwner
    from splendor.selfplay_fast import _atomic_json, build_manifest, validate_run

    checkpoint = _checkpoint(tmp_path / "weights.pt")
    config = replace(_config(checkpoint, games=3, workers=1, active=1,
                             simulations=1, determinizations=1), max_completed_turns=1)
    root = tmp_path / "collection"
    manifest = build_manifest(config)
    _atomic_json(root / "manifest.json", manifest)
    with pytest.raises(RuntimeError, match="engineering turn limit"):
        collect(config, root, tuple(range(config.num_games)),
                manifest["semantic_fingerprint"], manifest["checkpoint_identity"]["sha256"],
                evaluator=FixedPoolOwner())
    assert (root / "failures" / "owner.json").exists()
    assert (root / "failures" / "worker-0.json").exists()
    _atomic_json(root / "failures" / "game-0.json", {
        "error_detail": "engineering turn limit reached without formal terminal"})
    summary = validate_run(root)
    assert summary["failed_games"] == 1
    assert summary["engineering_truncations"] == 1
    assert summary["exceptions"] == 0
    assert summary["batch_failures"] == 0
    assert summary["missing_games"] == 3
    # Old pool reports lacked origin and could carry a stale request from the
    # previous batch even though the worker, not inference, failed.
    _atomic_json(root / "failures" / "owner.json", {
        "error_detail": "search worker 0: engineering turn limit reached without formal terminal",
        "requests": [{"worker_id": 0, "slot": 0, "generation": 1,
                      "row_offset": 0, "rows": 1}],
    })
    assert validate_run(root)["batch_failures"] == 0
    import json
    worker_scene = json.loads((root / "failures" / "worker-0.json").read_text())
    worker_scene["games"].append({"game_id": 1})
    worker_scene["failed_game_id"] = 0
    _atomic_json(root / "failures" / "worker-0.json", worker_scene)
    with_interrupted = validate_run(root)
    assert with_interrupted["failed_games"] == 2
    assert with_interrupted["engineering_truncations"] == 1
    assert with_interrupted["exceptions"] == 1


def test_pool_window_rates_use_matching_intervals(tmp_path, monkeypatch):
    from scripts import benchmark_collect_throughput as bench

    checkpoint = _checkpoint(tmp_path / "weights.pt")
    config = _config(checkpoint, games=9, workers=2, active=2,
                     simulations=1, determinizations=1)

    def inference(positions, batches):
        return {"logical_model_positions": positions, "physical_model_batches": batches,
                "batch_size_histogram": {"10": batches}, "h2d_seconds": 0.0,
                "forward_seconds": 0.0, "d2h_seconds": 0.0, "wait_seconds": 0.0}

    def worker(wid, start, end, simulations, completed):
        first = {"at": start, "cpu_seconds": 0.0, "simulations": 0,
                 "exported_rows": 0, "batches": 0, "wait_result_seconds": 0.0,
                 "queue_backpressure_seconds": 0.0, "active_games": 1,
                 "root_decisions": 0, "completed_games": 4}
        last = {**first, "at": end, "cpu_seconds": 2.0,
                "simulations": simulations, "completed_games": 4 + completed}
        return {"worker_id": wid, "start": first, "end": last}

    owner_start = {"at": 10.0, "cpu_seconds": 0.0, "gather_seconds": 0.0,
                   "dispatch_seconds": 0.0, "wait_input_seconds": 0.0,
                   "wait_coalesce_seconds": 0.0, "inference": inference(0, 0)}
    owner_end = {**owner_start, "at": 20.0, "cpu_seconds": 3.0,
                 "wait_input_seconds": 2.0, "wait_coalesce_seconds": 1.0,
                 "inference": inference(100, 10)}
    owner = {"benchmark": {"owner_window": {"start": owner_start, "end": owner_end},
                           "worker_windows": [worker(0, 12.0, 17.0, 50, 1),
                                              worker(1, 11.0, 19.0, 80, 2)]},
             "inference": {"compile": {}}, "actual_search_workers": 2}
    results = [{"wall_seconds": 20.0, "initialization_seconds": 1.0,
                "completed": [{}] * 9}] * 2
    monkeypatch.setattr("splendor.multiworker_gpu.collect", lambda *args, **kwargs: (results, owner))
    clock = bench._run_pool(config, seconds=10.0, scratch=tmp_path,
                            warmup_seconds=0.0, label="fixed")["clock"]
    assert clock["common_seconds"] == 5.0
    assert clock["rates"]["simulations_per_second"] == 20.0
    assert clock["rates"]["network_positions_per_second"] == 10.0
    assert clock["rates"]["physical_batches_per_second"] == 1.0
    assert clock["totals"]["completed_games"] == 3
    assert clock["cpu_us_per_simulation"] is None
    assert clock["worker_cpu_us_per_simulation"] == 1e6 * 4 / 130
    assert clock["owner_cpu_us_per_network_position"] == 30_000.0
    assert clock["owner_timings"]["wait_input_seconds"] == 2.0
    assert clock["owner_timings"]["wait_coalesce_seconds"] == 1.0
