from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from test_alphazero_training import CACHE_BYTES, az_runs
from test_offline_mixed_budget import mixed
from test_value_outcome import archived_config

import splendor.actor_critic as actor_critic
import splendor.offline_outcome as offline_outcome
from splendor.actor_critic import _packed_to_device
from splendor.alphazero_checkpoint import load_alphazero_checkpoint
from splendor.alphazero_replay import build_replay_index
from splendor.alphazero_train import (
    AlphazeroLearner,
    DeferredTrainingRecord,
    LearnerConfig,
    NonFiniteTrainingError,
    _reconcile_metrics_file,
    draw_training_batch,
    run_training_round,
)
from splendor.hybrid_train import HybridReferenceWriter
from splendor.offline_mixed_budget import make_batch_drawer, prepare_inputs
from splendor.offline_scratch import initialize_learner
from splendor.rng import DeterministicRng
from splendor.selfplay_data import collate_selfplay_samples
from splendor.training_timing import TrainingTimingWindow
from splendor.training_prefetch import (
    DEFAULT_SPEC_CACHE_MAX_ENTRIES,
    SharedReadonlyPrefetch,
)


@pytest.fixture(autouse=True, scope="module")
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _same_record(left, right):
    assert set(left) == set(right)
    for key in left:
        if isinstance(left[key], float):
            assert left[key] == pytest.approx(right[key], rel=0, abs=0), key
        else:
            assert left[key] == right[key], key


def test_deferred_scalar_readback_matches_immediate_update(az_runs):
    checkpoint, first, second = az_runs
    index = build_replay_index([first, second], max_games=10, cache_bytes=CACHE_BYTES)
    pool = index.position_pool(split="train", round_index=1)
    history = index.position_pool(split="train", before_round=1)
    config = LearnerConfig(
        device="cpu", batch_size=4, history_batch_size=2,
        learning_rate=1e-2, checkpoint_every_steps=100,
    )
    common = dict(
        sampling_seed=77, replay_identity=index.identity(),
        parent_checkpoint={"path": str(checkpoint), "sha256": "unit-test"},
        round_index=1, round_steps_target=1,
    )
    immediate = AlphazeroLearner.warm_start(checkpoint, config, **common)
    deferred = AlphazeroLearner.warm_start(checkpoint, config, **common)
    drawn = draw_training_batch(pool, history, DeterministicRng(991), config)
    batch = collate_selfplay_samples(drawn.samples)

    immediate_record = immediate.train_step(batch, references=drawn.references)
    deferred_record = deferred.train_step(
        batch, references=drawn.references, defer_scalar_readback=True,
    )
    assert isinstance(deferred_record, DeferredTrainingRecord)
    materialized = deferred.materialize_deferred_records([deferred_record])[0]

    _same_record(immediate_record, materialized)
    for name, value in immediate.model.state_dict().items():
        torch.testing.assert_close(value, deferred.model.state_dict()[name], rtol=0, atol=0)
    for key, state in immediate.optimizer.state_dict()["state"].items():
        for name, value in state.items():
            torch.testing.assert_close(
                value, deferred.optimizer.state_dict()["state"][key][name], rtol=0, atol=0
            )


def test_deferred_labels_do_not_retain_reused_prefetch_arena_views(az_runs):
    checkpoint, first, second = az_runs
    index = build_replay_index([first, second], max_games=10, cache_bytes=CACHE_BYTES)
    pool = index.position_pool(split="train", round_index=1)
    history = index.position_pool(split="train", before_round=1)
    config = LearnerConfig(
        device="cpu", batch_size=4, history_batch_size=2,
        learning_rate=1e-2, checkpoint_every_steps=100,
    )
    common = dict(
        sampling_seed=78, replay_identity=index.identity(),
        parent_checkpoint={"path": str(checkpoint), "sha256": "unit-test"},
        round_index=1, round_steps_target=12,
    )
    immediate = AlphazeroLearner.warm_start(checkpoint, config, **common)
    deferred = AlphazeroLearner.warm_start(checkpoint, config, **common)
    drawn = draw_training_batch(pool, history, DeterministicRng(992), config)
    batch = collate_selfplay_samples(drawn.samples)

    def overwrite_labels(step):
        rng = np.random.default_rng(10_000 + step)
        batch.policy_targets[...] = rng.random(batch.policy_targets.shape)
        batch.policy_targets[...] *= batch.decisions.candidate_mask
        batch.value_targets[...] = rng.uniform(-1.0, 1.0, size=batch.value_targets.shape)

    immediate_records = []
    deferred_records = []
    for step in range(12):
        overwrite_labels(step)
        immediate_records.append(immediate.train_step(batch, references=drawn.references))
        overwrite_labels(step)
        deferred_records.append(deferred.train_step(
            batch, references=drawn.references, defer_scalar_readback=True,
        ))

    # A shared prefetch arena would overwrite every earlier row here before
    # the deferred window is materialized.
    overwrite_labels(99)
    materialized = deferred.materialize_deferred_records(deferred_records)
    fields = ("value_target_sum", "target_entropy_sum", "policy_kl", "value_zero_mse")
    for step, (immediate_record, deferred_record) in enumerate(
            zip(immediate_records, materialized, strict=True), start=1):
        for field in fields:
            assert deferred_record[field] == immediate_record[field], (step, field)
    for name, value in immediate.model.state_dict().items():
        torch.testing.assert_close(value, deferred.model.state_dict()[name], rtol=0, atol=0)


def test_deferred_timing_tracks_executed_steps_not_emitted_records(az_runs, tmp_path):
    checkpoint, first, second = az_runs
    index = build_replay_index([first, second], max_games=10, cache_bytes=CACHE_BYTES)
    pool = index.position_pool(split="train", round_index=1)
    history = index.position_pool(split="train", before_round=1)
    config = LearnerConfig(
        device="cpu", batch_size=4, history_batch_size=2,
        learning_rate=1e-2, checkpoint_every_steps=100,
    )
    for defer_scalar_readback in (False, True):
        learner = AlphazeroLearner.warm_start(
            checkpoint, config, sampling_seed=79, replay_identity=index.identity(),
            parent_checkpoint={"path": str(checkpoint), "sha256": "unit-test"},
            round_index=1, round_steps_target=12,
        )
        profile_path = tmp_path / f"timing-{defer_scalar_readback}.json"
        timing = TrainingTimingWindow(
            torch.device("cpu"), warmup_steps=3, sample_steps=2, path=profile_path,
        )
        run_training_round(
            learner, steps_target=12, current_pool=pool, history_pool=history,
            validation_samples=(), validation_games=0,
            checkpoint_dir=tmp_path / f"checkpoints-{defer_scalar_readback}",
            metrics_path=tmp_path / f"metrics-{defer_scalar_readback}.jsonl",
            training_timing=timing, defer_scalar_readback=defer_scalar_readback,
        )
        report = json.loads(profile_path.read_text(encoding="utf-8"))
        assert report["sampled_steps"] == 2
        assert [step["step"] for step in report["steps"]] == [4, 5]


def test_lightweight_hybrid_writer_keeps_reference_sha256(mixed, tmp_path):
    index, pool, identity, _, plan = prepare_inputs(mixed, tmp_path / "hybrid-inputs")
    drawer = make_batch_drawer(index, pool, mixed.learner.batch_size)
    hashes = {}
    for persist_records in (False, True):
        output = tmp_path / f"hybrid-{persist_records}"
        learner = initialize_learner(mixed, identity, plan["steps_target"])
        writer = HybridReferenceWriter(
            output / "references", f"session-{persist_records}",
            {"policy": identity, "value": identity},
            (mixed.learner.batch_size, mixed.learner.batch_size),
            ("policy", "value"), persist_records=persist_records,
        )
        try:
            run_training_round(
                learner, steps_target=plan["steps_target"], current_pool=pool,
                history_pool=None, validation_samples=(), validation_games=0,
                checkpoint_dir=output / "checkpoints",
                metrics_path=output / "training_metrics.jsonl",
                reference_writer=writer, batch_drawer=drawer,
                joint_separate_batches=True, max_steps_this_session=2,
            )
        finally:
            writer.close()
        rows = [
            json.loads(line) for line in
            (output / "training_metrics.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        updates = [row for row in rows if row["event"] == "train_step"]
        hashes[persist_records] = [row["reference_sha256"] for row in updates]
        assert hashes[persist_records] and all(len(value) == 64 for value in hashes[persist_records])
        step_logs = list((output / "references").rglob("*.steps.jsonl"))
        assert bool(step_logs) is persist_records
    assert hashes[False] == hashes[True]


def test_lightweight_hybrid_checkpoint_keeps_last_batch_sha256(mixed, tmp_path):
    index, pool, identity, _, plan = prepare_inputs(mixed, tmp_path / "hybrid-checkpoint-inputs")
    drawer = make_batch_drawer(index, pool, mixed.learner.batch_size)
    output = tmp_path / "hybrid-checkpoint"
    learner = initialize_learner(mixed, identity, plan["steps_target"])
    writer = HybridReferenceWriter(
        output / "references", "session-lightweight",
        {"policy": identity, "value": identity},
        (mixed.learner.batch_size, mixed.learner.batch_size),
        ("policy", "value"), persist_records=False,
    )
    try:
        run_training_round(
            learner, steps_target=plan["steps_target"], current_pool=pool,
            history_pool=None, validation_samples=(), validation_games=0,
            checkpoint_dir=output / "checkpoints",
            metrics_path=output / "training_metrics.jsonl",
            reference_writer=writer, batch_drawer=drawer,
            joint_separate_batches=True, max_steps_this_session=2,
        )
    finally:
        writer.close()

    updates = [
        json.loads(line) for line in
        (output / "training_metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if json.loads(line)["event"] == "train_step"
    ]
    assert [row["round_train_step"] for row in updates] == [1, 2]
    payload = load_alphazero_checkpoint(output / "checkpoints/step-000000002.pt")
    assert payload.metadata["reference_ledger"] == str(writer.path.resolve())
    assert payload.metadata["last_batch_sha256"] == updates[-1]["reference_sha256"]


def test_outcome_deferred_scalar_readback_matches_immediate_update(archived_config, tmp_path):
    config = archived_config
    index, pool, identity, _, plan = offline_outcome.prepare_inputs(config, tmp_path / "outcome")
    targets = offline_outcome.archive_lambda_targets(config, tmp_path / "outcome", index)
    immediate = offline_outcome.initialize(config, identity, plan["steps_target"])
    deferred = offline_outcome.initialize(config, identity, plan["steps_target"])
    for learner in (immediate, deferred):
        learner.outcome_targets, learner.outcome_offsets, learner.outcome_target_mask = targets
        learner.outcome_target_source = "archive_search"
    drawer = make_batch_drawer(index, pool, config.learner.batch_size)
    drawn = drawer(DeterministicRng(17))
    batch = collate_selfplay_samples(drawn.samples)
    value_batch = collate_selfplay_samples(drawn.value_samples)

    immediate_record = immediate.train_step(
        batch, value_batch=value_batch, references=drawn.references,
    )
    deferred_record = deferred.train_step(
        batch, value_batch=value_batch, references=drawn.references,
        defer_scalar_readback=True,
    )
    assert isinstance(deferred_record, DeferredTrainingRecord)
    materialized = deferred.materialize_deferred_records([deferred_record])[0]

    _same_record(immediate_record, materialized)
    for name, value in immediate.model.state_dict().items():
        torch.testing.assert_close(value, deferred.model.state_dict()[name], rtol=0, atol=0)
    for key, state in immediate.optimizer.state_dict()["state"].items():
        for name, value in state.items():
            torch.testing.assert_close(
                value, deferred.optimizer.state_dict()["state"][key][name], rtol=0, atol=0
            )


def test_nan_in_deferred_window_blocks_checkpoint_save(az_runs, tmp_path):
    checkpoint, first, second = az_runs
    index = build_replay_index([first, second], max_games=10, cache_bytes=CACHE_BYTES)
    pool = index.position_pool(split="train", round_index=1)
    config = LearnerConfig(
        device="cpu", batch_size=4, history_batch_size=2,
        learning_rate=1e-2, checkpoint_every_steps=2,
    )

    class NanOnSecondStep(AlphazeroLearner):
        def train_step(self, batch, **kwargs):
            if self.round_train_step == 1:
                batch.decisions.global_features[...] = np.nan
            return super().train_step(batch, **kwargs)

    learner = NanOnSecondStep.warm_start(
        checkpoint, config, sampling_seed=31, replay_identity=index.identity(),
        parent_checkpoint={"path": str(checkpoint), "sha256": "unit-test"},
        round_index=1, round_steps_target=2,
    )
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    clean = checkpoint_dir / "clean.pt"
    learner.save(clean)
    clean_bytes = clean.read_bytes()

    with pytest.raises(NonFiniteTrainingError):
        run_training_round(
            learner, steps_target=2, current_pool=pool, history_pool=None,
            validation_samples=(), validation_games=0,
            checkpoint_dir=checkpoint_dir, metrics_path=tmp_path / "training_metrics.jsonl",
            defer_scalar_readback=True,
        )
    assert clean.read_bytes() == clean_bytes
    assert not (checkpoint_dir / "step-000000002.pt").exists()


def test_deferred_window_keeps_every_step_metrics_and_callback(az_runs, tmp_path):
    checkpoint, first, second = az_runs
    index = build_replay_index([first, second], max_games=10, cache_bytes=CACHE_BYTES)
    pool = index.position_pool(split="train", round_index=1)
    history = index.position_pool(split="train", before_round=1)
    config = LearnerConfig(
        device="cpu", batch_size=4, history_batch_size=2,
        learning_rate=1e-2, checkpoint_every_steps=100,
    )
    learner = AlphazeroLearner.warm_start(
        checkpoint, config, sampling_seed=44, replay_identity=index.identity(),
        parent_checkpoint={"path": str(checkpoint), "sha256": "unit-test"},
        round_index=1, round_steps_target=5,
    )
    callbacks = []
    metrics_path = tmp_path / "training_metrics.jsonl"
    result = run_training_round(
        learner, steps_target=5, current_pool=pool, history_pool=history,
        validation_samples=(), validation_games=0,
        checkpoint_dir=tmp_path / "checkpoints", metrics_path=metrics_path,
        progress_callback=lambda record: callbacks.append(record["round_train_step"]),
        defer_scalar_readback=True, metrics_sync_every_steps=2,
    )
    rows = [json.loads(line) for line in metrics_path.read_text(encoding="utf-8").splitlines()]
    step_rows = [row for row in rows if row["event"] == "train_step"]
    assert [row["round_train_step"] for row in step_rows] == [1, 2, 3, 4, 5]
    assert callbacks == [1, 2, 3, 4, 5]
    assert result["steps_this_session"] == 5
    assert result["last_total_loss"] == step_rows[-1]["total_loss"]


def test_reconcile_metrics_truncates_torn_tail_but_rejects_middle_corruption(tmp_path):
    path = tmp_path / "training_metrics.jsonl"
    committed = {"event": "train_step", "round_index": 0, "round_train_step": 1, "loss": 1.0}
    uncommitted = {"event": "train_step", "round_index": 0, "round_train_step": 2, "loss": 2.0}
    path.write_text(
        json.dumps(committed) + "\n" + json.dumps(uncommitted) + "\n" + '{"event": "train_step',
        encoding="utf-8",
    )
    _reconcile_metrics_file(path, round_index=0, committed_step=1)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert rows == [committed]

    path.write_text(
        json.dumps(committed) + "\n" + '{"broken":\n' + json.dumps(uncommitted) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="corrupt training metrics JSON"):
        _reconcile_metrics_file(path, round_index=0, committed_step=1)

    path.write_text(json.dumps(committed), encoding="utf-8")
    _reconcile_metrics_file(path, round_index=0, committed_step=1)
    assert path.read_text(encoding="utf-8") == json.dumps(committed) + "\n"


def test_prefetch_spec_cache_capacity_is_configurable_and_worker_synchronized(mixed, tmp_path):
    assert DEFAULT_SPEC_CACHE_MAX_ENTRIES == 131072
    index, pool, *_ = prepare_inputs(mixed, tmp_path / "prefetch")
    drawer = make_batch_drawer(index, pool, mixed.learner.batch_size, light=True)
    prefetch = SharedReadonlyPrefetch(
        index, drawer, 1, loader_workers=1, spec_cache_max_entries=1,
    )
    try:
        assert prefetch.spec_cache_max_entries == 1
        prefetch.start(DeterministicRng(118), 8)
        for _ in range(8):
            prefetch.next()
        assert len(prefetch.sent_specifications[0]) <= 1
        assert prefetch.specs_sent > 0 and prefetch.spec_cache_hits > 0
    finally:
        prefetch.close()


def test_packed_to_device_dtype_mapping_and_cpu_values():
    arrays = {
        name: np.array([0, 1, 1], dtype=dtype)
        for name, dtype in {
            "bool": np.bool_, "uint8": np.uint8, "uint16": np.uint16,
            "uint32": np.uint32, "uint64": np.uint64, "int8": np.int8,
            "int16": np.int16, "int32": np.int32, "int64": np.int64,
            "float16": np.float16, "float32": np.float32, "float64": np.float64,
        }.items()
    }
    result = _packed_to_device(arrays, torch.device("cpu"))
    assert set(result) == set(arrays)
    for name, source in arrays.items():
        torch.testing.assert_close(result[name], torch.as_tensor(source), rtol=0, atol=0)


def test_pinned_host_ring_reuses_slots_and_doubles_capacity(monkeypatch):
    real_empty = actor_critic.torch.empty

    def cpu_empty(*args, pin_memory=False, **kwargs):
        return real_empty(*args, **kwargs)

    monkeypatch.setattr(actor_critic.torch, "empty", cpu_empty)
    ring = actor_critic._PinnedHostRing(torch.device("cpu"))

    class FakeEvent:
        def __init__(self):
            self.done = True
            self.synchronized = 0

        def query(self):
            return self.done

        def synchronize(self):
            self.synchronized += 1
            self.done = True

        def record(self):
            self.done = False

    slots = []
    for _ in range(actor_critic._PINNED_RING_SIZE):
        slot, _buffer = ring.begin(64)
        slot.event = FakeEvent()
        ring.record(slot)
        slots.append(slot)
    first = slots[0]
    first.event.done = False
    reused, _buffer = ring.begin(32)
    assert reused is first
    assert first.event.synchronized == 1

    grown, buffer = ring.begin(300)
    assert grown.tensor is not None and grown.tensor.numel() >= 300
    assert buffer.numel() == 300


def test_checkpoint_and_boundary_metrics_fsync(mixed, tmp_path, monkeypatch):
    import os

    index, pool, identity, _, plan = prepare_inputs(mixed, tmp_path / "fsync-inputs")
    drawer = make_batch_drawer(index, pool, mixed.learner.batch_size)
    output = tmp_path / "fsync-run"
    learner = initialize_learner(mixed, identity, plan["steps_target"])

    fsync_targets = []
    real_fsync = os.fsync

    def record_fsync(fd):
        try:
            fsync_targets.append(os.readlink(f"/proc/self/fd/{fd}"))
        except OSError:
            fsync_targets.append(str(fd))
        return real_fsync(fd)

    monkeypatch.setattr(os, "fsync", record_fsync)

    run_training_round(
        learner, steps_target=plan["steps_target"], current_pool=pool,
        history_pool=None, validation_samples=(), validation_games=0,
        checkpoint_dir=output / "checkpoints",
        metrics_path=output / "training_metrics.jsonl",
        batch_drawer=drawer, joint_separate_batches=True,
        max_steps_this_session=2,
    )

    assert any(target.endswith("step-000000002.pt.tmp") for target in fsync_targets)
    assert any(target.endswith("checkpoints") for target in fsync_targets)
    assert sum(target.endswith("training_metrics.jsonl") for target in fsync_targets) == 2
    assert not list((output / "checkpoints").glob("*.tmp"))
    assert (output / "checkpoints/step-000000002.pt").is_file()
