import numpy as np
import pytest

from test_offline_mixed_budget import mixed
from splendor.offline_mixed_budget import make_batch_drawer, prepare_inputs
from splendor.rng import DeterministicRng
from splendor.training_prefetch import SharedReadonlyPrefetch


SEED = 987654321


def _prefetch(config, output, workers):
    index, pool, *_ = prepare_inputs(config, output)
    drawer = make_batch_drawer(index, pool, config.learner.batch_size, light=True)
    return SharedReadonlyPrefetch(index, drawer, workers, loader_workers=1)


def _assert_batch(a, b):
    for name in ("policy_targets", "behavior_policies", "value_targets",
                 "policy_weights", "value_weights"):
        assert np.array_equal(getattr(a, name), getattr(b, name)), name
    for name in a.decisions.__dataclass_fields__:
        if name == "feature_schema_version":
            assert getattr(a.decisions, name) == getattr(b.decisions, name)
        else:
            assert np.array_equal(getattr(a.decisions, name), getattr(b.decisions, name)), name
    assert a.references == b.references


def _assert_value(a, b):
    for name in a.decisions.__dataclass_fields__:
        if name == "feature_schema_version":
            assert getattr(a.decisions, name) == getattr(b.decisions, name)
        else:
            assert np.array_equal(getattr(a.decisions, name), getattr(b.decisions, name)), name
    assert np.array_equal(a.value_targets, b.value_targets)
    assert np.array_equal(a.value_weights, b.value_weights)


@pytest.mark.parametrize("workers", [1, 4])
def test_shared_job_matches_legacy_pipe_job(mixed, tmp_path, monkeypatch, workers):
    steps = 3 * workers + 1
    with monkeypatch.context() as legacy_env:
        legacy_env.setenv("SPLENDOR_LEGACY_PREFETCH_JOB", "1")
        legacy_env.setenv("SPLENDOR_LEGACY_OUTPUT_JOB", "1")
        legacy = _prefetch(mixed, tmp_path / "legacy", workers)
        try:
            legacy.start(DeterministicRng(SEED), steps)
            expected = [legacy.next() for _ in range(steps)]
        finally:
            legacy.close()

    monkeypatch.delenv("SPLENDOR_LEGACY_PREFETCH_JOB", raising=False)
    monkeypatch.delenv("SPLENDOR_LEGACY_OUTPUT_JOB", raising=False)
    shared = _prefetch(mixed, tmp_path / "shared", workers)
    try:
        shared.start(DeterministicRng(SEED), steps)
        for old_drawn, old_rng, old_batch, old_value, old_labels, _, _ in expected:
            drawn, rng, batch, value, labels, _, _ = shared.next()
            if shared.pending:
                # The refill may finish before the learner consumes this batch.
                shared.pending[-1][2].result()
            assert drawn.references == old_drawn.references
            assert drawn.source_positions == old_drawn.source_positions
            assert rng == old_rng
            _assert_batch(old_batch, batch)
            _assert_value(old_value, value)
            assert old_labels == labels
    finally:
        shared.close()

    # Closing the owner must not unmap a result that is still referenced.
    assert not batch.decisions.global_features.base.closed
    _assert_batch(old_batch, batch)
    _assert_value(old_value, value)
