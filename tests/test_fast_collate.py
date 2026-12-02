from collections import OrderedDict

import numpy as np
import pytest

from splendor import training_prefetch as tp
from splendor.selfplay_data import (
    SelfPlaySample,
    collate_selfplay_samples,
    collate_value_samples,
    load_game,
    _reference_collate_selfplay_samples,
    _reference_collate_value_samples,
)


GAME = ("/home/lc/下载/splendor/runs/entity_attention_policy140221_r31_r37_p60k_iteration_20261025/"
        "rounds/round-007/selfplay/games/game-000000.npz")


def _assert_batch_equal(a, b):
    fields = ("policy_targets", "behavior_policies", "value_targets",
              "policy_weights", "value_weights")
    for name in fields:
        assert np.array_equal(getattr(a, name), getattr(b, name)), name
    for name in a.decisions.__dataclass_fields__:
        if name == "feature_schema_version":
            assert getattr(a.decisions, name) == getattr(b.decisions, name)
        else:
            assert np.array_equal(getattr(a.decisions, name), getattr(b.decisions, name)), name
    assert a.references == b.references


def _assert_value_equal(a, b):
    for name in a.decisions.__dataclass_fields__:
        if name == "feature_schema_version":
            assert getattr(a.decisions, name) == getattr(b.decisions, name)
        else:
            assert np.array_equal(getattr(a.decisions, name), getattr(b.decisions, name)), name
    assert np.array_equal(a.value_targets, b.value_targets)
    assert np.array_equal(a.value_weights, b.value_weights)


def test_fast_collate_matches_reference_on_real_game():
    if not __import__("os").path.exists(GAME):
        pytest.skip("local 60k archive game is unavailable")
    arrays, metadata = load_game(__import__("pathlib").Path(GAME))
    count = min(16, len(arrays["decision_index"]))
    samples = [SelfPlaySample(arrays, metadata, i) for i in range(count)]
    entries = [(arrays, metadata, i) for i in range(count)]

    fast = collate_selfplay_samples(entries)
    reference = _reference_collate_selfplay_samples(samples)
    _assert_batch_equal(fast, reference)

    fast_value = collate_value_samples(entries)
    reference_value = _reference_collate_value_samples(samples)
    _assert_value_equal(fast_value, reference_value)


def test_worker_prepare_batch_matches_sample_path():
    if not __import__("os").path.exists(GAME):
        pytest.skip("local 60k archive game is unavailable")
    arrays, metadata = load_game(__import__("pathlib").Path(GAME))
    count = min(8, len(arrays["decision_index"]))
    key = (int(metadata["round_index"]), int(metadata["game_id"]))
    tp._worker_entries = OrderedDict({key: (arrays, metadata)})
    tp._worker_auxiliary = None
    tp._worker_progress = False
    tp._worker_value_auxiliary = None
    specs = [(key, None, i) for i in range(count)]

    fast = tp._prepare_batch((specs, specs))
    samples = [tp._sample(k, s, i) for k, s, i in specs]
    expected = (collate_selfplay_samples(samples), collate_value_samples(samples), None)
    assert fast[2] is None
    _assert_batch_equal(fast[0], expected[0])
    _assert_value_equal(fast[1], expected[1])
