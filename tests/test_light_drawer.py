from pathlib import Path

import pytest

from splendor.alphazero_recording import read_json
from splendor.offline_mixed_budget import make_batch_drawer
from splendor.offline_outcome import OutcomeOfflineConfig, prepare_inputs
from splendor.rng import DeterministicRng


CONFIG = Path("/tmp/local_subset_2k/run/config.json")
OUTPUT = Path("/tmp/local_subset_2k/run")
BATCH = 256


def _draw(light: bool):
    if not CONFIG.is_file():
        pytest.skip("local 2k prepared run is unavailable")
    config = OutcomeOfflineConfig.from_dict(read_json(CONFIG))
    index, pool, _identity, _fixed, _plan = prepare_inputs(config, OUTPUT)
    drawer = make_batch_drawer(index, pool, BATCH, light=light)
    rng = DeterministicRng(123456789)
    return drawer(rng)


def _sample_identity(sample):
    if hasattr(sample, "metadata"):
        return (int(sample.metadata["round_index"]), int(sample.metadata["game_id"]), int(sample.index))
    return (int(sample.round_index), int(sample.game_id), int(sample.index))


def test_light_drawer_matches_object_drawer():
    old = _draw(False)
    new = _draw(True)
    assert len(old.samples) == len(new.samples) == BATCH
    assert [_sample_identity(s) for s in old.samples] == [_sample_identity(s) for s in new.samples]
    assert old.value_samples is not None and new.value_samples is not None
    assert [_sample_identity(s) for s in old.value_samples] == [_sample_identity(s) for s in new.value_samples]
    assert old.references == new.references
    assert old.current_positions == new.current_positions
    assert old.history_positions == new.history_positions
    assert old.source_positions == new.source_positions
    # Light samples must be keys, not SelfPlaySample instances with array views.
    assert not hasattr(new.samples[0], "arrays")
    assert new.samples[0].round_index == old.samples[0].metadata["round_index"]
    assert new.samples[0].game_id == old.samples[0].metadata["game_id"]
    assert new.samples[0].index == old.samples[0].index
