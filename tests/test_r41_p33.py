from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from splendor.alphazero_replay import ReplayGame


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import run_r41_p33
    return run_r41_p33


def test_p33_queue_and_difference(runner):
    commands = subprocess.check_output(["scripts/r41_tmux.sh", "--dry-run", "p33"], text=True)
    assert commands.splitlines() == [f"+ python -u scripts/run_r41_p33.py --arm {a}" for a in "BCD"]
    d = runner.compare({0: 0., 1: .5}, {1: 1., 0: .5})
    assert d["ci95_pp"] == [50., 50.]
    with pytest.raises(ValueError):
        runner.compare({0: .5}, {1: .5})


def test_policy_overlay(runner, tmp_path):
    game = ReplayGame(146, "r42", 0, "train", 2, 1, Path("game"))
    old = ReplayGame(145, "r41", 0, "train", 2, 1, Path("old"))
    arrays = dict(candidate_offsets=np.array([0, 2, 4]), policy_weight=np.array([0., 1.]),
                  policy_target=np.array([1., 0., 0., 1.]), value_target=np.array([-1., 1.]))
    cache = SimpleNamespace(entries=1, sample=lambda g, i: SimpleNamespace(arrays=arrays) if g == game else None)
    index = SimpleNamespace(games=[old, game], cache=cache)
    file = tmp_path / "game-000000.npy"
    for invalid in ([0., 1., 0., 1.], [1., 0., .4, .4], [1., 0., 0., 1.]):
        np.save(file, invalid)
        with pytest.raises(ValueError):
            runner.overlay(index, tmp_path, [game.to_dict()], tmp_path)
    np.save(file, [1., 0., .3, .7])
    _, count = runner.overlay(index, tmp_path, [game.to_dict()], tmp_path)
    assert count == 1
    np.testing.assert_array_equal(arrays["policy_target"], np.load(file))
    np.testing.assert_array_equal(arrays["value_target"], [-1., 1.])


def test_p33_search_arms(runner, tmp_path):
    from r41_p33_search import configure
    from splendor.selfplay_fast import FastSelfPlayConfig, ExecutionConfig, PROTOCOL
    from splendor.mcts_policy import MCTSConfig
    ckpt = tmp_path / "model.pt"
    ckpt.touch()
    base = FastSelfPlayConfig(PROTOCOL, "archive", 146, str(ckpt), 10000, 25,
                              MCTSConfig(simulations=1024, determinizations=4, seed=765),
                              ExecutionConfig(backend="native_cpu", batch_interface="native"))
    for arm in "ABCD":
        cfg = configure(base, arm)
        assert cfg.search_config.simulations == 1024 and cfg.search_config.seed == 765
        assert cfg.add_root_noise == (arm in "AC")
        assert cfg.search_config.determinizations == (4 if arm in "AB" else 1)
        assert cfg.chance_widening == (None if arm in "AB" else {"k": 1., "alpha": .5})
