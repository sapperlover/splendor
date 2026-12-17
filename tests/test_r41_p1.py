from argparse import Namespace
from dataclasses import replace
from pathlib import Path
import sys

import pytest
import torch

from splendor import random_budget_iteration as iteration
from splendor.alphazero_checkpoint import load_alphazero_checkpoint
from splendor.alphazero_recording import read_json, sha256, write_json
from splendor.opponent_pool import load_frozen_actor_critic_checkpoint
from test_random_budget_iteration import driver_case


@pytest.fixture
def p1(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import run_r41_p1
    return run_r41_p1


def test_replay_dual_warm_start_resume_and_compose(tmp_path, monkeypatch, p1):
    cfg = replace(driver_case(tmp_path, monkeypatch, outcome_lambda=0.8), initial_history_is_online=True)
    root = tmp_path / "source"
    iteration.run(cfg, root, rounds=1)
    source = root / "rounds/round-000"
    frozen = {path: sha256(path) for path in source.glob("*.json")}
    output = tmp_path / "p1"
    monkeypatch.setattr(p1, "BASE", (2, 2))
    monkeypatch.setattr(p1, "STEPS", (0, 1, 2, 4))
    monkeypatch.setattr(iteration, "generate", lambda *a, **k: pytest.fail("unexpected collection"))
    plan, parent = p1.prepare(source, output)
    p1.train(output, plan, parent, 2, "short")
    assert p1.prepare(source, output) == (plan, parent)
    p1.train(output, plan, parent, 4, "rest")
    p1.train(output, plan, parent, 4, "skip")
    assert all(sha256(path) == digest for path, digest in frozen.items())
    check = output / "dual/checkpoints"
    assert read_json(output / "dual/training.json")["steps_completed"] == 4
    for pair in [(0, 2), (1, 4), (2, 0)]:
        path = p1.candidate(output, plan, parent, pair)
        assert p1.candidate(output, plan, parent, pair) == path
        model = load_frozen_actor_critic_checkpoint(path)
        for branch, step in zip(("policy_model", "value_model"), pair):
            source_ckpt = check / ("initial.pt" if step == 0 else f"step-{step:09d}.pt")
            saved = load_alphazero_checkpoint(source_ckpt)
            for key, tensor in getattr(model, branch).state_dict().items():
                assert torch.equal(tensor, saved.model_state_dict[f"{branch}.{key}"])
    labels = read_json(output / "dual/lambda_targets.json")
    labels["outcome_lambda"] = 0.6
    write_json(output / "dual/lambda_targets.json", labels)
    with pytest.raises(ValueError, match="frozen replay"):
        p1.prepare(source, output)


def test_p1_panels_and_no_value_greedy(p1, monkeypatch):
    args = Namespace(stage="screen", panel="all", mode="greedy")
    panels = p1.matchups(args)
    assert len(panels) == 3 and all(a[1] == b[1] for a, b in panels)
    args.mode = "search"
    assert len(p1.matchups(args)) == 7
    args.panel = "priority"
    assert len(p1.matchups(args)) == 3
    args.stage, args.policy, args.value = "confirm", 1000, 6000
    assert p1.matchups(args) == [((1000, 6000), p1.BASE), ((1000, 6000), None), (p1.BASE, None)]
    probe = p1.panel_config((1000, 3000), p1.BASE, "greedy", False)
    final = p1.panel_config((1000, 6000), None, "search", True)
    assert probe["seed_start"] + probe["pairs"] <= final["seed_start"]
    assert probe["execution"]["search_workers"] == 14
    assert final["pairs"] == 2000 and final["execution"]["total_active_games"] == 4000
    for side in ("policy_a", "policy_b"):
        cfg = final[side]["search_config"]
        assert (cfg["simulations"], cfg["determinizations"], cfg["root_noise_fraction"]) == (128, 1, 0)
    monkeypatch.setattr(sys, "argv", ["p1", "--stage", "screen", "--mode", "greedy",
                                      "--panel", "p3000_v6000", "--dry-run"])
    with pytest.raises(SystemExit) as exc:
        p1.main()
    assert exc.value.code == 2
