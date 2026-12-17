from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from splendor.evaluation import FixedEvaluationConfig


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def arena_module(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import r41_p3_arena

    return r41_p3_arena


def _configs_from_dry_run(module, capsys, tmp_path, checkpoint, candidates, budget, pairs=8):
    output = tmp_path / "out"
    plan = module.arena(checkpoint, output, candidates, budget, pairs, True)
    printed = json.loads(capsys.readouterr().out)
    assert printed == plan
    assert not output.exists()
    return plan["configs"]


def _summary_for(config, *, score=0.6):
    pairs = len(config.game_seeds)
    return {
        "passed": True,
        "completed_pairs": pairs,
        "total_pairs": pairs,
        "total_games": 2 * pairs,
        "valid_games": 2 * pairs,
        "a_wins": 1,
        "draws": 0,
        "a_losses": 1,
        "win_rate_score": score,
        "a_first": {"games": pairs, "valid_games": pairs, "wins": 1, "draws": 0,
                    "losses": 0, "win_rate_score": 0.75},
        "a_second": {"games": pairs, "valid_games": pairs, "wins": 0, "draws": 0,
                     "losses": 1, "win_rate_score": 0.25},
        "paired_bootstrap": {"mean": score, "lower": 0.4, "upper": 0.8,
                             "resamples": 10000},
        "mean_completed_player_turns": 40.0,
        "mean_decisions": 60.0,
        "policy_cycle_draws": 0,
        "engineering_truncations": 0,
        "exceptions": 0,
        "illegal_actions": 0,
        "invariant_failures": 0,
        "checkpoint_identity": {
            "policy_a": {"path": str(config.policy_a.checkpoint), "sha256": "a" * 64},
            "policy_b": {"path": str(config.policy_b.checkpoint), "sha256": "a" * 64},
        },
    }


def test_configs_preserve_budget_search_and_seed_schedule(arena_module, tmp_path, capsys):
    checkpoint = tmp_path / "checkpoint.pt"
    candidates = list(arena_module.CANDIDATES)
    configs_1024 = _configs_from_dry_run(
        arena_module, capsys, tmp_path, checkpoint, candidates, 1024, 16
    )
    configs_3072 = _configs_from_dry_run(
        arena_module, capsys, tmp_path, checkpoint, candidates, 3072, 16
    )
    assert not (tmp_path / "out").exists()

    for budget, configs in ((1024, configs_1024), (3072, configs_3072)):
        game_seeds = None
        for candidate, raw in configs.items():
            parsed = FixedEvaluationConfig.from_dict(raw)
            assert len(parsed.game_seeds) == 16
            if game_seeds is None:
                game_seeds = parsed.game_seeds
            else:
                assert parsed.game_seeds == game_seeds
            assert raw["pairs"] == 16
            assert raw["execution"]["total_active_games"] == 2000
            assert raw["execution"]["precision"] == "float32"
            assert raw["execution"]["backend"] == "native_cuda_pool"
            assert raw["execution"]["search_workers"] == 12
            assert raw["policy_a"]["name"] == candidate
            assert raw["policy_b"]["name"] == arena_module.OPPONENT_NAME
            assert raw["policy_a"]["checkpoint"] == str(checkpoint.resolve())
            assert raw["policy_b"]["checkpoint"] == str(checkpoint.resolve())
            assert raw["policy_a"]["search_backend"] == "native_chance"
            assert raw["policy_b"]["search_backend"] == "native"
            assert raw["policy_a"]["search_config"]["simulations"] == budget
            assert raw["policy_a"]["search_config"]["determinizations"] == 1
            assert raw["policy_b"]["search_config"]["simulations"] == budget
            assert raw["policy_b"]["search_config"]["determinizations"] == 4
            for side in ("policy_a", "policy_b"):
                search = raw[side]["search_config"]
                assert search["c_puct"] == 1.0
                assert search["fpu_reduction"] == 0.3
                assert search["root_noise_fraction"] == 0.0
                assert search["seed"] == arena_module.SEEDS[budget]["search_seed"]
            assert raw["policy_a"].get("chance_widening") == arena_module.CANDIDATES[candidate]
            assert "chance_widening" not in raw["policy_b"]

    assert "chance_widening" not in configs_1024["chance"]["policy_a"]
    assert configs_1024["cpw025"]["policy_a"]["chance_widening"] == {"k": 0.25, "alpha": 0.5}
    assert configs_1024["cpw05"]["policy_a"]["chance_widening"] == {"k": 0.5, "alpha": 0.5}
    assert configs_1024["cpw1"]["policy_a"]["chance_widening"] == {"k": 1.0, "alpha": 0.5}

    seeds_1024 = set(FixedEvaluationConfig.from_dict(configs_1024["chance"]).game_seeds)
    seeds_3072 = set(FixedEvaluationConfig.from_dict(configs_3072["chance"]).game_seeds)
    assert seeds_1024.isdisjoint(seeds_3072)
    assert set(arena_module.SEEDS[1024].values()).isdisjoint(arena_module.SEEDS[3072].values())


@pytest.mark.parametrize(
    "kwargs",
    (
        {"candidates": []},
        {"candidates": ["chance", "chance"]},
        {"candidates": ["native"]},
        {"budget": 2048},
        {"pairs": 0},
    ),
)
def test_invalid_arena_arguments_are_rejected(arena_module, tmp_path, kwargs):
    args = {
        "checkpoint": tmp_path / "checkpoint.pt",
        "output": tmp_path / "out",
        "candidates": ["chance"],
        "budget": 1024,
        "pairs": 4,
        "dry_run": True,
    }
    args.update(kwargs)
    with pytest.raises(ValueError):
        arena_module.arena(**args)
    assert not (tmp_path / "out").exists()


def test_arena_writes_configs_results_summary_and_reuses_completed(
    arena_module, tmp_path, monkeypatch
):
    checkpoint = tmp_path / "checkpoint.pt"
    output = tmp_path / "out"
    calls = []

    def fake_run(config, output_path, *, resume, require_scored_pairs, record_completion, **progress):
        calls.append((Path(output_path), resume, require_scored_pairs, record_completion))
        summary = _summary_for(config)
        Path(output_path).write_text(json.dumps(summary), encoding="utf-8")
        return SimpleNamespace(summary=summary)

    monkeypatch.setattr(arena_module, "run_fixed_evaluation", fake_run)
    first = arena_module.arena(checkpoint, output, ["chance", "cpw05"], 1024, 4, False)
    budget_dir = output / "arena" / "s1024"
    assert calls == [
        (budget_dir / "chance.json", False, True, True),
        (budget_dir / "cpw05.json", False, True, True),
    ]
    for candidate in ("chance", "cpw05"):
        config = json.loads((budget_dir / "configs" / f"{candidate}.json").read_text())
        assert config == arena_module.panel_config(candidate, checkpoint, 1024, 4)
        assert (budget_dir / f"{candidate}.json").is_file()
        assert first["panels"][candidate]["completed_pairs"] == 4
        assert first["panels"][candidate]["win_rate_score"] == 0.6
    summary = json.loads((budget_dir / "summary.json").read_text())
    assert summary == first
    assert summary["seeds"] == arena_module.SEEDS[1024]
    assert summary["candidates"] == ["chance", "cpw05"]
    assert summary["checkpoint"] == {"path": str(checkpoint.resolve()), "sha256": "a" * 64}

    def cached_summary(config, result_path):
        path = Path(result_path)
        return json.loads(path.read_text()) if path.exists() else None

    monkeypatch.setattr(arena_module, "read_completed_fixed_summary", cached_summary)
    second = arena_module.arena(checkpoint, output, ["chance", "cpw05"], 1024, 4, False)
    assert len(calls) == 2
    assert second == first


def test_existing_result_without_completion_resumes_and_config_drift_fails(
    arena_module, tmp_path, monkeypatch
):
    checkpoint = tmp_path / "checkpoint.pt"
    output = tmp_path / "out"
    calls = []

    def fake_run(config, output_path, *, resume, require_scored_pairs, record_completion, **progress):
        calls.append((Path(output_path), resume))
        summary = _summary_for(config)
        Path(output_path).write_text(json.dumps(summary), encoding="utf-8")
        return SimpleNamespace(summary=summary)

    monkeypatch.setattr(arena_module, "run_fixed_evaluation", fake_run)
    arena_module.arena(checkpoint, output, ["chance"], 1024, 4, False)
    arena_module.arena(checkpoint, output, ["chance"], 1024, 4, False)
    assert calls == [((output / "arena/s1024/chance.json"), False),
                     ((output / "arena/s1024/chance.json"), True)]

    config_path = output / "arena/s1024/configs/chance.json"
    config = json.loads(config_path.read_text())
    config["policy_a"]["search_config"]["c_puct"] = 1.5
    config_path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="frozen arena config differs"):
        arena_module.arena(checkpoint, output, ["cpw1", "chance"], 1024, 4, False)
    assert len(calls) == 2
    assert not (output / "arena/s1024/configs/cpw1.json").exists()

    config_path.write_text(
        json.dumps(arena_module.panel_config("chance", checkpoint, 1024, 4)),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="frozen arena config differs"):
        arena_module.arena(checkpoint, output, ["chance"], 1024, 8, False)
    assert len(calls) == 2

    orphan = tmp_path / "orphan"
    orphan_result = orphan / "arena/s1024/cpw1.json"
    orphan_result.parent.mkdir(parents=True)
    orphan_result.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="without frozen config"):
        arena_module.arena(checkpoint, orphan, ["cpw1"], 1024, 4, False)
    assert len(calls) == 2


def test_dry_run_never_writes_even_when_output_exists(arena_module, tmp_path, monkeypatch):
    checkpoint = tmp_path / "checkpoint.pt"
    output = tmp_path / "out"
    existing = output / "sentinel.txt"
    existing.parent.mkdir()
    existing.write_text("keep", encoding="utf-8")
    before = {path: path.read_bytes() for path in output.rglob("*") if path.is_file()}
    monkeypatch.setattr(
        arena_module,
        "run_fixed_evaluation",
        lambda *args, **kwargs: pytest.fail("dry-run started evaluation"),
    )
    arena_module.arena(checkpoint, output, ["chance", "cpw1"], 3072, 4, True)
    after = {path: path.read_bytes() for path in output.rglob("*") if path.is_file()}
    assert before == after
