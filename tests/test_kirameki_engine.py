"""Regression tests for the downloaded Kirameki website engine bridge."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest

from splendor.actions import BuyMarket, ClaimNoble, Pay, ReturnTokens
from splendor.catalog import load_default_catalog
from splendor.evaluation import FixedEvaluationConfig, SerializablePolicySpec
from splendor.kirameki_engine import (
    LEVEL_PRESETS,
    KiramekiEngineBridge,
    KiramekiSettings,
    engine_identity,
    settings_from_mapping,
)
from splendor.kirameki_live import (
    SITE_CARD_IDS,
    SITE_NOBLE_IDS,
    request_from_snapshot,
)
from splendor.model import DecisionPhase, TokenVector
from splendor.random_policy import RandomPolicy


ROOT = Path(__file__).resolve().parents[1]
ENGINE_DIR = ROOT / "runtime/kirameki_engine_20261208"
FIXTURES = Path(__file__).parent / "fixtures"
CASES = json.loads((FIXTURES / "kirameki_public_cases.json").read_text(encoding="utf-8"))
MATE_CASE = json.loads((FIXTURES / "kirameki_mate_case.json").read_text(encoding="utf-8"))

pytestmark = pytest.mark.skipif(
    not ENGINE_DIR.is_dir() or shutil.which("node") is None,
    reason="downloaded Kirameki engine and Node.js are required",
)


class _SequencePolicy:
    def __init__(self, *actions: object) -> None:
        self._actions = iter(actions)

    def choose(self, request: object) -> object:
        del request
        return next(self._actions)


def _settings(level_id: str, **overrides: object) -> KiramekiSettings:
    value = {
        "engine_dir": str(ENGINE_DIR),
        "level_id": level_id,
        "backend": "wasm_cpu",
        "ponder_mode": "disabled",
        "tuning": {level_id: {"simulations": 8}},
    }
    value.update(overrides)
    return settings_from_mapping(value)


def test_presets_and_asset_identity_cover_both_models():
    assert LEVEL_PRESETS["bga1000-v5"]["simulations"] == 800
    assert LEVEL_PRESETS["bga1000-v5"]["leaf_batch_size"] == 8
    assert LEVEL_PRESETS["bga1000-v5"]["mate_probe_ms"] == 150
    assert LEVEL_PRESETS["phoenix-v1"]["simulations"] == 20000
    assert LEVEL_PRESETS["phoenix-v1"]["leaf_batch_size"] == 64
    assert LEVEL_PRESETS["phoenix-v1"]["mate_probe_ms"] == 1000
    assert LEVEL_PRESETS["phoenix-v1"]["mate_probe_depth"] == 4
    assert LEVEL_PRESETS["phoenix-v1"]["chance_widening"] == {"base": 1.0, "alpha": 0.5}

    for level_id, weights in (
        ("bga1000-v5", "engine/h128l3_long100k.d6d7f012ff.onnx"),
        ("phoenix-v1", "engine/h384l8_v4v5.9d2be2d02e.onnx"),
    ):
        identity = engine_identity(_settings(level_id))
        assert identity["level_id"] == level_id
        assert identity["weights"] == weights
        assert len(identity["files_sha256"]) == 16
        assert identity["weights_sha256"] == identity["files_sha256"][weights]


def test_phoenix_ponder_must_be_explicit_and_fixed_budget_is_reproducible():
    raw = {"engine_dir": str(ENGINE_DIR), "level_id": "phoenix-v1"}
    with pytest.raises(ValueError, match="explicit ponder_mode"):
        settings_from_mapping(raw)
    settings = settings_from_mapping(
        {
            **raw,
            "ponder_mode": "fixed_simulations",
            "ponder_simulations": 37,
            "tuning": {"phoenix-v1": {"simulations": 100}},
        }
    )
    assert settings.effective_simulations() == 137
    assert settings.preset["ponder"] is True
    assert settings.to_dict()["ponder_mode"] == "fixed_simulations"


def test_fixture_buy_with_gold_maps_exact_payment():
    request = request_from_snapshot(CASES[4])
    chosen = BuyMarket(SITE_CARD_IDS[29])
    payment = Pay(TokenVector(0, 1, 1, 0, 1, 1))
    policy = _SequencePolicy(chosen, payment)

    from splendor.kirameki_engine import select_site_action_index

    index, local_action, followup = select_site_action_index(
        CASES[4], request, policy, catalog=load_default_catalog()
    )
    assert index == 16
    assert local_action == chosen
    assert followup == payment
    assert CASES[4]["state"]["legal_actions"][index]["usi"] == "buy:C29/pay:W0U1G1R0K1D1"


def test_fixture_return_phase_maps_one_token_click():
    request = request_from_snapshot(CASES[6])
    assert request.observation.phase is DecisionPhase.RETURN_TOKENS
    token = ReturnTokens(TokenVector(1, 0, 0, 0, 0, 0))

    from splendor.kirameki_engine import select_site_action_index

    index, _, followup = select_site_action_index(
        CASES[6], request, _SequencePolicy(token), catalog=load_default_catalog()
    )
    assert followup is None
    assert CASES[6]["state"]["legal_actions"][index]["usi"] == "return:W"


def test_site_noble_choice_maps_through_site_order():
    actions = [
        {"index": 0, "type": 5, "noble_choice": 0},
        {"index": 1, "type": 5, "noble_choice": 1},
    ]
    payload = {"state": {"legal_actions": actions}}
    request = SimpleNamespace(observation=SimpleNamespace(phase=DecisionPhase.CHOOSE_NOBLE))
    chosen = ClaimNoble(SITE_NOBLE_IDS[1])

    from splendor.kirameki_engine import select_site_action_index

    index, local_action, followup = select_site_action_index(
        payload, request, _SequencePolicy(chosen), catalog=load_default_catalog()
    )
    assert index == 1
    assert local_action == chosen
    assert followup is None


def test_proven_mate_action_wins_over_normal_search():
    settings = _settings(
        "bga1000-v5",
        tuning={"bga1000-v5": {"simulations": 16, "mateProbeMs": 150, "mateProbeDepth": 3}},
    )
    bridge = KiramekiEngineBridge(settings)
    try:
        probe = bridge.probe_mate(
            seed=MATE_CASE["seed"],
            moves=MATE_CASE["moves"],
            ms=150,
            depth=3,
        )
        assert probe["attempted"] is True
        assert probe["proven"] is True
        assert probe["actionId"] == MATE_CASE["actionId"]
        assert probe["provenUsi"] == MATE_CASE["usi"]

        payload = bridge.new_game(
            MATE_CASE["seed"],
            human_seat=MATE_CASE["human_seat_for_ai_to_move"],
            level_id="bga1000-v5",
            moves=MATE_CASE["moves"],
        )
        payload = bridge.ai_action()
        assert payload["last_move"]["usi"] == MATE_CASE["usi"]
        assert payload["last_move"]["player"] == 1
    finally:
        bridge.close()


@pytest.mark.parametrize("level_id", ["bga1000-v5", "phoenix-v1"])
@pytest.mark.parametrize(
    "backend",
    [
        "wasm_cpu",
        pytest.param(
            "webgpu",
            marks=pytest.mark.skipif(
                __import__("os").environ.get("SPLENDOR_KIRAMEKI_TEST_WEBGPU") != "1",
                reason="requires Dawn and a physical Vulkan GPU",
            ),
        ),
    ],
)
def test_both_levels_real_one_decision_smoke(level_id: str, backend: str):
    settings = _settings(level_id, backend=backend)
    bridge = KiramekiEngineBridge(settings)
    try:
        if backend == "webgpu":
            assert bridge.gpu_info["backend"] == "webgpu"
            assert bridge.gpu_info["vendor"]
        payload = bridge.new_game(100000, human_seat=0, level_id=level_id)
        # Seat 0 is the local side; let it take a legal action, then let the
        # downloaded website model make exactly one real inference + search.
        payload = bridge.human_action(0)
        payload = bridge.ai_action()
        assert payload["last_move"]["usi"]
        assert payload["last_move"]["player"] == 1
        assert payload["termination_reason"] is None
    finally:
        bridge.close()


def test_kirameki_configuration_uses_separate_inference_devices():
    local = SerializablePolicySpec.greedy_checkpoint("local", ROOT / "unused.pt")
    kirameki = SerializablePolicySpec.from_dict(
        {
            "name": "宝神",
            "kind": "kirameki",
            "kirameki": _settings("bga1000-v5", backend="webgpu", webgpu_adapter="NVIDIA").to_dict(),
        }
    )
    assert kirameki.to_dict()["kind"] == "kirameki"
    assert kirameki.to_dict()["kirameki"]["engine_dir"] == str(ENGINE_DIR.resolve())

    config = FixedEvaluationConfig(
        policy_a=local,
        policy_b=kirameki,
        game_seeds=(1,),
        device="cuda",
    )
    serialized = config.to_dict()
    assert serialized["device"] == "cuda"
    assert serialized["policy_b"]["kirameki"]["backend"] == "webgpu"
    assert serialized["policy_b"]["kirameki"]["webgpu_adapter"] == "NVIDIA"
    with pytest.raises(ValueError, match="parallel evaluation requires CPU inference"):
        FixedEvaluationConfig(
            policy_a=local,
            policy_b=kirameki,
            game_seeds=(1,),
            device="cuda",
            workers=2,
        )
    with pytest.raises(ValueError, match="batched GPU execution"):
        FixedEvaluationConfig(
            policy_a=local,
            policy_b=kirameki,
            game_seeds=(1,),
            execution={"backend": "native_cuda_pool"},
        )
    with pytest.raises(ValueError, match="exactly one Kirameki"):
        FixedEvaluationConfig(
            policy_a=kirameki,
            policy_b=kirameki,
            game_seeds=(1,),
        )


def test_requested_webgpu_fails_when_dawn_is_missing(tmp_path: Path):
    settings = _settings("bga1000-v5", backend="webgpu", webgpu_package_dir=str(tmp_path))
    with pytest.raises(RuntimeError, match="Dawn webgpu is missing"):
        KiramekiEngineBridge(settings)


@pytest.mark.skipif(
    __import__("os").environ.get("SPLENDOR_KIRAMEKI_FULL_PAIR") != "1",
    reason="set SPLENDOR_KIRAMEKI_FULL_PAIR=1 to run the ~2 minute low-budget pair",
)
def test_full_low_budget_pair_against_boshen(tmp_path: Path):
    from splendor.kirameki_engine import play_kirameki_game

    settings = _settings("bga1000-v5")
    bridge = KiramekiEngineBridge(settings)
    catalog = load_default_catalog()
    try:
        results = []
        for game_in_pair in (0, 1):
            result, meta = play_kirameki_game(
                pair_id=0,
                game_in_pair=game_in_pair,
                game_seed=12345,
                policy_seeds=(0, 1),
                local_policy=RandomPolicy(7 + game_in_pair),
                local_id=0,
                kirameki=settings,
                bridge=bridge,
                catalog=catalog,
                failure_dir=tmp_path / f"game-{game_in_pair}",
                max_completed_turns=400,
                policy_names=("random", "bga1000-v5"),
            )
            results.append(result)
            assert meta["local_seat"] == game_in_pair
        assert [result.game_in_pair for result in results] == [0, 1]
        assert all(result.game_seed == 12345 for result in results)
        assert all(result.status.value == "natural_terminal" for result in results)
        assert all(result.normal_end for result in results)
        assert all(result.scores is not None for result in results)
        assert all(result.winner_id in (0, 1) for result in results)
    finally:
        bridge.close()


def _panel(name):
    return json.loads((ROOT / "configs/kirameki" / f"batch_{name}_2000pairs.json").read_text())


def test_batch_panel_contract():
    for name in ("boshen_greedy", "phoenix_greedy", "boshen_s800n1"):
        config = FixedEvaluationConfig.from_dict(_panel(name))
        assert len(config.game_seeds) == 2000
        assert FixedEvaluationConfig.from_dict(config.to_dict()).to_dict() == config.to_dict()
        settings = settings_from_mapping(config.policy_b.kirameki)
        play = settings.effective_tuning()[settings.level_id]
        assert play["mateProbeMs"] == 0 and play["ponder"] is False
        if name.endswith("_greedy"):
            assert settings.effective_simulations() == 0
        else:
            assert settings.effective_simulations() == 800
            assert play["leafBatch"] == 8

    bad = _panel("boshen_s800n1")
    bad["policy_a"]["search_config"]["simulations"] = 400
    with pytest.raises(ValueError, match="equal native"):
        FixedEvaluationConfig.from_dict(bad)
    with pytest.raises(ValueError, match="bga1000-v5"):
        _settings("phoenix-v1", mode="turn_search")
    with pytest.raises(ValueError, match="cannot override"):
        _settings("bga1000-v5", mode="turn_search", tuning={"bga1000-v5": {"mateProbeMs": 1}})
    with pytest.raises(ValueError, match="cannot override"):
        _settings("bga1000-v5", mode="turn_search", tuning={"bga1000-v5": {"leafBatch": 64}})
    with pytest.raises(ValueError, match="ponder disabled"):
        _settings("bga1000-v5", mode="greedy", ponder_mode="fixed_simulations", ponder_simulations=2)


@pytest.mark.parametrize("level", ["bga1000-v5", "phoenix-v1"])
def test_real_greedy_batch_is_root_only_and_matches_single(level):
    bridge = KiramekiEngineBridge(_settings(level, mode="greedy", tuning={}))
    try:
        def play(slots):
            bridge.call({"cmd": "batchStep", "items": [
                {"slot": slot, "seed": seed, "seat": 1} for slot, seed in slots
            ]})
            return bridge.call({"cmd": "batchStep", "items": [{"slot": i} for i, _ in slots]})

        both = play([(0, 7), (1, 21)])
        assert both["stats"]["batches"] == 1
        assert both["stats"]["max_rows"] == 2
        for i, seed in enumerate((7, 21)):
            row = both["results"][i]
            assert row["counts"]["simulations"] == row["counts"]["mate_probe_calls"] == 0
            assert row["counts"]["model_positions"] == row["counts"]["greedy_decisions"] == 1
            single = play([(i + 2, seed)])
            assert row["moves"] == single["results"][0]["moves"]
    finally:
        bridge.close()


def test_boshen_real_800_no_mate_and_pending_is_greedy():
    settings = _settings("bga1000-v5", mode="turn_search", tuning={})
    bridge = KiramekiEngineBridge(settings)
    try:
        # A proven mate, an ordinary opening, and the pending token return
        # immediately after the blind reservation in the recorded game.
        moves = MATE_CASE["moves"]
        n = moves.index("return:R")
        bridge.call({"cmd": "batchStep", "items": [
            {"slot": 0, "seed": 1, "seat": 0, "moves": moves},
            {"slot": 1, "seed": 7, "seat": 1},
            {"slot": 2, "seed": 1, "seat": 0, "moves": moves[:n]},
        ]})
        response = bridge.call({"cmd": "batchStep", "items": [{"slot": i} for i in range(3)]})
        mate, opening, pending = response["results"]
        for row in (mate, opening):
            assert row["counts"]["simulations"] == 800
            assert row["counts"]["search_decisions"] == 1
            assert row["counts"]["mate_probe_calls"] == 0
        assert pending["counts"]["simulations"] == 0
        assert pending["counts"]["greedy_decisions"] == 1
        assert pending["moves"][0]["usi"].startswith("return:")
        assert 8 < response["stats"]["max_rows"] <= 17
    finally:
        bridge.close()
