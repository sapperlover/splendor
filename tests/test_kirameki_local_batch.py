from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch

from splendor._state import GameState, PlayerState
from splendor.actions import (
    BuyMarket,
    TakePair,
    TakeDistinct,
)
from splendor.actor_critic import ActorCritic, ActorCriticConfig
from splendor.catalog import load_default_catalog
from splendor.contracts import DecisionRequest
from splendor.engine import GameEngine, IllegalActionError
from splendor.evaluation import SerializablePolicySpec
from splendor.features import FEATURE_SCHEMA_VERSION
from splendor.kirameki_local_batch import LocalBatch
from splendor.model import Color, DecisionPhase, Tier, TokenVector
from splendor.native_policy import NativeGreedyPolicy, NativePUCTSearchPolicy
from splendor.opponent_pool import load_frozen_actor_critic_checkpoint
from splendor.ppo import TRAINING_CHECKPOINT_FORMAT_VERSION
from splendor.replay import RULESET_ID, new_replay
from splendor.search_inference import FrozenSearchInference

pytest.importorskip("splendor._native_search")


@pytest.fixture(autouse=True, scope="module")
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("kirameki_local_batch") / "model.pt"
    with torch.random.fork_rng():
        torch.manual_seed(17)
        model = ActorCritic(
            ActorCriticConfig(
                card_hidden=8,
                noble_hidden=8,
                state_hidden=16,
                actor_hidden=16,
                critic_hidden=16,
            )
        ).eval()
    torch.save(
        {
            "format_version": TRAINING_CHECKPOINT_FORMAT_VERSION,
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "metadata": {"rules_version": RULESET_ID},
            "model_config": asdict(model.config),
            "model_state_dict": model.state_dict(),
        },
        path,
    )
    return path


def _engine(state: GameState, catalog, tmp_path: Path) -> GameEngine:
    return GameEngine(
        state, catalog, new_replay(catalog, 123, state.first_player), tmp_path / "failures"
    )


def _with_assets(
    state: GameState,
    catalog,
    *,
    purchased: tuple[tuple[str, ...], tuple[str, ...]] = ((), ()),
    tokens: tuple[TokenVector, TokenVector] = (TokenVector(), TokenVector()),
) -> GameState:
    moved_cards = set(purchased[0] + purchased[1])
    decks = state.decks
    for tier in Tier:
        decks = decks.replacing_tier(
            tier, tuple(card_id for card_id in decks.for_tier(tier) if card_id not in moved_cards)
        )
    players = tuple(
        PlayerState(
            tokens=tokens[player_id],
            purchased_card_ids=purchased[player_id],
            reserved_cards=(),
            noble_ids=(),
        )
        for player_id in (0, 1)
    )
    return replace(
        state,
        supply=state.supply.minus(tokens[0]).minus(tokens[1]),
        decks=decks,
        players=players,
    )


def _eligible_cards(state: GameState, catalog, noble_ids: tuple[str, ...]) -> tuple[str, ...]:
    required = {color: 0 for color in (Color.WHITE, Color.BLUE, Color.GREEN, Color.RED, Color.BLACK)}
    for noble_id in noble_ids:
        requirement = catalog.noble(noble_id).requirement
        for color in required:
            required[color] = max(required[color], requirement.for_color(color))
    deck_ids = set(state.decks.all_cards())
    chosen: list[str] = []
    for color, count in required.items():
        candidates = [
            card.card_id
            for card in catalog.cards
            if card.card_id in deck_ids and card.bonus is color and card.points == 0
        ]
        assert len(candidates) >= count
        chosen.extend(candidates[:count])
    return tuple(chosen)


def _aux_requests(initial_state: GameState, catalog, tmp_path: Path) -> list[DecisionRequest]:
    returning_state = _with_assets(
        initial_state,
        catalog,
        tokens=(TokenVector(white=2, blue=2, green=2, red=2, black=2), TokenVector()),
    )
    returning = _engine(returning_state, catalog, tmp_path).apply(
        TakeDistinct((Color.WHITE, Color.BLUE, Color.GREEN))
    )
    assert isinstance(returning, DecisionRequest)
    assert returning.observation.phase is DecisionPhase.RETURN_TOKENS

    payment_state = _with_assets(
        initial_state,
        catalog,
        tokens=(TokenVector(white=2, blue=2, green=2, red=2, black=1, gold=1), TokenVector()),
    )
    payment = None
    for card_id in payment_state.market.all_cards():
        engine = _engine(payment_state, catalog, tmp_path)
        try:
            candidate = engine.apply(BuyMarket(card_id))
        except IllegalActionError:
            continue
        if (
            isinstance(candidate, DecisionRequest)
            and candidate.observation.phase is DecisionPhase.PAYMENT
            and len(candidate.legal_actions) > 1
        ):
            payment = candidate
            break
    assert payment is not None

    cards = _eligible_cards(initial_state, catalog, ("N01", "N02"))
    noble_state = _with_assets(initial_state, catalog, purchased=(cards, ()))
    noble = _engine(noble_state, catalog, tmp_path).apply(TakePair(Color.BLUE))
    assert isinstance(noble, DecisionRequest)
    assert noble.observation.phase is DecisionPhase.CHOOSE_NOBLE
    assert len(noble.legal_actions) == 2
    return [payment, returning, noble]


def _single_candidate_payment(
    initial_state: GameState, catalog, tmp_path: Path
) -> DecisionRequest:
    colors = (Color.WHITE, Color.BLUE, Color.GREEN, Color.RED, Color.BLACK)
    for card_id in initial_state.market.all_cards():
        cost = catalog.card(card_id).cost
        tokens = TokenVector(*(cost.for_color(color) for color in colors))
        if tokens.total > 10:
            continue
        state = _with_assets(initial_state, catalog, tokens=(tokens, TokenVector()))
        try:
            request = _engine(state, catalog, tmp_path).apply(BuyMarket(card_id))
        except IllegalActionError:
            continue
        if (
            isinstance(request, DecisionRequest)
            and request.observation.phase is DecisionPhase.PAYMENT
            and len(request.legal_actions) == 1
        ):
            return request
    raise AssertionError("no single-candidate payment request found")


def test_greedy_cross_game_batch_matches_single_game(checkpoint: Path):
    catalog = load_default_catalog()
    spec = SerializablePolicySpec.greedy_checkpoint("local", checkpoint)
    batch = LocalBatch(spec, "cpu", capacity=4)
    seeds = (101, 202, 303, 404)
    states = [batch.new_game(seed) for seed in seeds]
    requests = [
        GameEngine.new(seed, first_player=seed % 2, catalog=catalog).decision()
        for seed in seeds
    ]
    assert all(isinstance(request, DecisionRequest) for request in requests)

    actions = batch.choose(list(zip(states, requests, strict=True)))

    model = load_frozen_actor_critic_checkpoint(checkpoint, device="cpu")
    evaluator = FrozenSearchInference(model, device="cpu")
    for state, request, action in zip(states, requests, actions, strict=True):
        expected = NativeGreedyPolicy(
            model, evaluator=evaluator, catalog=catalog
        ).choose(request)
        assert action == expected
        stats = batch.stats(state)
        assert stats["simulations"] == 0
        assert stats["decisions"] == 1
        assert state.main_policy.evaluator is batch.evaluator
    assert len({id(state.main_policy) for state in states}) == len(states)
    assert batch.evaluator.stats.batches == 1
    assert batch.evaluator.stats.positions == len(states)

    with pytest.raises(ValueError, match="at most once"):
        batch.choose([(states[0], requests[0]), (states[0], requests[0])])


def test_low_budget_native_search_cross_game_stats_and_seed_xor(checkpoint: Path):
    catalog = load_default_catalog()
    search_config = {
        "simulations": 4,
        "determinizations": 1,
        "seed": 100,
        "root_noise_fraction": 0.0,
        "fpu_reduction": 0.3,
        "c_puct": 1.0,
    }
    spec = SerializablePolicySpec.mcts_checkpoint(
        "local", checkpoint, search_config=search_config, search_backend="native"
    )
    batch = LocalBatch(spec, "cpu", capacity=3)
    policy_seeds = (7, 23, 41)
    game_seeds = (101, 202, 303)
    states = [batch.new_game(seed) for seed in policy_seeds]
    requests = [
        GameEngine.new(seed, first_player=seed % 2, catalog=catalog).decision()
        for seed in game_seeds
    ]
    assert all(isinstance(request, DecisionRequest) for request in requests)
    assert [state.main_policy.config.seed for state in states] == [
        search_config["seed"] ^ seed for seed in policy_seeds
    ]
    assert search_config["seed"] == 100

    actions = batch.choose(list(zip(states, requests, strict=True)))

    assert len(actions) == len(requests)
    for state, request, action in zip(states, requests, actions, strict=True):
        assert action in request.legal_actions
        stats = batch.stats(state)
        assert stats["simulations"] == 4
        assert stats["decisions"] == 1
        assert stats["searchable_decisions"] == 1
        assert stats["single_candidate_decisions"] == 0
        assert stats["determinizations"] == 1
        assert all(
            isinstance(key, str) and isinstance(value, (int, float))
            for key, value in stats.items()
        )
    assert sum(batch.stats(state)["simulations"] for state in states) == 12
    assert batch.runner.root_rows == len(states)
    assert any(size > 1 for size in batch.evaluator.stats.batch_sizes)


def test_auxiliary_phases_use_greedy_without_extra_simulations(
    checkpoint: Path, initial_state: GameState, catalog, tmp_path: Path
):
    spec = SerializablePolicySpec.mcts_checkpoint(
        "local",
        checkpoint,
        search_config={
            "simulations": 4,
            "determinizations": 1,
            "seed": 19,
            "root_noise_fraction": 0.0,
            "fpu_reduction": 0.3,
            "c_puct": 1.0,
        },
        search_backend="native",
    )
    batch = LocalBatch(spec, "cpu", capacity=4)
    state = batch.new_game(5)
    main_request = GameEngine.new(77, catalog=catalog).decision()
    assert isinstance(main_request, DecisionRequest)
    batch.choose([(state, main_request)])
    assert batch.stats(state)["simulations"] == 4
    assert batch.stats(state)["decisions"] == 1

    model = load_frozen_actor_critic_checkpoint(checkpoint, device="cpu")
    evaluator = FrozenSearchInference(model, device="cpu")
    greedy = NativeGreedyPolicy(model, evaluator=evaluator, catalog=catalog)
    for request in _aux_requests(initial_state, catalog, tmp_path):
        before = batch.stats(state)
        action = batch.choose([(state, request)])[0]
        after = batch.stats(state)
        assert request.observation.phase is not DecisionPhase.MAIN_ACTION
        assert action == greedy.choose(request)
        assert after["simulations"] == before["simulations"] == 4
        assert after["decisions"] == before["decisions"] + 1
        assert after["searchable_decisions"] == before["searchable_decisions"]

    before = batch.stats(state)
    batches_before = batch.evaluator.stats.batches
    positions_before = batch.evaluator.stats.positions
    single = _single_candidate_payment(initial_state, catalog, tmp_path)
    assert len(single.legal_actions) == 1
    assert batch.choose([(state, single)]) == [single.legal_actions[0]]
    after = batch.stats(state)
    assert after["simulations"] == before["simulations"] == 4
    assert after["decisions"] == before["decisions"] + 1
    assert after["single_candidate_decisions"] == before["single_candidate_decisions"] + 1
    assert batch.evaluator.stats.batches == batches_before
    assert batch.evaluator.stats.positions == positions_before

    assert isinstance(state.main_policy, NativePUCTSearchPolicy)
    assert state.main_policy.stats.simulations == 4
    assert state.greedy_policy.stats.simulations == 0


def test_rejects_unsupported_spec_before_loading(checkpoint: Path):
    python_spec = SerializablePolicySpec.mcts_checkpoint(
        "python", checkpoint, search_config={"simulations": 2, "determinizations": 1}
    )
    with pytest.raises(ValueError, match="native mcts_checkpoint"):
        LocalBatch(python_spec, "cpu", capacity=1)


def test_real_batched_pair_store_refill_and_resume(checkpoint, tmp_path):
    import json
    import shutil

    from splendor.evaluation import FixedEvaluationConfig, run_fixed_evaluation

    root = Path(__file__).resolve().parents[1]
    if not (root / "runtime/kirameki_engine_20261208").is_dir() or not shutil.which("node"):
        pytest.skip("downloaded engine and Node required")
    raw = json.loads((root / "configs/kirameki/batch_boshen_greedy_2000pairs.json").read_text())
    raw.update(pairs=2, device="cpu", bootstrap_resamples=0)
    raw["policy_a"]["checkpoint"] = str(checkpoint)
    raw["policy_b"]["kirameki"].update(backend="wasm_cpu", active_games=2)
    config = FixedEvaluationConfig.from_dict(raw)
    output = tmp_path / "greedy.json"
    run = run_fixed_evaluation(config, output)
    assert run.summary["passed"] and run.summary["completed_pairs"] == 2
    assert run.summary["execution_stats"]["site_inference"]["max_rows"] == 2
    for pair_id, games in run.pair_records.items():
        assert len(games) == 2
        assert {r["game_seed"] for r in games} == {config.game_seeds[pair_id]}
        assert {r["kirameki"]["local_seat"] for r in games} == {0, 1}
        for game in games:
            assert game["policy_a_stats"]["simulations"] == 0
            assert game["policy_b_stats"]["simulations"] == 0
            assert len(game["kirameki"]["site_moves"]) == game["decision_count"]
    before = {p: p.read_bytes() for p in run.game_log_root.glob("pair-*.jsonl")}
    assert len(before) == 2
    run_fixed_evaluation(config, output, resume=True)
    assert all(p.read_bytes() == data for p, data in before.items())
