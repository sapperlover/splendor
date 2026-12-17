from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
import json
import os
import weakref

import numpy as np
import pytest
import torch

from splendor import online_lambda, random_budget_iteration as iteration
from splendor.alphazero_checkpoint import load_alphazero_checkpoint
from splendor.alphazero_loop import LoopSeeds, SelfPlaySection
from splendor.alphazero_recording import sha256
from splendor.alphazero_replay import PositionPool, ReplayGame, ReplayIndex
from splendor.alphazero_train import AlphazeroLearner, LearnerConfig
from splendor.compact_game_cache import CompactGameCache
from splendor.engine import GameEngine
from splendor.entity_attention import EntityAttention
from splendor.features import encode_decision
from splendor.features import FEATURE_SCHEMA_VERSION
from splendor.fixed_holdout import FixedHoldout, PROTOCOL as HOLDOUT_PROTOCOL, check_disjoint
from splendor.six_round_holdout import HoldoutSchedule, check_settings
from splendor.offline_train import _digest
from splendor.offline_train import make_index
from splendor.rng import DeterministicRng
from splendor.selfplay_data import DATA_SCHEMA_V3, STATE_FIELDS, collate_selfplay_samples


def test_policy_quotas_are_exact_cumulative_sixths():
    for numerator in range(1, 7):
        total = 0
        for step in range(1, 1001):
            total += iteration.new_policy_quota(step, 256, numerator * 4000, 24000)
            assert total == step * 256 * numerator // 6


def test_online_pipeline_uses_4090d_collection_and_evaluation_presets():
    root = Path(__file__).resolve().parents[1]
    config = json.loads(
        (root / "configs/entity_attention_v1/lambda161924_fpu_p60k_iteration_20261124.json").read_text())
    cfg = iteration.Config.from_dict(config)
    assert cfg.training_workers == 4
    assert cfg.loader_workers == 12
    assert cfg.validation_workers == 8
    assert cfg.retained_cache_bytes == 17179869184
    assert cfg.learner.validation_batch_size == 2048
    assert cfg.selfplay.execution["search_workers"] == 12
    assert cfg.selfplay.execution["total_active_games"] == 2000
    assert cfg.selfplay.execution["max_batch_wait_ms"] == 5
    assert cfg.selfplay.execution["batch_buckets"] == [64, 128, 256, 500]
    assert cfg.selfplay.execution["candidate_buckets"] == [16, 32, 48, 64]
    cloud = cfg.search_evaluation["execution"]
    assert {name: cloud[name] for name in (
        "backend", "search_workers", "total_active_games", "max_batch_size", "local_microbatch",
        "pipeline_slots", "batch_buckets", "candidate_buckets", "max_batch_wait_ms", "shared_slots",
        "shared_candidate_width", "precision", "compile_mode",
    )} == {
        "backend": "native_cuda_pool", "search_workers": 12, "total_active_games": 2000,
        "max_batch_size": 500, "local_microbatch": 128, "pipeline_slots": 2,
        "batch_buckets": [64, 128, 256, 500], "candidate_buckets": [32, 48, 64],
        "max_batch_wait_ms": 1, "shared_slots": 2, "shared_candidate_width": 256,
        "precision": "float32", "compile_mode": "native-cudagraph",
    }
    greedy = json.loads((root / "configs/entity_attention_v1/evaluation_greedy_r43.json").read_text())
    assert cfg.greedy_evaluation["device"] == "cpu"
    assert cfg.greedy_evaluation["workers"] == 12
    assert "execution" not in cfg.greedy_evaluation
    assert greedy["device"] == "cpu"
    assert greedy["workers"] == 8
    assert "execution" not in greedy
    for path in (
        root / "configs/entity_attention_v1/evaluation_online_search_a_fpu_r37.json",
        root / "configs/entity_attention_v1/evaluation_search_a_r43.json",
    ):
        execution = json.loads(path.read_text())["execution"]
        assert execution == cloud
    launcher = (root / "scripts/run_lambda_online_iteration_20261124.py").read_text()
    assert 'env.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "4")' in launcher
    assert "source_cloud_4090d_20261130" in launcher


def test_round_evaluation_default_keeps_explicit_historical_panels():
    root = Path(__file__).resolve().parents[1]
    raw = json.loads(
        (root / "configs/entity_attention_v1/lambda161924_fpu_p60k_iteration_20261124.json").read_text())
    assert iteration.Config.from_dict(raw).greedy_evaluation["pairs"] == 1000
    raw["greedy_evaluation"].pop("pairs")
    raw["search_evaluation"].pop("pairs")
    raw.pop("search_evaluation_every_rounds")
    cfg = iteration.Config.from_dict(raw)
    assert cfg.greedy_evaluation["pairs"] == cfg.search_evaluation["pairs"] == 2000
    assert cfg.search_evaluation_every_rounds == 1


def test_greedy_pool_and_validation_batch_updates_preserve_training_identity():
    import copy
    root = Path(__file__).resolve().parents[1]
    new = json.loads((root / "configs/entity_attention_v1/lambda161924_fpu_p60k_iteration_20261124.json").read_text())
    old = copy.deepcopy(new)
    old["greedy_evaluation"].update(
        device="cuda", workers=1,
        execution=dict(new["search_evaluation"]["execution"], search_workers=14, total_active_games=4000),
    )
    old["learner"]["validation_batch_size"] = 256
    old["loader_workers"] = 8
    assert iteration._algorithm_config(old) == iteration._algorithm_config(new)


def test_random_old_eviction_then_online_fifo_and_no_reentry():
    cfg = SimpleNamespace(replay_max_games=24, retention_seed=39)
    original = [{"round_index": r, "game_id": i} for r in range(5) for i in range(4)]
    keys = {iteration._key(g) for g in original}
    active, retired = original, set()
    for r in range(5, 13):
        new = [{"round_index": r, "game_id": i} for i in range(4)]
        selected, removed = iteration.retain_games(active, new, keys, cfg, r)
        assert (selected, removed) == iteration.retain_games(active, new, keys, cfg, r)
        assert len(selected) == 24
        assert not retired & {iteration._key(g) for g in selected}
        retired.update(iteration._key(g) for g in removed)
        if r == 5:
            assert not removed
        elif r <= 10:
            assert len(removed) == 4 and all(iteration._key(g) in keys for g in removed)
        else:
            assert {g["round_index"] for g in removed} == {r-6}
        active = selected
    assert not keys & {iteration._key(g) for g in active}


def archive(root, round_index, game_id, *, mixed=False, run_id=None, teacher_sha=None):
    """Synthetic training arrays, used with a mocked collector (no games played)."""
    path = root / f"game-{game_id:06}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = encode_decision(GameEngine.new(42).decision())
    width = len(encoded.candidate_features)
    target = np.zeros(width * 4, dtype=np.float32)
    target[::width] = 1
    weights = np.array([1, 0, 0, 0] if mixed else [1, 1, 1, 1], dtype=np.float32)
    metadata = {"run_id": run_id or f"test-{round_index}", "game_id": game_id, "round_index": round_index,
                "split": "train" if game_id == 0 else "validation", "terminal_result": {"winner_ids": [0]},
                "feature_schema_version": FEATURE_SCHEMA_VERSION}
    arrays = {name: np.stack([getattr(encoded, name)] * 4) for name in STATE_FIELDS}
    arrays.update(candidate_features=np.concatenate([encoded.candidate_features] * 4),
        candidate_offsets=np.arange(5, dtype=np.int64)*width, policy_target=target, behavior_policy=target,
        root_network_prior=np.tile(np.full(width, 1/width, dtype=np.float32), 4),
        value_target=np.ones(4, dtype=np.int8), policy_weight=weights, value_weight=np.ones(4, dtype=np.float32),
        decision_index=np.arange(4, dtype=np.int32), player_id=np.zeros(4, dtype=np.int8),
        completed_player_turns=np.arange(4, dtype=np.int32))
    if mixed:
        arrays["low_budget"] = weights == 0
    if teacher_sha is not None:
        metadata.update(data_schema=DATA_SCHEMA_V3, status="natural_terminal", decision_count=4,
            checkpoint_sha256=teacher_sha, search_training={"search_config": {"simulations": 16}})
        raw = np.zeros(width, dtype=np.int32)
        raw[:2] = (7, 3)
        pruned = np.zeros(width, dtype=np.int32)
        pruned[0] = 4
        forced = np.zeros(width, dtype=np.int32)
        forced[0] = 1
        arrays.update(valid_world_count=np.ones(4, dtype=np.int8),
            per_world_root_visit_counts=np.tile(raw, 4)[np.newaxis, :],
            per_world_root_value_sums=(np.tile(raw, 4) * (-0.25 * (round_index + 1)))[np.newaxis, :],
            per_world_policy_target_counts=np.tile(pruned, 4)[np.newaxis, :],
            per_world_forced_playouts=np.tile(forced, 4)[np.newaxis, :])
    arrays["metadata_json"] = np.frombuffer(json.dumps(metadata).encode(), dtype=np.uint8)
    np.savez_compressed(path, **arrays)
    stat = path.stat()
    return {**metadata, "decision_count": 4, "policy_samples": int(weights.sum()),
            "path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def test_fixed_policy_subset_sampling_and_unmodified_value_rng(tmp_path):
    old = archive(tmp_path / "old", 0, 0)
    new = archive(tmp_path / "new", 1, 0, mixed=True)
    cache = CompactGameCache(1024**2)
    index = make_index({"games": [old, new]}, 1024**2)
    index.cache = cache
    p_old = iteration.PolicyPool(index.games[:1], cache, fraction=0.25, seed=9)
    p_new = iteration.PolicyPool(index.games[1:], cache)
    again = iteration.PolicyPool(index.games[:1], cache, fraction=0.25, seed=9)
    assert len(p_old) == len(p_new) == 1
    assert p_old.subset_digest == again.subset_digest
    value = PositionPool(index.games, cache, "all")
    rng = DeterministicRng(11)
    reference_rng = DeterministicRng.restore(rng.snapshot())
    batch = iteration.draw_batch(p_old, p_new, value, rng, 256, 1, 4000, 24000, {(0, 0)})
    assert batch.source_positions["policy_new"] == 42
    assert all(s.arrays["policy_weight"][s.index] == 1 for s in batch.samples)
    assert any(s.arrays["policy_weight"][s.index] == 0 for s in batch.value_samples)
    expected = [value.sample(reference_rng)[1] for _ in range(256)]
    assert list(batch.references[256:]) == expected
    assert rng.snapshot() == reference_rng.snapshot()


def driver_case(tmp_path, monkeypatch, *, outcome_lambda=None):
    torch.set_num_threads(1)
    history_teacher = "f" * 64 if outcome_lambda is not None else None
    original = [archive(tmp_path / "old", 0, i, teacher_sha=history_teacher) for i in range(2)]
    manifest = tmp_path / "history.jsonl"
    manifest.write_text("".join(json.dumps(g)+'\n' for g in original))
    cfg0 = LearnerConfig(device="cpu", batch_size=4, history_batch_size=2, checkpoint_every_steps=1)
    torch.manual_seed(91)
    parent = AlphazeroLearner(EntityAttention(), cfg0, sampling_rng=DeterministicRng(39))
    index = make_index({"games": original}, 1024**2)
    sample = PositionPool(index.split_games("train"), index.cache, "old").sample(DeterministicRng(3))[0]
    parent.train_step(collate_selfplay_samples([sample]), references=())
    checkpoint = tmp_path / "parent.pt"
    parent.save(checkpoint)
    cfg = iteration.Config(run_id="tiny", initial_checkpoint={"path":str(checkpoint),"sha256":sha256(checkpoint)},
        history_manifest={"path":str(manifest),"sha256":sha256(manifest)}, first_round=1,last_round=1,
        expected_games_per_round=2,new_games_per_round=2,replay_max_games=4,updates_per_round=2,
        historical_policy_seed=8,retention_seed=9,validation_positions=4,validation_steps=(0,1,2),
        cache_bytes=1024**2,training_workers=0,
        selfplay=SelfPlaySection(search_config={"simulations":16,"determinizations":1},execution={"backend":"native_cpu"},
            add_root_noise=True,temperature_schedule={},validation_fraction=.5,max_completed_turns=400,
            budget_randomization={"low_simulations":4,"low_probability":.75}),
        learner=replace(cfg0,learning_rate=2e-5),seeds=LoopSeeds(11,12,13),outcome_lambda=outcome_lambda)
    generated = {}
    def collect(config, root, **kwargs):
        if str(root) in generated:
            assert json.loads((root/'manifest.json').read_text())['config'] == json.loads(json.dumps(config.to_dict()))
            return {"completed_games":2,"missing_games":0}
        root.mkdir(parents=True, exist_ok=True)
        (root/'manifest.json').write_text(json.dumps({'config':config.to_dict()}))
        teacher_sha = sha256(Path(config.checkpoint)) if outcome_lambda is not None else None
        records = [archive(root/'games',config.round_index,i,mixed=True,
                           run_id=config.run_id,teacher_sha=teacher_sha) for i in range(2)]
        generated[str(root)] = records
        return {"completed_games":2,"missing_games":0}
    def build(runs, **kwargs):
        records = generated[str(runs[0].root)]
        index = make_index({"games": records}, 1024**2)
        entries = [game.to_dict() | {key: record[key] for key in ("size", "mtime_ns")}
                   for game, record in zip(index.games, records)]
        kwargs["state_path"].write_text(json.dumps({"games": entries}))
        return index
    monkeypatch.setattr(iteration,'generate',collect)
    monkeypatch.setattr(iteration,'build_replay_index',build)
    return cfg


def test_seeded_online_window_keeps_fifo(tmp_path, monkeypatch):
    cfg = driver_case(tmp_path, monkeypatch)
    path = Path(cfg.history_manifest["path"])
    with path.open("a") as manifest:
        for game_id in range(2):
            manifest.write(json.dumps(archive(tmp_path / "recent", 1, game_id)) + "\n")
    cfg = replace(cfg, last_round=2, initial_history_eviction=True, initial_history_is_online=True,
                  initial_collection_run_id="shared-first-round",
                  history_manifest={"path": str(path), "sha256": sha256(path)})
    assert iteration.Config.from_dict(cfg.to_dict()) == cfg
    assert iteration.check(cfg)[1]["first_new_policy_fraction"] == 1.0
    state = iteration.run(cfg, tmp_path / "fork", rounds=2)
    for r, entry in enumerate(state["completed_rounds"]):
        snapshot = json.loads(Path(entry["snapshot"]["path"]).read_text())
        assert {game["round_index"] for game in snapshot["games"]} == {r + 1, r + 2}
        assert {game["round_index"] for game in snapshot["evicted_games"]} == {r}
        assert snapshot["policy_new_fraction"] == 1.0
        collection = json.loads((Path(entry["snapshot"]["path"]).parent / "collection_config.json").read_text())
        assert collection["config"]["run_id"] == ("shared-first-round" if r == 0 else "tiny-round-001")


def holdout_settings(tmp_path, records):
    manifest = {"protocol": HOLDOUT_PROTOCOL,
        "games": [{**g, "archive_sha256": sha256(Path(g["path"]))} for g in records]}
    manifest["digest"] = _digest(manifest)
    path = tmp_path / "holdout.json"
    path.write_text(json.dumps(manifest))
    return {"manifest": {"path": str(path), "sha256": sha256(path)}, "batch_size": 3}


def test_online_lambda_resumes_and_reuses_labels_from_each_collection(tmp_path, monkeypatch):
    cfg = driver_case(tmp_path, monkeypatch, outcome_lambda=0.8)
    assert iteration.Config.from_dict(cfg.to_dict()) == cfg
    assert "outcome_lambda" not in replace(cfg, outcome_lambda=None).to_dict()
    with pytest.raises(ValueError, match="in "):
        replace(cfg, outcome_lambda=float("nan"))

    generated = []
    calculate = online_lambda.archived_search_lambda_targets

    def record_generation(arrays, metadata, lam):
        generated.append((metadata["round_index"], metadata["game_id"], metadata["checkpoint_sha256"]))
        return calculate(arrays, metadata, lam)

    monkeypatch.setattr(online_lambda, "archived_search_lambda_targets", record_generation)
    interrupted = tmp_path / "interrupted"
    stage = interrupted / "rounds/round-000"
    iteration.run(cfg, interrupted, rounds=2, max_steps_this_session=1)
    first = json.loads((stage / "lambda_targets.json").read_text())
    first_teacher = cfg.initial_checkpoint["sha256"]
    assert generated == [(0, 0, "f" * 64), (1, 0, first_teacher)]
    assert first["target_coverage"] == 1
    source_manifest = Path(first["sources"][-1]["path"])
    labels = source_manifest.with_name("targets.npy")
    np.testing.assert_allclose(np.load(labels), [0.268, 0.46, 0.7, 1.0])
    expected_bytes = labels.read_bytes()
    collection_index = stage / "collection_index.json"
    snapshot = stage / "replay_snapshot.json"
    frozen_mtimes = {p: p.stat().st_mtime_ns for p in (collection_index, snapshot)}
    original_generate = iteration.generate

    def generate_new_round(config, output, **kwargs):
        assert output.parent != stage, "completed collection was scanned again"
        return original_generate(config, output, **kwargs)

    monkeypatch.setattr(iteration, "generate", generate_new_round)
    labels.write_bytes(expected_bytes[:-1] + bytes([expected_bytes[-1] ^ 1]))
    with pytest.raises(ValueError, match="Frozen λ targets changed"):
        iteration.run(cfg, interrupted, rounds=2)
    labels.write_bytes(expected_bytes)

    resumed = iteration.run(cfg, interrupted, rounds=2)
    assert {p: p.stat().st_mtime_ns for p in frozen_mtimes} == frozen_mtimes
    next_teacher = resumed["completed_rounds"][0]["checkpoint"]["sha256"]
    assert generated == [(0, 0, "f" * 64), (1, 0, first_teacher), (2, 0, next_teacher)]
    second = json.loads((interrupted / "rounds/round-001/lambda_targets.json").read_text())
    assert second["sources"][0] == first["sources"][-1]
    assert second["sources"][1]["checkpoint_sha256"] == next_teacher
    assert not any(source["checkpoint_sha256"] == "f" * 64 for source in second["sources"])
    rows = [json.loads(line) for line in (stage / "training_metrics.jsonl").read_text().splitlines()]
    updates = [row for row in rows if row["event"] == "train_step"]
    assert len(updates) == 2 and all(row["outcome_target_source"] == "archive_search" for row in updates)
    assert any(row["lambda_train_mse"] != row["value_loss"] for row in updates)
    assert "lambda_train_mse" not in rows[-1] and rows[-1]["event"] == "validation"

    uninterrupted = iteration.run(cfg, tmp_path / "full", rounds=2)
    a, b = [load_alphazero_checkpoint(s["latest_checkpoint"]["path"]) for s in (resumed, uninterrupted)]
    assert a.sampling_rng_state == b.sampling_rng_state
    assert all(torch.equal(a.model_state_dict[key], value) for key, value in b.model_state_dict.items())
    assert a.replay_identity["outcome_targets_digest"] == _digest(second)


def test_collection_completion_rechecks_replaced_archive_with_same_mtime(tmp_path, monkeypatch):
    cfg = driver_case(tmp_path, monkeypatch)
    stage = tmp_path / "run/rounds/round-000"
    records = iteration._collect_round(cfg, stage, cfg.initial_checkpoint, 0, cfg.last_round)
    archive_path = Path(records[0]["path"])
    stamp = archive_path.stat()
    replacement = archive_path.with_suffix(".tmp")
    replacement.write_bytes(archive_path.read_bytes())
    os.utime(replacement, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    replacement.replace(archive_path)
    assert archive_path.stat().st_mtime_ns == stamp.st_mtime_ns
    expected_generate = iteration.generate
    checked = []

    def generate(config, output, **kwargs):
        checked.append(kwargs["resume"])
        return expected_generate(config, output, **kwargs)

    monkeypatch.setattr(iteration, "generate", generate)
    assert iteration._collect_round(cfg, stage, cfg.initial_checkpoint, 0, cfg.last_round) == records
    assert checked == [True]


def test_round_resumes_at_search_and_reuses_greedy_and_step_checkpoint(tmp_path, monkeypatch):
    from splendor import pool_iteration

    cfg = driver_case(tmp_path, monkeypatch, outcome_lambda=0.8)
    template = {
        "policy_a": {"kind": "greedy_checkpoint", "name": "candidate", "checkpoint": "generated"},
        "policy_b": {"kind": "greedy_checkpoint", "name": "anchor", "checkpoint": cfg.initial_checkpoint["path"]},
        "pairs": 1, "seed_start": 13, "device": "cpu", "workers": 1,
    }
    cfg = replace(cfg, evaluation_anchor=cfg.initial_checkpoint,
                  greedy_evaluation=template, search_evaluation=template)
    root = tmp_path / "run"
    stage = root / "rounds/round-000"
    evaluate = pool_iteration.run_fixed_evaluation

    def stop_before_search(config, path, **kwargs):
        if path.stem == "search":
            raise KeyboardInterrupt
        return evaluate(config, path, **kwargs)

    monkeypatch.setattr(pool_iteration, "run_fixed_evaluation", stop_before_search)
    with pytest.raises(KeyboardInterrupt):
        iteration.run(cfg, root, rounds=1)
    assert sha256(stage / "checkpoints/final.pt") == sha256(stage / "checkpoints/step-000000002.pt")
    saved = {name: (stage / name).read_bytes() for name in ("greedy.json", "training.json")}
    assert (stage / "greedy.json.games/completion.json").is_file()
    monkeypatch.setattr(iteration, "_train_round", lambda *args: pytest.fail("training was rebuilt"))
    calls = []

    def resume_search(config, path, **kwargs):
        assert path.stem == "search", "completed greedy was rebuilt"
        calls.append(path.stem)
        if len(calls) < 3:
            raise KeyboardInterrupt
        return evaluate(config, path, **kwargs)

    monkeypatch.setattr(pool_iteration, "run_fixed_evaluation", resume_search)
    with pytest.raises(KeyboardInterrupt):
        iteration.run(cfg, root, rounds=1)
    # A legacy pending round has final.pt but no training completion record.
    (stage / "training_complete.json").unlink()
    with pytest.raises(KeyboardInterrupt):
        iteration.run(cfg, root, rounds=1)
    # A stop before publishing final.pt can also use completed training artifacts.
    (stage / "training_complete.json").unlink()
    (stage / "checkpoints/final.pt").unlink()
    state = iteration.run(cfg, root, rounds=1)
    assert calls == ["search", "search", "search"]
    assert all(state["completed_rounds"][0]["evaluations"][name]["passed"] for name in ("greedy", "search"))
    assert {name: (stage / name).read_bytes() for name in saved} == saved


def test_online_lambda_accepts_forced_pruning_with_mixed_budget(tmp_path, monkeypatch):
    cfg = driver_case(tmp_path, monkeypatch, outcome_lambda=0.8)
    search = {"simulations": 1024, "determinizations": 4, "c_puct": 1.0,
              "fpu_reduction": 0.3, "forced_playouts": 1.0, "policy_target_pruning": True}
    cfg = replace(cfg, selfplay=replace(
        cfg.selfplay, search_config=search,
        budget_randomization={"low_simulations": 128, "low_probability": 0.75,
                              "low_determinizations": 1},
    ))
    assert iteration.Config.from_dict(cfg.to_dict()) == cfg
    with pytest.raises(ValueError, match="online lambda"):
        replace(cfg, outcome_lambda=None)

    root = tmp_path / "forced_pruning"
    state = iteration.run(cfg, root, rounds=1)
    assert len(state["completed_rounds"]) == 1
    stage = root / "rounds/round-000"
    frozen = json.loads((stage / "collection_config.json").read_text())["config"]
    assert {name: frozen["search_config"][name] for name in (
        "simulations", "determinizations", "forced_playouts", "policy_target_pruning", "fpu_reduction",
    )} == {"simulations": 1024, "determinizations": 4, "forced_playouts": 1.0,
           "policy_target_pruning": True, "fpu_reduction": 0.3}
    assert frozen["budget_randomization"] == {
        "low_simulations": 128, "low_probability": 0.75, "low_determinizations": 1}

    first = json.loads((stage / "lambda_targets.json").read_text())
    source = json.loads(Path(first["sources"][-1]["path"]).read_text())
    np.testing.assert_allclose(np.load(Path(first["sources"][-1]["path"]).with_name("targets.npy")),
                               [0.268, 0.46, 0.7, 1.0])
    snapshot = json.loads((stage / "replay_snapshot.json").read_text())
    identity = source["identity"]
    game = next(g for g in snapshot["games"] if g["split"] == "train"
                and g["round_index"] == identity["round_index"] and g["run_id"] == identity["run_id"])
    with np.load(game["path"]) as archive:
        width = int(archive["candidate_offsets"][1])
        raw = archive["per_world_root_visit_counts"][0, :width]
        pruned = archive["per_world_policy_target_counts"][0, :width]
        policy = archive["policy_target"][:width]
        weights = archive["policy_weight"]
    assert not np.array_equal(raw, pruned)
    np.testing.assert_allclose(policy, pruned / pruned.sum())
    assert weights.tolist() == [1.0, 0.0, 0.0, 0.0]

    index = make_index({"games": [game]}, 1024**2)
    pool = iteration.PolicyPool(index.games, index.cache)
    batch = collate_selfplay_samples([pool.sample(DeterministicRng(1))[0]])
    np.testing.assert_allclose(batch.policy_targets[0, :width], policy)
    with pytest.raises(ValueError, match="identical frozen algorithm"):
        iteration.run(replace(cfg, selfplay=replace(
            cfg.selfplay, search_config={**search, "forced_playouts": 2.0})), root, rounds=2)


def test_four_worker_prefetch_matches_serial_and_records_concurrent_decode(tmp_path, monkeypatch):
    serial_cfg = driver_case(tmp_path, monkeypatch, outcome_lambda=0.8)
    # Non-divisible new_policy_quota (batch_size=5, new/total=2/4 -> 2,3,2,3,2,3)
    # catches stale step reads across prefetched batches.
    serial_cfg = replace(
        serial_cfg,
        updates_per_round=6,
        validation_steps=(0, 3, 6),
        learner=replace(serial_cfg.learner, batch_size=5),
    )
    parallel_cfg = replace(serial_cfg, training_workers=4)
    serial = iteration.run(serial_cfg, tmp_path / "serial", rounds=1)
    parallel = iteration.run(parallel_cfg, tmp_path / "parallel", rounds=1)

    a, b = [load_alphazero_checkpoint(state["latest_checkpoint"]["path"])
            for state in (serial, parallel)]
    assert a.sampling_rng_state == b.sampling_rng_state
    torch.testing.assert_close(a.torch_cpu_rng_state, b.torch_cpu_rng_state, rtol=0, atol=0)
    for name, expected in a.model_state_dict.items():
        torch.testing.assert_close(expected, b.model_state_dict[name], rtol=0, atol=0)
    for identifier, expected in a.optimizer_state_dict["state"].items():
        for name, value in expected.items():
            torch.testing.assert_close(
                value, b.optimizer_state_dict["state"][identifier][name], rtol=0, atol=0)

    serial_stage = tmp_path / "serial/rounds/round-000"
    stage = tmp_path / "parallel/rounds/round-000"
    ready = json.loads((stage / "prefetch_progress.json").read_text())
    training = json.loads((stage / "training.json").read_text())
    assert ready["status"] == "ready" and ready["workers"] == 4
    assert len(ready["loader_worker_pids"]) == len(ready["train_worker_pids"]) == 4
    assert ready["loaded_games"] == 2 and 0 < ready["arena_bytes"] <= serial_cfg.cache_bytes
    assert training["prefetch"]["workers"] == 4
    serial_updates = [
        row for row in (json.loads(line) for line in (serial_stage / "training_metrics.jsonl").read_text().splitlines())
        if row["event"] == "train_step"
    ]
    rows = [json.loads(line) for line in (stage / "training_metrics.jsonl").read_text().splitlines()]
    updates = [row for row in rows if row["event"] == "train_step"]
    assert len(updates) == len(serial_updates) == 6
    assert [row["source_positions"]["policy_new"] for row in updates] == [2, 3, 2, 3, 2, 3]
    assert [row["source_positions"] for row in updates] == [row["source_positions"] for row in serial_updates]
    assert all(row["prefetch"]["workers"] == 4 for row in updates)


def test_four_worker_prefetch_retains_cache_across_rounds_full_and_compact(tmp_path, monkeypatch):
    serial_cfg = driver_case(tmp_path, monkeypatch, outcome_lambda=0.8)
    template = {
        "policy_a": {"kind": "greedy_checkpoint", "name": "candidate", "checkpoint": "generated"},
        "policy_b": {"kind": "greedy_checkpoint", "name": "anchor", "checkpoint": serial_cfg.initial_checkpoint["path"]},
        "pairs": 1, "seed_start": 1, "device": "cpu", "workers": 1,
    }
    serial_cfg = replace(
        serial_cfg,
        updates_per_round=4,
        validation_steps=(0, 2, 4),
        learner=replace(serial_cfg.learner, batch_size=5),
        evaluation_anchor=serial_cfg.initial_checkpoint,
        greedy_evaluation=template,
        search_evaluation=template,
        search_evaluation_every_rounds=1,
    )
    caches, eval_cache_bytes = [], []

    class TrackedCache(CompactGameCache):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            caches.append(self)

    monkeypatch.setattr(iteration, "CompactGameCache", TrackedCache)
    monkeypatch.setattr(
        iteration,
        "panel_summary",
        lambda *args, **kwargs: (eval_cache_bytes.append(caches[-1].bytes), {"passed": True})[1],
    )

    serial = iteration.run(serial_cfg, tmp_path / "serial_2r", rounds=2)
    ref = load_alphazero_checkpoint(serial["latest_checkpoint"]["path"])

    # Measure one round's compact train payload so we can exercise both zero-copy
    # full retention and compact partial retention cleanly.
    full_cfg = replace(serial_cfg, training_workers=4, retained_cache_bytes=serial_cfg.cache_bytes)
    eval_cache_bytes.clear()
    full_root = tmp_path / "parallel_full"
    full = iteration.run(full_cfg, full_root, rounds=2)
    assert len(eval_cache_bytes) == 4 and all(0 < size <= full_cfg.retained_cache_bytes for size in eval_cache_bytes)
    assert caches[-1].entries == caches[-1].bytes == 0
    full_r0 = json.loads((full_root / "rounds/round-000/prefetch_progress.json").read_text())
    full_r1 = json.loads((full_root / "rounds/round-001/prefetch_progress.json").read_text())
    full_t1 = json.loads((full_root / "rounds/round-001/training.json").read_text())
    assert full_r0["reused_games"] == 0 and full_r0["decoded_games"] == full_r0["loaded_games"] == 2
    assert full_r1["reused_games"] == 1 and full_r1["decoded_games"] == 1 and full_r1["loaded_games"] == 2
    assert full_t1["prefetch"]["reused_games"] == 1 and full_t1["prefetch"]["decoded_games"] == 1

    compact_limit = full_r0["arena_bytes"] - 64
    compact_cfg = replace(serial_cfg, training_workers=4, retained_cache_bytes=compact_limit)
    eval_cache_bytes.clear()
    compact_root = tmp_path / "parallel_compact"
    compact = iteration.run(compact_cfg, compact_root, rounds=2)
    assert len(eval_cache_bytes) == 4 and all(0 < size < full_r0["payload_bytes"] for size in eval_cache_bytes)
    assert caches[-1].entries == caches[-1].bytes == 0
    compact_r1 = json.loads((compact_root / "rounds/round-001/prefetch_progress.json").read_text())
    assert compact_r1["reused_games"] == 1 and compact_r1["decoded_games"] == 1 and compact_r1["loaded_games"] == 2

    for state in (full, compact):
        actual = load_alphazero_checkpoint(state["latest_checkpoint"]["path"])
        assert actual.sampling_rng_state == ref.sampling_rng_state
        torch.testing.assert_close(actual.torch_cpu_rng_state, ref.torch_cpu_rng_state, rtol=0, atol=0)
        for name, expected in ref.model_state_dict.items():
            torch.testing.assert_close(expected, actual.model_state_dict[name], rtol=0, atol=0)
        for identifier, expected in ref.optimizer_state_dict["state"].items():
            for name, value in expected.items():
                torch.testing.assert_close(
                    value, actual.optimizer_state_dict["state"][identifier][name], rtol=0, atol=0)


def test_round_plan_changes_after_collection_and_keeps_old_diagnostics(tmp_path, monkeypatch):
    cfg = driver_case(tmp_path, monkeypatch, outcome_lambda=0.8)
    history = [json.loads(line) for line in Path(cfg.history_manifest["path"]).read_text().splitlines()]
    holdout = holdout_settings(tmp_path, [g for g in history if g["split"] == "validation"])
    greedy = {"policy_a": {"kind": "greedy_checkpoint", "name": "candidate", "checkpoint": "generated"},
              "policy_b": {"kind": "greedy_checkpoint", "name": "anchor", "checkpoint": cfg.initial_checkpoint["path"]},
              "pairs": 3, "seed_start": 1, "device": "cpu", "workers": 1}
    search = {**greedy, **{side: {**greedy[side], "kind": "mcts_checkpoint", "search_backend": "native",
                                "search_config": {"simulations": 8, "determinizations": 1}}
                          for side in ("policy_a", "policy_b")}}
    cfg = replace(cfg, updates_per_round=3, validation_steps=(0, 1, 3), fixed_holdout=holdout,
                  evaluation_anchor=cfg.initial_checkpoint, greedy_evaluation=greedy,
                  search_evaluation=search, search_evaluation_every_rounds=2)
    panels = []

    def panel(template, checkpoint, anchor, path, **kwargs):
        panels.append((path.parent.name, path.stem, template))
        return {"pairs": template["pairs"]}

    monkeypatch.setattr(iteration, "panel_summary", panel)
    root = tmp_path / "output"
    state = iteration.run(cfg, root, rounds=1)
    initial_config = (root / "config.json").read_bytes()
    old_holdout = root / "rounds/round-000/fixed_holdout"
    original_diagnostics = {p.name: sha256(p) for p in old_holdout.iterdir()}
    generate = iteration.generate

    def interrupt_collection(config, output, **kwargs):
        generate(config, output, **kwargs)
        raise KeyboardInterrupt

    monkeypatch.setattr(iteration, "generate", interrupt_collection)
    with pytest.raises(KeyboardInterrupt):
        iteration.run(cfg, root, rounds=2)
    monkeypatch.setattr(iteration, "generate", generate)
    collection = root / "rounds/round-001/selfplay/manifest.json"
    old_collection = sha256(collection)
    fpu = {**search, "pairs": 5, **{side: {**search[side], "search_config": {
           "simulations": 4, "determinizations": 1, "fpu_reduction": 0.3, "c_puct": 1.0}}
           for side in ("policy_a", "policy_b")}}
    new = replace(cfg, updates_per_round=2, validation_steps=(0, 1, 2), search_evaluation=fpu,
                  search_evaluation_every_rounds=1)
    assert iteration._round_plan(new, root, state, 2, publish=False) == (2, (0, 1, 3))
    assert not (root / "round_plan.json").exists()
    with pytest.raises(ValueError, match="identical frozen algorithm"):
        iteration.run(new, root, rounds=2)

    iteration.run(new, root, rounds=3, max_steps_this_session=1, round_plan_from=2)
    state = iteration.run(new, root, rounds=3, round_plan_from=2)
    assert load_alphazero_checkpoint(state["latest_checkpoint"]["path"]).total_train_step == 8
    assert (root / "config.json").read_bytes() == initial_config
    assert sha256(collection) == old_collection
    assert {p.name: sha256(p) for p in old_holdout.iterdir()} == original_diagnostics
    assert [row[:2] for row in panels] == [("round-000", "greedy"), ("round-001", "greedy"),
        ("round-001", "search"), ("round-002", "greedy"), ("round-002", "search")]
    assert all(template == fpu for _, kind, template in panels if kind == "search")
    with pytest.raises(ValueError, match="identical frozen round plan"):
        iteration.run(cfg, root, rounds=3)


def test_round_plan_cannot_change_after_training_starts(tmp_path, monkeypatch):
    cfg = driver_case(tmp_path, monkeypatch)
    root = tmp_path / "output"
    iteration.run(cfg, root, rounds=1, max_steps_this_session=1)
    adjusted = replace(cfg, updates_per_round=3, validation_steps=(0, 1, 3))
    with pytest.raises(ValueError, match="after training for that round has started"):
        iteration.run(adjusted, root, rounds=1, round_plan_from=1)
    assert not (root / "round_plan.json").exists()


def test_scheduled_collection_search_changes_only_at_the_round_boundary(tmp_path, monkeypatch):
    cfg = driver_case(tmp_path, monkeypatch, outcome_lambda=0.8)
    cfg = replace(cfg, selfplay=replace(cfg.selfplay, budget_randomization={
        **cfg.selfplay.budget_randomization, "low_determinizations": 1,
    }))
    root = tmp_path / "output"
    plan = {"from_round": 2, "simulations": 64, "determinizations": 4}
    state = iteration.run(cfg, root, rounds=1, collection_search_plan=plan)
    assert len(state["completed_rounds"]) == 1
    frozen = (root / "collection_search_plan.json").read_bytes()
    with pytest.raises(ValueError, match="requires the frozen collection search plan"):
        iteration.run(cfg, root, rounds=2)
    state = iteration.run(cfg, root, rounds=3, collection_search_plan=plan)
    assert len(state["completed_rounds"]) == 3
    assert (root / "collection_search_plan.json").read_bytes() == frozen
    for i, expected in enumerate(((16, 1), (64, 4), (64, 4))):
        manifest = root / "rounds" / f"round-{i:03d}" / "selfplay" / "manifest.json"
        config = json.loads(manifest.read_text())["config"]
        search = config["search_config"]
        assert (search["simulations"], search["determinizations"]) == expected
        assert config["budget_randomization"]["low_determinizations"] == 1


def test_round_panels_wait_until_the_configured_sixth_round(tmp_path, monkeypatch):
    cfg = driver_case(tmp_path, monkeypatch)
    template = {
        "policy_a": {"kind": "greedy_checkpoint", "name": "candidate", "checkpoint": "generated"},
        "policy_b": {"kind": "greedy_checkpoint", "name": "anchor", "checkpoint": cfg.initial_checkpoint["path"]},
        "pairs": 1, "seed_start": 13, "device": "cpu", "workers": 1,
    }
    assert "greedy_evaluation_every_rounds" not in cfg.to_dict()
    cfg = replace(cfg, evaluation_anchor=cfg.initial_checkpoint,
                  greedy_evaluation=template, search_evaluation=template,
                  greedy_evaluation_every_rounds=6, search_evaluation_every_rounds=6)
    assert iteration.Config.from_dict(cfg.to_dict()) == cfg
    evaluated = []

    def panel(*args, **kwargs):
        output = args[3]
        evaluated.append((output.parent.name, output.stem))
        return {"passed": True}

    monkeypatch.setattr(iteration, "panel_summary", panel)
    state = iteration.run(cfg, tmp_path / "periodic", rounds=7)
    assert len(state["completed_rounds"]) == 7
    assert evaluated == [("round-005", "greedy"), ("round-005", "search")]


def test_driver_releases_training_arrays_before_evaluation_and_next_collection(tmp_path, monkeypatch):
    cfg = driver_case(tmp_path, monkeypatch)
    caches, arrays, boundaries = [], [], []

    class TrackedCache(CompactGameCache):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            caches.append(self)

        def sample(self, *args, **kwargs):
            sample = super().sample(*args, **kwargs)
            arrays.append(weakref.ref(sample.arrays["value_target"]))
            return sample

    monkeypatch.setattr(iteration, "CompactGameCache", TrackedCache)
    template = {
        "policy_a": {"kind": "greedy_checkpoint", "name": "candidate", "checkpoint": "generated"},
        "policy_b": {"kind": "greedy_checkpoint", "name": "anchor", "checkpoint": cfg.initial_checkpoint["path"]},
        "pairs": 1, "seed_start": 1, "device": "cpu", "workers": 1,
    }
    cfg = replace(cfg, evaluation_anchor=cfg.initial_checkpoint,
                  greedy_evaluation=template, search_evaluation=template, search_evaluation_every_rounds=1)

    def assert_released():
        assert caches[-1].bytes == caches[-1].entries == 0
        assert arrays and all(ref() is None for ref in arrays)

    def panel(*args, **kwargs):
        assert_released()
        boundaries.append("evaluation")
        return {"passed": True}

    collect = iteration.generate

    def generate(*args, **kwargs):
        if arrays:
            assert_released()
            boundaries.append("collection")
        return collect(*args, **kwargs)

    monkeypatch.setattr(iteration, "panel_summary", panel)
    monkeypatch.setattr(iteration, "generate", generate)
    state = iteration.run(cfg, tmp_path / "released", rounds=2)
    assert boundaries == ["evaluation", "evaluation", "collection", "evaluation", "evaluation"]
    assert_released()
    final = load_alphazero_checkpoint(state["latest_checkpoint"]["path"])

    monkeypatch.setattr(iteration, "generate", collect)
    warm_limits = []

    def warm_panel(*args, **kwargs):
        warm_limits.append(caches[-1].bytes)
        return {"passed": True}

    monkeypatch.setattr(iteration, "panel_summary", warm_panel)
    warm = replace(cfg, retained_cache_bytes=cfg.cache_bytes // 2)
    reference = iteration.run(warm, tmp_path / "warm", rounds=2)
    assert len(warm_limits) == 4 and all(0 < size <= warm.retained_cache_bytes for size in warm_limits)
    other = load_alphazero_checkpoint(reference["latest_checkpoint"]["path"])
    assert final.sampling_rng_state == other.sampling_rng_state
    torch.testing.assert_close(final.torch_cpu_rng_state, other.torch_cpu_rng_state, rtol=0, atol=0)
    for key, tensor in final.model_state_dict.items():
        torch.testing.assert_close(tensor, other.model_state_dict[key], rtol=0, atol=0)
    for pid, parameters in final.optimizer_state_dict["state"].items():
        for key, tensor in parameters.items():
            torch.testing.assert_close(tensor, other.optimizer_state_dict["state"][pid][key], rtol=0, atol=0)


def test_full_holdout_matches_joint_loss_and_preserves_model_rng(tmp_path):
    torch.set_num_threads(1)
    records = [archive(tmp_path/f"g{i}", 0, i, mixed=True) for i in (1, 2)]
    settings = holdout_settings(tmp_path, records)
    observer = FixedHoldout(settings, tmp_path/"run", "cpu")
    learner = AlphazeroLearner(EntityAttention(), LearnerConfig(device="cpu"), sampling_rng=DeterministicRng(3))
    learner.model.train()
    rng = torch.get_rng_state().clone()
    weights = {k: v.clone() for k, v in learner.model.state_dict().items()}
    result, rows = observer.evaluate(learner.model)
    assert result["metrics"]["positions"] == 8
    assert result["metrics"]["policy_weight"] == 2  # low-budget rows affect value only
    assert rows.shape == (2, 13)
    assert learner.model.training
    assert torch.equal(rng, torch.get_rng_state())
    for key, value in learner.model.state_dict().items():
        assert torch.equal(value, weights[key])
    assert max(map(abs, result["reference_verification"]["differences"].values())) < 5e-5
    with pytest.raises(ValueError, match="leaked"):
        check_disjoint(observer.manifest, [{**records[0], "split": "train"}])
    Path(records[0]["path"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="archive changed"):
        FixedHoldout(settings, tmp_path/"other", "cpu").evaluate(learner.model)


def test_driver_holdout_backfill_is_complete_idempotent_and_training_neutral(tmp_path, monkeypatch):
    cfg = driver_case(tmp_path, monkeypatch)
    original = [json.loads(line) for line in Path(cfg.history_manifest["path"]).read_text().splitlines()]
    settings = holdout_settings(tmp_path, [g for g in original if g["split"] == "validation"])
    enabled = replace(cfg, fixed_holdout=settings)
    assert iteration.Config.from_dict(enabled.to_dict()) == enabled
    root = tmp_path/"run"
    # Start with the legacy driver contract, then enable and recover old nodes.
    iteration.run(cfg, root, rounds=1)
    iteration.run(enabled, root, rounds=2, max_steps_this_session=1)
    state = iteration.run(enabled, root, rounds=2)
    for r in range(2):
        assert len(list((root/f"rounds/round-{r:03d}/fixed_holdout").glob("*.json"))) == 3
    continuous = iteration.run(cfg, tmp_path/"plain", rounds=2)
    final = load_alphazero_checkpoint(state["latest_checkpoint"]["path"])
    other = load_alphazero_checkpoint(continuous["latest_checkpoint"]["path"])
    assert final.sampling_rng_state == other.sampling_rng_state
    for key, tensor in final.model_state_dict.items():
        torch.testing.assert_close(tensor, other.model_state_dict[key], rtol=0, atol=0)
    monkeypatch.setattr(FixedHoldout, "evaluate", lambda *args: pytest.fail("completed holdout rerun"))
    monkeypatch.setattr("splendor.fixed_holdout.load_frozen_actor_critic_checkpoint",
                        lambda *args, **kwargs: pytest.fail("completed holdout checkpoint was loaded"))
    legacy = root / "rounds/round-000/fixed_holdout/step-000000000.json"
    result = json.loads(legacy.read_text())
    result["evaluator_sha256"] = "9f4bd280c354fd24a0d303a4039384e2f6ecb592ef51c08e5bd35c17262fa37b"
    legacy.write_text(json.dumps(result))
    iteration.run(enabled, root, rounds=2)
    changed = json.loads(Path(settings["manifest"]["path"]).read_text())
    changed["description"] = "new panel"
    changed["digest"] = _digest({k: v for k, v in changed.items() if k != "digest"})
    replacement = tmp_path/"replacement.json"
    replacement.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="cannot change"):
        iteration.run(replace(enabled, fixed_holdout={**settings,
            "manifest": {"path": str(replacement), "sha256": sha256(replacement)}}), root, rounds=2)


def test_six_round_boundaries_freeze_all_original_validation_not_active_replay(tmp_path):
    original = archive(tmp_path/"old", 0, 1, mixed=True)
    settings = {**holdout_settings(tmp_path, [original]), "block_rounds": 6}
    output = tmp_path/"run"
    for r in range(1, 13):
        stage = output/f"rounds/round-{r-1:03d}"
        games = [archive(stage/"games", r, i, mixed=True) for i in range(2)]
        (stage/"collection_index.json").write_text(json.dumps({"games": games}))
    schedule = HoldoutSchedule(settings, output, "cpu", six_rounds=True)
    initial = schedule.current.manifest["digest"]
    for r in (1, 6):
        assert schedule.for_iteration(r).manifest["digest"] == initial
    second = schedule.for_iteration(7)
    assert second.manifest["source_iterations"] == list(range(1, 7))
    assert second.manifest["evaluated_iterations"] == list(range(7, 13))
    assert len(second.manifest["games"]) == 6
    assert {g["round_index"] for g in second.manifest["games"]} == set(range(1, 7))
    assert all(g["split"] == "validation" for g in second.manifest["games"])
    assert schedule.for_iteration(12) is second
    third = schedule.for_iteration(13)
    assert {g["round_index"] for g in third.manifest["games"]} == set(range(7, 13))
    resumed = HoldoutSchedule(settings, output, "cpu", six_rounds=True)
    assert resumed.for_iteration(7).manifest == second.manifest
    (output/"rounds/round-000/collection_index.json").write_text("changed")
    with pytest.raises(ValueError, match="collection index changed"):
        HoldoutSchedule(settings, output, "cpu", six_rounds=True).for_iteration(7)
    with pytest.raises(ValueError, match="block_rounds=6"):
        check_settings({**settings, "block_rounds": 5})


def test_online_driver_crosses_six_round_boundary_and_resumes_without_changing_training(tmp_path, monkeypatch):
    cfg = driver_case(tmp_path, monkeypatch)
    original = [json.loads(line) for line in Path(cfg.history_manifest["path"]).read_text().splitlines()]
    settings = {**holdout_settings(tmp_path, [g for g in original if g["split"] == "validation"]), "block_rounds": 6}
    enabled = replace(cfg, six_round_holdout=settings)
    assert iteration.Config.from_dict(enabled.to_dict()) == enabled
    with pytest.raises(ValueError, match="choose"):
        replace(enabled, fixed_holdout=settings)
    root = tmp_path/"run"
    iteration.run(enabled, root, rounds=6)
    iteration.run(enabled, root, rounds=7, max_steps_this_session=1)
    state = iteration.run(enabled, root, rounds=7)
    old = json.loads((root/"rounds/round-005/fixed_holdout/step-000000002.json").read_text())
    new_path = root/"fixed_holdout/blocks/iterations-007-012/rounds/round-006/fixed_holdout/step-000000002.json"
    new = json.loads(new_path.read_text())
    assert old["panel_digest"] != new["panel_digest"]
    assert len(list(new_path.parent.glob("*.json"))) == 3
    assert state["completed_rounds"][-1]["evaluations"]["fixed_holdout"]["path"] == str(new_path)
    plain = iteration.run(cfg, tmp_path/"plain", rounds=7)
    a = load_alphazero_checkpoint(state["latest_checkpoint"]["path"])
    b = load_alphazero_checkpoint(plain["latest_checkpoint"]["path"])
    assert a.sampling_rng_state == b.sampling_rng_state
    for key, value in a.model_state_dict.items():
        torch.testing.assert_close(value, b.model_state_dict[key], rtol=0, atol=0)
    monkeypatch.setattr(FixedHoldout, "evaluate", lambda *args: pytest.fail("completed block rerun"))
    iteration.run(enabled, root, rounds=7)


def test_driver_resume_and_optimizer_inheritance_without_launching_collection(tmp_path, monkeypatch):
    cfg = driver_case(tmp_path, monkeypatch)
    root = tmp_path/'segmented'
    state = iteration.run(cfg,root,rounds=2,max_steps_this_session=1)
    assert not state['completed_rounds']
    state = iteration.run(cfg,root,rounds=2)
    final = load_alphazero_checkpoint(state['latest_checkpoint']['path'])
    assert final.total_train_step == 5
    assert {int(v['step']) for v in final.optimizer_state_dict['state'].values()} == {5}
    assert final.learner_config['learning_rate'] == 2e-5
    assert len(state['completed_rounds']) == 2
    snapshot = json.loads((root/'rounds/round-001/replay_snapshot.json').read_text())
    assert snapshot['historical_games'] == 0 and snapshot['policy_new_fraction'] == 1
    continuous = iteration.run(cfg,tmp_path/'continuous',rounds=2)
    other = load_alphazero_checkpoint(continuous['latest_checkpoint']['path'])
    assert final.sampling_rng_state == other.sampling_rng_state
    for key,tensor in final.model_state_dict.items():
        torch.testing.assert_close(tensor,other.model_state_dict[key],rtol=0,atol=0)
    before = sha256(Path(state['latest_checkpoint']['path']))
    iteration.run(cfg,root,rounds=2)
    assert sha256(Path(state['latest_checkpoint']['path'])) == before
    with pytest.raises(ValueError,match='identical frozen algorithm'):
        iteration.run(replace(cfg,historical_policy_seed=10),root,rounds=2)


def test_sparse_checkpoint_union_and_midround_cadence_change_resume_exactly(tmp_path, monkeypatch):
    cfg = driver_case(tmp_path, monkeypatch)
    original = [json.loads(line) for line in Path(cfg.history_manifest["path"]).read_text().splitlines()]
    cfg = replace(cfg, updates_per_round=12, validation_steps=(0, 1, 3, 4, 8, 10, 12),
                  fixed_holdout=holdout_settings(tmp_path, [g for g in original if g["split"] == "validation"]))
    sparse = replace(cfg, learner=replace(cfg.learner, checkpoint_every_steps=2))
    interrupted = tmp_path / "interrupted"
    iteration.run(cfg, interrupted, rounds=1, max_steps_this_session=5)
    resumed = iteration.run(sparse, interrupted, rounds=1)
    continuous = tmp_path / "continuous"
    state = iteration.run(sparse, continuous, rounds=1)
    stage = continuous / "rounds/round-000"
    assert {p.name for p in (stage / "checkpoints").glob("*.pt")} == {
        "initial.pt", "final.pt", *[f"step-{s:09d}.pt" for s in (1, 2, 3, 4, 6, 8, 10, 12)]}
    assert {int(p.stem.split("-")[-1]) for p in (stage / "validation").glob("*.json")} == set(cfg.validation_steps)
    assert len(list((stage / "fixed_holdout").glob("*.json"))) == 7
    for root in (interrupted, continuous):
        assert not list(root.rglob("*.bin"))
        assert not list(root.rglob("*.steps.jsonl"))
        assert not list((root / "rounds/round-000/usage").rglob("*.metrics.jsonl"))
    a, b = [load_alphazero_checkpoint(s["latest_checkpoint"]["path"]) for s in (state, resumed)]
    assert a.learner_config["checkpoint_every_steps"] == b.learner_config["checkpoint_every_steps"] == 2
    assert a.sampling_rng_state == b.sampling_rng_state
    assert torch.equal(a.torch_cpu_rng_state, b.torch_cpu_rng_state)
    for key, tensor in a.model_state_dict.items():
        torch.testing.assert_close(tensor, b.model_state_dict[key], rtol=0, atol=0)
    for pid, saved in a.optimizer_state_dict["state"].items():
        for name, value in saved.items():
            torch.testing.assert_close(value, b.optimizer_state_dict["state"][pid][name], rtol=0, atol=0)
    with pytest.raises(ValueError, match="learner configuration"):
        AlphazeroLearner.resume(state["latest_checkpoint"]["path"], replace(sparse.learner, learning_rate=1e-4),
            replay_identity=a.replay_identity, round_index=a.round_index, round_steps_target=12)


def test_continuation_inherits_pool_optimizer_rng_and_absolute_rounds(tmp_path, monkeypatch):
    cfg = driver_case(tmp_path, monkeypatch)
    source = tmp_path/'parent'
    parent_state = iteration.run(cfg, source, rounds=2)
    state_path = source/'state.json'
    branch = replace(cfg, run_id='fork', initial_checkpoint=parent_state['latest_checkpoint'],
        continuation_state={'path':str(state_path), 'sha256':sha256(state_path)},
        selfplay=replace(cfg.selfplay, search_config={'simulations':16, 'determinizations':4},
            budget_randomization={'low_simulations':4, 'low_probability':.75, 'low_determinizations':1}))
    assert iteration.Config.from_dict(branch.to_dict()) == branch
    assert 'continuation_state' not in cfg.to_dict()
    assert iteration.check(branch)[1]['inherited_completed_rounds'] == 2
    fork_root = tmp_path/'branch'
    fork_state = iteration.run(branch, fork_root, rounds=3, max_steps_this_session=1)
    assert len(fork_state['completed_rounds']) == 2
    initial = load_alphazero_checkpoint(fork_root/'rounds/round-002/checkpoints/initial.pt')
    parent = load_alphazero_checkpoint(parent_state['latest_checkpoint']['path'])
    assert initial.total_train_step == parent.total_train_step
    assert initial.sampling_rng_state == parent.sampling_rng_state
    for key, values in initial.optimizer_state_dict['state'].items():
        for name, tensor in values.items():
            torch.testing.assert_close(tensor, parent.optimizer_state_dict['state'][key][name],rtol=0,atol=0)
    snapshot = json.loads((fork_root/'rounds/round-002/replay_snapshot.json').read_text())
    assert {g['round_index'] for g in snapshot['games']} == {2,3}
    assert {g['round_index'] for g in snapshot['evicted_games']} == {1}
    fork_state = iteration.run(branch, fork_root, rounds=3)
    assert len(fork_state['completed_rounds']) == 3
    assert load_alphazero_checkpoint(fork_state['latest_checkpoint']['path']).total_train_step == 7
    state_path.write_text(state_path.read_text()+'\n')
    with pytest.raises(ValueError, match='continuation state changed'):
        iteration.check(branch)


def tuning_case(cfg):
    execution = {"backend":"native_cuda_pool", "batch_interface":"native",
        "inference_mode":"compiled", "compile_mode":"native-cudagraph",
        "max_batch_size":500, "batch_buckets":[16,32,64,128,192,256,384,500],
        "pipeline_slots":1, "search_workers":12, "total_active_games":1000}
    old = replace(cfg, selfplay=replace(cfg.selfplay, execution=execution))
    updated = {**execution, "max_batch_size":768,
        "batch_buckets":[*execution["batch_buckets"],768], "pipeline_slots":2,
        "search_workers":14}
    new = replace(old, selfplay=replace(old.selfplay, execution=updated))
    return old, new


def test_execution_update_resumes_legacy_round_then_uses_new_settings(tmp_path, monkeypatch):
    old, new = tuning_case(driver_case(tmp_path, monkeypatch))
    root = tmp_path/'segmented'
    iteration.run(old, root, rounds=2, max_steps_this_session=1)
    # Simulate a round created by the old driver: manifest exists without the sidecar.
    stage = root/'rounds/round-000'
    (stage/'collection_config.json').unlink()
    manifest_before = (stage/'selfplay/manifest.json').read_bytes()
    frozen_before = (root/'config.json').read_bytes()
    state = iteration.run(new, root, rounds=2)
    first = json.loads((stage/'collection_config.json').read_text())
    second = json.loads((root/'rounds/round-001/collection_config.json').read_text())
    assert first['config']['execution']['max_batch_size'] == 500
    assert first['config']['execution']['pipeline_slots'] == 1
    assert first['config']['execution']['search_workers'] == 12
    assert first['requested_execution']['max_batch_size'] == 768
    assert second['config']['execution']['max_batch_size'] == 768
    assert second['config']['execution']['pipeline_slots'] == 2
    assert second['config']['execution']['search_workers'] == 14
    assert (stage/'selfplay/manifest.json').read_bytes() == manifest_before
    assert (root/'config.json').read_bytes() == frozen_before
    final = load_alphazero_checkpoint(state['latest_checkpoint']['path'])
    continuous = iteration.run(old, tmp_path/'continuous', rounds=2)
    other = load_alphazero_checkpoint(continuous['latest_checkpoint']['path'])
    assert final.total_train_step == other.total_train_step == 5
    assert final.sampling_rng_state == other.sampling_rng_state
    for key, tensor in final.model_state_dict.items():
        torch.testing.assert_close(tensor, other.model_state_dict[key], rtol=0, atol=0)
    for key, values in final.optimizer_state_dict['state'].items():
        for name, tensor in values.items():
            torch.testing.assert_close(tensor, other.optimizer_state_dict['state'][key][name], rtol=0, atol=0)
    invalid = replace(new, selfplay=replace(new.selfplay,
        execution={**new.selfplay.execution, 'candidate_buckets':[16,32]}))
    with pytest.raises(ValueError, match='identical frozen algorithm'):
        iteration.run(invalid, root, rounds=2)


def test_running_driver_reloads_tuning_at_next_round_boundary(tmp_path, monkeypatch):
    old, new = tuning_case(driver_case(tmp_path, monkeypatch))
    path = tmp_path/'requested.json'
    path.write_text(json.dumps(old.to_dict()))
    collect = iteration.generate
    seen = []
    def update_during_collection(config, root, **kwargs):
        seen.append((config.execution.max_batch_size, config.execution.pipeline_slots))
        result = collect(config, root, **kwargs)
        if config.round_index == old.last_round:
            path.write_text(json.dumps(new.to_dict()))
        return result
    monkeypatch.setattr(iteration, 'generate', update_during_collection)
    root = tmp_path/'live'
    state = iteration.run(old, root, rounds=2, config_path=path)
    assert len(state['completed_rounds']) == 2
    assert seen == [(500,1),(768,2)]
    revisions = sorted((root/'source').glob('*/config-iteration-*.json'))
    assert [json.loads(p.read_text())['selfplay']['execution']['max_batch_size'] for p in revisions] == [500,768]


def test_switch_to_serial_releases_retained_arena_before_collection(tmp_path, monkeypatch):
    from splendor.training_prefetch import RetainedArena

    cfg = driver_case(tmp_path, monkeypatch, outcome_lambda=0.8)
    cfg = replace(cfg, training_workers=1, retained_cache_bytes=cfg.cache_bytes)
    config_path = tmp_path / "live.json"
    config_path.write_text(json.dumps(cfg.to_dict()))
    releases = []
    closed_arenas = []
    original_close = RetainedArena.close
    original_emit = iteration._emit
    original_generate = iteration.generate

    def close(arena):
        original_close(arena)
        closed_arenas.append(arena.used_bytes)

    def emit(event, **row):
        if event == "training_cache_released":
            releases.append(row)
            if row["iteration"] == 1:
                limit = row["retained_arena_bytes"] * 3 // 4
                serial = replace(cfg, training_workers=0, retained_cache_bytes=limit)
                config_path.write_text(json.dumps(serial.to_dict()))
        original_emit(event, **row)

    def generate(collection_config, *args, **kwargs):
        if collection_config.round_index == cfg.last_round + 1:
            assert closed_arenas == [releases[0]["retained_arena_bytes"]]
        return original_generate(collection_config, *args, **kwargs)

    monkeypatch.setattr(RetainedArena, "close", close)
    monkeypatch.setattr(iteration, "_emit", emit)
    monkeypatch.setattr(iteration, "generate", generate)
    state = iteration.run(cfg, tmp_path / "output", rounds=2, config_path=config_path)
    assert len(state["completed_rounds"]) == 2
    assert releases[1]["retained_arena_bytes"] == 0
    assert 0 < releases[1]["cache_bytes"] <= releases[1]["retained_cache_limit_bytes"]


def test_collection_freeze_rejects_search_budget_changes(tmp_path):
    checkpoint = tmp_path/'checkpoint.pt'
    checkpoint.touch()
    raw = {'protocol':'mcts-selfplay-v2', 'run_id':'test', 'round_index':0,
        'checkpoint':str(checkpoint), 'num_games':2, 'seed':1,
        'search_config':{'simulations':16}, 'execution':{'backend':'native_cpu'}}
    iteration._collection_config(raw, tmp_path/'round')
    with pytest.raises(ValueError, match='identical frozen algorithm'):
        iteration._collection_config({**raw, 'search_config':{'simulations':32}}, tmp_path/'round')


def test_search_panel_size_execution_update_preserves_training_identity():
    import copy
    path = Path('configs/entity_attention_v1/random_budget_37423_p6k_v24k_20261019.json')
    new = json.loads(path.read_text())
    old = copy.deepcopy(new)
    old['search_evaluation']['pairs'] = 200
    old['search_evaluation']['execution'] = {'backend': 'native_batched', 'active_games': 100}
    for name in ('policy_a', 'policy_b'):
        old['search_evaluation'][name]['inference'] = {'mode': 'compiled'}
    assert iteration._algorithm_config(old) == iteration._algorithm_config(new)
    invalid = copy.deepcopy(new)
    invalid['search_evaluation']['policy_a']['search_config']['simulations'] = 128
    assert iteration._algorithm_config(old) != iteration._algorithm_config(invalid)
    assert new['search_evaluation']['pairs'] == 500
    assert new['search_evaluation']['execution'] == {**new['selfplay']['execution'], 'pipeline_slots': 1}
    assert new['selfplay']['execution']['pipeline_slots'] == 2
