from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from splendor.actor_critic import ActorCritic
from splendor.features import FEATURE_SCHEMA_VERSION
from splendor.mcts_policy import MCTSConfig
from splendor.ppo import TRAINING_CHECKPOINT_FORMAT_VERSION
from splendor.replay import RULESET_ID
from splendor.search_inference import FrozenSearchInference, InferenceStats
from splendor.selfplay_data import game_path, load_game, validate_game_arrays
from splendor.selfplay_fast import (
    ExecutionConfig, FastSelfPlayConfig, _AsyncGameWriter, generate, validate_run,
)


def _checkpoint(path: Path) -> Path:
    model = ActorCritic()
    torch.save({
        "format_version": TRAINING_CHECKPOINT_FORMAT_VERSION,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "metadata": {"rules_version": RULESET_ID},
        "model_config": asdict(model.config),
        "model_state_dict": model.state_dict(),
    }, path)
    return path


def _config(checkpoint: Path, *, run_id: str, games: int = 2) -> FastSelfPlayConfig:
    return FastSelfPlayConfig(
        protocol="mcts-selfplay-v2", run_id=run_id, round_index=0,
        checkpoint=str(checkpoint), num_games=games, seed=8741,
        search_config=MCTSConfig(simulations=2, determinizations=1),
        execution=ExecutionConfig(
            backend="batched_cpu", workers=1, active_games_per_worker=2,
            max_batch_size=2, max_batch_wait_ms=1.0,
        ),
        validation_fraction=0.0,
    )


def test_generate_cleans_interrupted_temporary_files(tmp_path):
    cfg = _config(_checkpoint(tmp_path / "model.pt"), run_id="tmp-cleanup", games=1)
    root = tmp_path / "run"
    generate(cfg, root)
    temporary = root / "games" / ".game-000000.npz.1234.deadbeef.tmp"
    temporary.write_bytes(b"partial")

    summary = generate(cfg, root, resume=True)

    assert summary["completed_games"] == 1
    assert not temporary.exists()


def test_resume_quarantines_zero_and_truncated_archives_and_recollects(tmp_path):
    cfg = _config(_checkpoint(tmp_path / "model.pt"), run_id="corrupt-resume", games=3)
    root = tmp_path / "run"
    generate(cfg, root)
    game_path(root, 0).write_bytes(b"")
    original = game_path(root, 1).read_bytes()
    game_path(root, 1).write_bytes(original[: max(1, len(original) // 3)])

    summary = generate(cfg, root, resume=True)

    assert summary["completed_games"] == summary["expected_games"] == 3
    quarantined = list((root / "games" / ".corrupt_quarantine").glob("game-*.corrupt"))
    assert len(quarantined) >= 2
    assert validate_run(root)["missing_games"] == 0
    for game_id in range(3):
        arrays, metadata = load_game(game_path(root, game_id))
        validate_game_arrays(
            arrays, metadata, expected_game_id=game_id,
            fingerprint=metadata["semantic_fingerprint"],
            simulations=cfg.search_config.simulations,
            worlds=cfg.search_config.determinizations,
            split=metadata["split"],
        )


def test_resume_quarantines_unparseable_and_foreign_metadata(tmp_path):
    cfg = _config(_checkpoint(tmp_path / "model.pt"), run_id="metadata-resume", games=2)
    root = tmp_path / "run"
    generate(cfg, root)

    arrays, metadata = load_game(game_path(root, 0))
    foreign = dict(metadata, run_id="some-other-run")
    np.savez_compressed(game_path(root, 0), **arrays,
                        metadata_json=np.asarray(json.dumps(foreign)))
    arrays, _ = load_game(game_path(root, 1))
    np.savez_compressed(game_path(root, 1), **arrays,
                        metadata_json=np.asarray("{not valid json"))

    summary = generate(cfg, root, resume=True)

    assert summary["completed_games"] == summary["expected_games"] == 2
    quarantined = list((root / "games" / ".corrupt_quarantine").glob("game-*.corrupt"))
    assert len(quarantined) >= 2
    assert validate_run(root)["missing_games"] == 0
    for game_id in range(2):
        arrays, metadata = load_game(game_path(root, game_id))
        validate_game_arrays(
            arrays, metadata, expected_game_id=game_id,
            fingerprint=metadata["semantic_fingerprint"],
            simulations=cfg.search_config.simulations,
            worlds=cfg.search_config.determinizations,
            split=metadata["split"],
        )


def test_async_writer_propagates_failure_and_flushes_normal_exit(tmp_path, monkeypatch):
    import splendor.selfplay_fast as selfplay

    summary = {"bytes": 0, "write_seconds": 0.0}
    writer = _AsyncGameWriter(tmp_path / "failed")
    monkeypatch.setattr(selfplay, "commit_game", lambda *args, **kwargs: (_ for _ in ()).throw(OSError("disk full")))
    writer.submit(0, {"value": np.zeros(1, dtype=np.float32)}, summary)
    with pytest.raises(OSError, match="disk full"):
        writer.close()

    monkeypatch.undo()
    cfg = _config(_checkpoint(tmp_path / "model.pt"), run_id="flush-all", games=2)
    root = tmp_path / "run"
    generate(cfg, root)
    for game_id in range(2):
        arrays, metadata = load_game(game_path(root, game_id))
        validate_game_arrays(
            arrays, metadata, expected_game_id=game_id,
            fingerprint=metadata["semantic_fingerprint"],
            simulations=cfg.search_config.simulations,
            worlds=cfg.search_config.determinizations,
            split=metadata["split"],
        )


def test_status_keeps_latency_percentiles_without_raw_samples(tmp_path):
    cfg = _config(_checkpoint(tmp_path / "model.pt"), run_id="status-latency", games=1)
    root = tmp_path / "run"
    generate(cfg, root)
    status = json.loads((root / "status.json").read_text(encoding="utf-8"))

    assert "decision_latencies_ms" not in status
    assert set(status["decision_latency"]) == {
        "count", "mean_ms", "p50_ms", "p95_ms", "p99_ms", "max_ms",
    }
    assert status["decision_latency"]["count"] > 0


def test_native_hot_path_does_not_snapshot_compile_stats_per_batch():
    class CountingCompileStats:
        def __init__(self):
            self.calls = 0

        def to_dict(self):
            self.calls += 1
            return {"compiled_calls": {}}

    evaluator = object.__new__(FrozenSearchInference)
    evaluator.stats = InferenceStats()
    evaluator.compiled = SimpleNamespace(stats=CountingCompileStats())

    for rows in (1, 2, 4, 8):
        evaluator._record_native(rows, h2d=0.0, forward=0.0, d2h=0.0)
    assert evaluator.compiled.stats.calls == 0

    snapshot = evaluator.stats_dict()
    assert evaluator.compiled.stats.calls == 1
    assert snapshot["physical_model_batches"] == 4


def test_resume_quarantines_missing_required_array_and_refuses_unverified_reuse(tmp_path):
    from splendor.alphazero_replay import ReplayRun, build_replay_index
    from splendor.selfplay_data import VerifiedCollection

    cfg = _config(_checkpoint(tmp_path / "model.pt"), run_id="missing-array", games=2)
    root = tmp_path / "run"
    generate(cfg, root)

    # Remove candidate_features while preserving valid metadata_json.
    target = game_path(root, 0)
    with np.load(target, allow_pickle=False) as archive:
        kept = {name: archive[name].copy() for name in archive.files if name != "candidate_features"}
    np.savez_compressed(target, **kept)

    verified = VerifiedCollection()
    summary = generate(cfg, root, resume=True, verified=verified)
    assert summary["completed_games"] == 2
    quarantined = list((root / "games" / ".corrupt_quarantine").glob("game-000000*.corrupt"))
    assert len(quarantined) == 1
    assert target.resolve() in verified.archives

    # Replay index accepts the re-collected valid archive and validate_run agrees.
    index = build_replay_index([ReplayRun(0, cfg.run_id, root)], max_games=10, verified=verified)
    assert index.total_games == 2
    assert validate_run(root)["missing_games"] == 0


def test_v3_resume_summary_matches_validate_run_counts(tmp_path):
    from splendor.selfplay_fast import SearchBudgetRandomization

    cfg = FastSelfPlayConfig(
        protocol="mcts-selfplay-v2", run_id="v3-resume-counts", round_index=0,
        checkpoint=str(_checkpoint(tmp_path / "model.pt")), num_games=2, seed=8742,
        search_config=MCTSConfig(simulations=4, determinizations=1),
        execution=ExecutionConfig(
            backend="batched_cpu", workers=1, active_games_per_worker=1,
            max_batch_size=2, max_batch_wait_ms=1.0,
        ),
        validation_fraction=0.0,
        budget_randomization=SearchBudgetRandomization(
            low_probability=0.5, low_simulations=2, low_determinizations=1,
        ),
    )
    root = tmp_path / "run"
    generate(cfg, root)
    # Simulate crash after game 0 committed, before game 1 or summary.json existed.
    game_path(root, 1).unlink()
    (root / "summary.json").unlink()

    resumed = generate(cfg, root, resume=True)
    checked = validate_run(root)
    for key in (
        "completed_games", "samples", "policy_samples", "simulations",
        "low_budget_decisions", "full_budget_decisions", "forced_playouts", "pruned_visits",
    ):
        assert resumed[key] == checked[key], key


def test_progress_never_reports_complete_before_archives_are_published(tmp_path, monkeypatch):
    import threading
    import time
    import splendor.selfplay_fast as selfplay

    cfg = _config(_checkpoint(tmp_path / "model.pt"), run_id="progress-publish", games=2)
    root = tmp_path / "run"
    real_commit = selfplay.commit_game
    observed: list[tuple[int, int, int]] = []

    def slow_commit(r, gid, arrays, *, fsync=True):
        time.sleep(0.05)
        return real_commit(r, gid, arrays, fsync=fsync)

    monkeypatch.setattr(selfplay, "commit_game", slow_commit)

    def on_progress(done: int, total: int) -> None:
        on_disk = len(list((root / "games").glob("game-*.npz"))) if (root / "games").is_dir() else 0
        observed.append((done, total, on_disk))

    generate(cfg, root, progress_callback=on_progress)
    assert observed
    assert observed[-1] == (2, 2, 2)
    for done, total, on_disk in observed:
        if done == total:
            assert on_disk == total


def test_commit_game_defaults_to_fsync_true_and_online_lambda_detects_same_size_mtime_swap(tmp_path, monkeypatch):
    import inspect
    import os
    from splendor.online_lambda import prepare_round_targets
    from splendor.selfplay_data import commit_game
    from splendor.selfplay_fast import SearchBudgetRandomization

    assert inspect.signature(commit_game).parameters["fsync"].default is True

    ckpt = _checkpoint(tmp_path / "model.pt")
    cfg = FastSelfPlayConfig(
        protocol="mcts-selfplay-v2", run_id="lambda-sha-check", round_index=0,
        checkpoint=str(ckpt), num_games=1, seed=8743,
        search_config=MCTSConfig(simulations=4, determinizations=1),
        execution=ExecutionConfig(
            backend="batched_cpu", workers=1, active_games_per_worker=1,
            max_batch_size=2, max_batch_wait_ms=1.0,
        ),
        validation_fraction=0.0,
        budget_randomization=SearchBudgetRandomization(
            low_probability=0.5, low_simulations=2, low_determinizations=1,
        ),
    )
    run_dir = tmp_path / "selfplay"
    generate(cfg, run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    gpath = game_path(run_dir, 0)
    _, meta = load_game(gpath)
    st = gpath.stat()
    snapshot = {
        "digest": "snap-0",
        "teacher": {"sha256": manifest["checkpoint_identity"]["sha256"]},
        "value_positions": int(meta["decision_count"]),
        "games": [{
            "round_index": 0, "run_id": cfg.run_id, "game_id": 0, "split": "train",
            "decision_count": int(meta["decision_count"]),
            "path": str(gpath.resolve()), "size": st.st_size, "mtime_ns": st.st_mtime_ns,
        }],
    }
    lam_root = tmp_path / "lambda_root"
    lam_manifest = tmp_path / "round_lambda.json"
    prepare_round_targets(lam_root, lam_manifest, snapshot, lam=0.8, collection_round=0, previous_sources={})

    # Replace targets.npy with same byte length and preserved mtime_ns.
    targets_path = next(lam_root.rglob("targets.npy"))
    old_stat = targets_path.stat()
    arr = np.load(targets_path, allow_pickle=False).copy()
    arr[...] = -0.75
    tmp_npy = targets_path.with_suffix(".swap")
    with tmp_npy.open("wb") as handle:
        np.save(handle, arr, allow_pickle=False)
    swapped_bytes = tmp_npy.read_bytes()
    assert len(swapped_bytes) == old_stat.st_size
    targets_path.write_bytes(swapped_bytes)
    os.utime(targets_path, ns=(old_stat.st_atime_ns, old_stat.st_mtime_ns))

    with pytest.raises(ValueError, match="Frozen λ targets changed"):
        prepare_round_targets(lam_root, lam_manifest, snapshot, lam=0.8, collection_round=0, previous_sources={})


def test_resume_io_error_preserves_archive_and_quarantine_failure_keeps_original(tmp_path, monkeypatch):
    import errno

    import splendor.selfplay_data as selfplay_data
    from splendor.selfplay_fast import _quarantine_corrupt_game

    cfg = _config(_checkpoint(tmp_path / "model.pt"), run_id="io-error-preserve", games=2)
    root = tmp_path / "run"
    generate(cfg, root)
    target = game_path(root, 0)
    original = target.read_bytes()
    real_load = selfplay_data.np.load

    def io_failing_load(path, *args, **kwargs):
        if Path(path) == target:
            raise OSError(errno.EIO, "Input/output error", str(path))
        return real_load(path, *args, **kwargs)

    monkeypatch.setattr(selfplay_data.np, "load", io_failing_load)
    with pytest.raises(OSError) as caught:
        generate(cfg, root, resume=True)
    assert str(target) in str(caught.value)
    assert target.read_bytes() == original
    quarantine = root / "games" / ".corrupt_quarantine"
    assert not quarantine.exists() or not list(quarantine.iterdir())

    monkeypatch.undo()
    original_archive = tmp_path / "rename-failure.npz"
    original_archive.write_bytes(original)

    def failing_replace(*args, **kwargs):
        raise OSError(errno.EIO, "Input/output error")

    monkeypatch.setattr("splendor.selfplay_fast.os.replace", failing_replace)
    with pytest.raises(OSError):
        _quarantine_corrupt_game(original_archive)
    assert original_archive.read_bytes() == original


def test_resume_rebuilds_stale_or_truncated_summary(tmp_path):
    from splendor.selfplay_fast import SearchBudgetRandomization

    cfg = FastSelfPlayConfig(
        protocol="mcts-selfplay-v2", run_id="summary-rebuild", round_index=0,
        checkpoint=str(_checkpoint(tmp_path / "model.pt")), num_games=2, seed=8744,
        search_config=MCTSConfig(simulations=4, determinizations=1),
        execution=ExecutionConfig(
            backend="batched_cpu", workers=1, active_games_per_worker=1,
            max_batch_size=2, max_batch_wait_ms=1.0,
        ),
        validation_fraction=0.0,
        budget_randomization=SearchBudgetRandomization(
            low_probability=0.5, low_simulations=2, low_determinizations=1,
        ),
    )
    root = tmp_path / "run"
    generate(cfg, root)
    checked = validate_run(root)
    summary_path = root / "summary.json"

    stale = json.loads(summary_path.read_text(encoding="utf-8"))
    stale["samples"] += 1000
    stale["low_budget_decisions"] += 7
    summary_path.write_text(json.dumps(stale, sort_keys=True), encoding="utf-8")
    rebuilt = generate(cfg, root, resume=True)
    assert rebuilt["samples"] == checked["samples"]
    assert rebuilt["low_budget_decisions"] == checked["low_budget_decisions"]
    assert json.loads(summary_path.read_text(encoding="utf-8"))["samples"] == checked["samples"]

    summary_path.write_text('{"protocol": ', encoding="utf-8")
    rebuilt = generate(cfg, root, resume=True)
    assert rebuilt["completed_games"] == cfg.num_games
    assert rebuilt["samples"] == checked["samples"]
    assert json.loads(summary_path.read_text(encoding="utf-8"))["samples"] == checked["samples"]


def test_boundary_sync_helpers_and_selfplay_end_barrier(tmp_path, monkeypatch):
    import os
    from splendor import alphazero_recording, evaluation

    # 1. Local fs invokes both fsync(dir) and syncfs(dir); NFS skips syncfs.
    syncfs_calls = []
    monkeypatch.setattr(alphazero_recording, "_load_libc_syncfs", lambda: lambda fd: (syncfs_calls.append(fd), 0)[1])
    monkeypatch.setattr(alphazero_recording, "_filesystem_type", lambda _p: "ext4")
    alphazero_recording.sync_directory_tree(tmp_path)
    assert len(syncfs_calls) == 1

    monkeypatch.setattr(alphazero_recording, "_filesystem_type", lambda _p: "nfs4")
    alphazero_recording.sync_directory_tree(tmp_path)
    assert len(syncfs_calls) == 1

    # 2. write_json / atomic_write_json(fsync=True) fsync parent dir; fsync=False skips all fsync.
    fsync_fds = []
    real_fsync = os.fsync
    monkeypatch.setattr(os, "fsync", lambda fd: (fsync_fds.append(fd), real_fsync(fd))[1])
    evaluation.atomic_write_json(tmp_path / "nofsync.json", {"a": 1}, fsync=False)
    assert fsync_fds == []
    evaluation.atomic_write_json(tmp_path / "withfsync.json", {"a": 1}, fsync=True)
    assert len(fsync_fds) == 2
    fsync_fds.clear()
    alphazero_recording.write_json(tmp_path / "meta.json", {"ok": True})
    assert len(fsync_fds) == 2

    # 3. generate() calls sync_directory_tree(root / "games") once at collection end.
    synced_dirs = []
    monkeypatch.setattr(alphazero_recording, "sync_directory_tree", lambda p: synced_dirs.append(Path(p)))
    cfg = FastSelfPlayConfig(
        protocol="mcts-selfplay-v2", run_id="sync-barrier", round_index=0,
        checkpoint=str(_checkpoint(tmp_path / "sync-model.pt")), num_games=1, seed=8799,
        search_config=MCTSConfig(simulations=2, determinizations=1),
        execution=ExecutionConfig(
            backend="batched_cpu", workers=1, active_games_per_worker=1,
            max_batch_size=2, max_batch_wait_ms=1.0,
        ),
        validation_fraction=0.0,
    )
    root = tmp_path / "sync-selfplay"
    generate(cfg, root)
    assert synced_dirs == [root.resolve() / "games"]
