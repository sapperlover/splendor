from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import sys
import threading
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import splendor.evaluation as evaluation
import splendor.evaluation_pool as evaluation_pool
from splendor.evaluation import SerializablePolicySpec, run_fixed_evaluation
from test_evaluation_pool import _config


def _greedy_config(tmp_path: Path, seeds: tuple[int, ...]):
    config = _config(tmp_path, pipeline_slots=1)
    return replace(
        config,
        policy_a=SerializablePolicySpec.greedy_checkpoint("A", config.policy_a.checkpoint),
        policy_b=SerializablePolicySpec.greedy_checkpoint("B", config.policy_b.checkpoint),
        game_seeds=seeds,
    )


def _pair_path(root: Path, pair_id: int) -> Path:
    return root / f"pair-{pair_id:07d}.jsonl"


def _valid_lines(path: Path) -> list[bytes]:
    return [line for line in path.read_bytes().splitlines() if line.strip()]


def test_resume_removes_stale_temps_and_replays_only_damaged_pairs(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    config = _greedy_config(tmp_path, (91, 92, 93, 94, 95))
    output = tmp_path / "recovery.json"
    first = run_fixed_evaluation(config, output)
    assert first.summary["passed"]
    root = first.game_log_root
    kept_pair = _pair_path(root, 0).read_bytes()
    sources = {pair_id: _valid_lines(_pair_path(root, pair_id)) for pair_id in range(5)}

    # One intact pair plus every failure shape a hard stop/power cut can leave.
    _pair_path(root, 1).write_bytes(b"")
    truncated = sources[2][0] + b"\n" + sources[2][1][: len(sources[2][1]) // 2]
    _pair_path(root, 2).write_bytes(truncated)
    _pair_path(root, 3).write_bytes(sources[3][0] + b"\n")
    _pair_path(root, 4).write_text(
        json.dumps({"pair_id": 4, "game_in_pair": 0}) + "\n"
        + json.dumps({"pair_id": 4, "game_in_pair": 1}) + "\n",
        encoding="utf-8",
    )
    (root / ".pair-0000000.12345.tmp").write_text("garbage", encoding="utf-8")
    (root / "pair-0000001.999.tmp").write_text("garbage", encoding="utf-8")

    replayed: list[int] = []
    original = evaluation_pool.evaluate_pooled

    def tracked(config, pair_ids, log_root, failure_root, on_pair, **kwargs):
        replayed.extend(pair_ids)
        return original(
            config, pair_ids, log_root, failure_root, on_pair, **kwargs
        )

    monkeypatch.setattr(evaluation_pool, "evaluate_pooled", tracked)
    resumed = run_fixed_evaluation(config, output, resume=True)

    assert sorted(replayed) == [1, 2, 3, 4]
    assert resumed.summary["passed"]
    assert resumed.summary["completed_pairs"] == 5
    assert resumed.summary["completed_games"] == 10
    assert _pair_path(root, 0).read_bytes() == kept_pair
    for pair_id in range(5):
        lines = _valid_lines(_pair_path(root, pair_id))
        assert len(lines) == 2
        records = [json.loads(line) for line in lines]
        assert sorted(record["game_in_pair"] for record in records) == [0, 1]
        assert all(len(record) > 2 for record in records)
    assert not list(root.glob("*.tmp")) and not list(root.glob(".*.tmp"))


def test_pool_on_pair_uses_memory_and_summary_runs_off_owner_thread(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    config = _greedy_config(tmp_path, (91, 92, 93, 94, 95))

    def fail_read(*_args, **_kwargs):
        raise AssertionError("on_pair must not re-read pair files")

    monkeypatch.setattr(evaluation.EvaluationGameStore, "pair_games", fail_read)
    summary_threads: list[str] = []
    original_summary = evaluation._evaluation_summary_from_records

    def tracked_summary(*args, **kwargs):
        summary_threads.append(threading.current_thread().name)
        return original_summary(*args, **kwargs)

    monkeypatch.setattr(evaluation, "_evaluation_summary_from_records", tracked_summary)
    result = run_fixed_evaluation(
        config, tmp_path / "offloaded.json", summary_every=1
    )

    assert result.summary["passed"]
    assert any(name == "evaluation-summary-writer" for name in summary_threads)
    assert summary_threads[-1] == threading.main_thread().name


def test_recorded_script_throttles_progress_events(tmp_path, monkeypatch):
    script_path = Path(__file__).resolve().parents[1] / "scripts/run_recorded_evaluation.py"
    spec = importlib.util.spec_from_file_location("run_recorded_evaluation_test", script_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)

    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "policy_a": {"name": "A", "kind": "baseline", "baseline_name": "random"},
                "policy_b": {"name": "B", "kind": "baseline", "baseline_name": "random"},
                "game_seeds": list(range(25)),
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "panel.json"
    seen_progress_every: list[int] = []

    def fake_run_fixed_evaluation(
        config, output, *, resume, summary_every, progress_every, progress_callback
    ):
        seen_progress_every.append(progress_every)
        progress_callback(0, 25)
        for completed in range(1, 26):
            progress_callback(completed, 25)
        summary = {"passed": True, "completed_pairs": 25}
        Path(output).write_text(json.dumps(summary), encoding="utf-8")
        return SimpleNamespace(summary=summary)

    class FakeRecorder:
        def __init__(self, output, config, state, frozen_config):
            self.root = Path(output)
            self.root.mkdir(parents=True, exist_ok=True)
            self.events_path = self.root / "events.jsonl"

        @contextmanager
        def stage(self, name):
            yield {"phase": name}

        def event(self, record):
            with self.events_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")

        def finish(self, status, error):
            return None

    monkeypatch.setattr(
        "splendor.evaluation.run_fixed_evaluation", fake_run_fixed_evaluation
    )
    monkeypatch.setattr(
        "splendor.alphazero_recording.InvocationRecorder", FakeRecorder
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_recorded_evaluation.py",
            "--config",
            str(config_path),
            "--output",
            str(output),
            "--progress-every",
            "10",
            "--summary-every",
            "200",
        ],
    )

    assert module.main() == 0
    assert seen_progress_every == [10]
    events_path = output.parent / "recording" / output.stem / "events.jsonl"
    events = [json.loads(line) for line in events_path.read_text(encoding="utf-8").splitlines()]
    assert [event["completed_pairs"] for event in events] == [0, 10, 20, 25]


def test_checkpoint_sha256_tracks_replaced_contents_with_same_mtime(tmp_path):
    torch.set_num_threads(1)
    config = _greedy_config(tmp_path, (91,))
    checkpoint_a = Path(config.policy_a.checkpoint)
    checkpoint_b = Path(config.policy_b.checkpoint)
    before = checkpoint_a.stat()
    old_digest = evaluation._checkpoint_sha256(checkpoint_a)

    replacement = checkpoint_b.read_bytes()
    assert len(replacement) == before.st_size
    shutil.copyfile(checkpoint_b, checkpoint_a)
    os.utime(
        checkpoint_a,
        ns=(before.st_atime_ns, before.st_mtime_ns),
    )
    after = checkpoint_a.stat()
    assert (after.st_size, after.st_mtime_ns) == (
        before.st_size,
        before.st_mtime_ns,
    )

    expected = hashlib.sha256(replacement).hexdigest()
    assert evaluation._checkpoint_sha256(checkpoint_a) == expected
    assert expected != old_digest
    result = run_fixed_evaluation(config, tmp_path / "replaced.json")
    assert result.summary["checkpoint_identity"]["policy_a"]["sha256"] == expected


def test_pair_callback_keeps_replay_while_default_pool_path_drops_it(
    tmp_path, monkeypatch
):
    torch.set_num_threads(1)
    config = _greedy_config(tmp_path, (91, 92))
    original = evaluation_pool.evaluate_pooled
    include_flags: list[bool] = []
    seen_runs: list[list[tuple]] = []

    def tracked(config, pair_ids, log_root, failure_root, on_pair, **kwargs):
        run_index = len(seen_runs)
        seen_runs.append([])
        include_flags.append(kwargs["include_replay"])

        def inspect(pair_result):
            seen_runs[run_index].append(pair_result.matches)
            return on_pair(pair_result)

        return original(
            config, pair_ids, log_root, failure_root, inspect, **kwargs
        )

    monkeypatch.setattr(evaluation_pool, "evaluate_pooled", tracked)
    replay_event_counts: list[int] = []

    def with_replay(pair_result):
        replay = pair_result.matches[0].replay
        assert replay is not None
        replay_event_counts.append(len(replay.events))

    run_fixed_evaluation(
        config, tmp_path / "with_callback.json", pair_callback=with_replay
    )
    run_fixed_evaluation(config, tmp_path / "without_callback.json")

    assert include_flags == [True, False]
    assert replay_event_counts and all(count >= 0 for count in replay_event_counts)
    assert all(
        match.replay is not None for matches in seen_runs[0] for match in matches
    )
    assert all(match.replay is None for matches in seen_runs[1] for match in matches)


def test_resume_rebuilds_truncated_summary_from_verified_pair_logs(tmp_path):
    torch.set_num_threads(1)
    config = _greedy_config(tmp_path, (91, 92, 93))
    output = tmp_path / "truncated_summary.json"
    first = run_fixed_evaluation(config, output)
    assert first.summary["passed"]

    output.write_text('{"completed_pairs": 3, "pairs": [', encoding="utf-8")
    resumed = run_fixed_evaluation(config, output, resume=True)

    rebuilt = json.loads(output.read_text(encoding="utf-8"))
    assert rebuilt == resumed.summary
    assert resumed.summary["passed"]
    assert resumed.summary["completed_pairs"] == 3
    assert resumed.summary["completed_games"] == 6
    assert len(resumed.pair_records) == 3
    assert all(len(records) == 2 for records in resumed.pair_records.values())


def test_progress_reports_total_only_after_pair_writer_confirms_disk(
    tmp_path, monkeypatch
):
    torch.set_num_threads(1)
    config = _greedy_config(tmp_path, (91, 92, 93))
    output = tmp_path / "confirmed_progress.json"
    root = Path(str(output) + ".games")
    write_started = threading.Event()
    release_write = threading.Event()
    written: list[int] = []
    original_write = evaluation_pool._PairLogWriter._write

    def blocked_write(self, pair_id, records):
        write_started.set()
        if not release_write.wait(timeout=15):
            raise AssertionError("pair writer test release timed out")
        original_write(self, pair_id, records)
        written.append(pair_id)

    monkeypatch.setattr(evaluation_pool._PairLogWriter, "_write", blocked_write)
    progress: list[tuple[int, int]] = []

    def progress_callback(completed, total):
        progress.append((completed, total))
        if completed == total:
            assert len(list(root.glob("pair-*.jsonl"))) == total

    errors: list[BaseException] = []

    def run():
        try:
            run_fixed_evaluation(
                config, output, progress_every=1, progress_callback=progress_callback
            )
        except BaseException as error:  # pragma: no cover - surfaced below
            errors.append(error)

    worker = threading.Thread(target=run)
    worker.start()
    assert write_started.wait(timeout=15)
    assert progress and all(completed < total for completed, total in progress)
    release_write.set()
    worker.join(timeout=30)

    assert not worker.is_alive()
    assert not errors
    assert sorted(written) == [0, 1, 2]
    assert progress[-1] == (3, 3)
    assert len([item for item in progress if item == (3, 3)]) == 1
