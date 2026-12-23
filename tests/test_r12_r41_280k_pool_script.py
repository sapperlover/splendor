"""Verify R12-R41 ~280k pool collection and 200k-step / 2.5k-validation schedule."""

from __future__ import annotations

import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import prepare_r12_r41_280k_pool_20261223 as prep
import run_r12_r41_280k_offline_20261223 as runner
from prepare_256x4_cloud_latest100k_20261130 import digest_json
from splendor.alphazero_recording import write_json


def test_collect_pool_keeps_only_train_for_r12_r31_and_full_split_for_r32_r41(tmp_path, monkeypatch):
    monkeypatch.setattr(prep, "ROUND_GAMES", 4)
    monkeypatch.setattr(prep, "LOCAL_ROUNDS", (11, 30, 31, 40))
    monkeypatch.setattr(prep, "VALIDATION_LOCAL_ROUNDS", frozenset((31, 40)))
    monkeypatch.setattr(prep, "WINDOW_ZERO_BASED", tuple(r + prep.ROUND_OFFSET for r in (11, 30, 31, 40)))
    monkeypatch.setattr(prep, "WINDOW_ABSOLUTE", tuple(r + prep.ROUND_OFFSET + 1 for r in (11, 30, 31, 40)))

    import prepare_256x4_color_ablation_20261211 as color_prep

    monkeypatch.setattr(color_prep, "ROUND_GAMES", 4)

    parent = tmp_path / "p60k"
    for local_round in (11, 30, 31, 40):
        round_index = local_round + prep.ROUND_OFFSET
        games_dir = parent / "rounds" / f"round-{local_round:03d}" / "selfplay" / "games"
        games_dir.mkdir(parents=True)
        rows = []
        for gid in range(4):
            path = games_dir / f"game-{gid:06d}.npz"
            path.write_bytes(b"npz" * (gid + 1))
            stat = path.stat()
            rows.append({
                "round_index": round_index,
                "game_id": gid,
                "run_id": f"{prep.RUN_ID}-round-{local_round:03d}",
                "path": str(path),
                "split": "validation" if gid == 3 else "train",
                "decision_count": 10 + gid,
                "policy_samples": 3,
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
            })
        body = {"games": rows}
        body["digest"] = digest_json(body)
        write_json(parent / "rounds" / f"round-{local_round:03d}" / "replay_snapshot.json", body)

    rows, core = prep.collect_pool(parent)
    # Rounds 11 & 30 keep 3 train rows each; rounds 31 & 40 keep all 4 rows each -> 14 total.
    assert len(rows) == 14
    assert core["row_stats"]["splits"]["train"]["games"] == 12
    assert core["row_stats"]["splits"]["validation"]["games"] == 2
    assert core["round_counts"] == {
        str(11 + prep.ROUND_OFFSET): 3,
        str(30 + prep.ROUND_OFFSET): 3,
        str(31 + prep.ROUND_OFFSET): 4,
        str(40 + prep.ROUND_OFFSET): 4,
    }


def test_280k_arm_config_and_2500_validation_schedule(tmp_path):
    pool_dir = tmp_path / "pool"
    pool_dir.mkdir()
    manifest = pool_dir / "pool_games.jsonl"
    manifest.write_text("", encoding="utf-8")
    round_counts = {str(r + prep.ROUND_OFFSET): (9000 if r < 31 else 10000) for r in range(11, 41)}
    train_positions = 21_250_000
    pool = {
        "manifest_sha256": "0" * 64,
        "games": sum(round_counts.values()),
        "round_counts": round_counts,
        "cache_mib": 46080,
        "validation_cache_mib": 3072,
        "splits": {
            "train": {"games": 270_000, "positions": train_positions, "policy_positions": 4_600_000},
            "validation": {"games": 10_000, "positions": 787_083, "policy_positions": 170_003},
        },
    }

    cfg = runner.arm_config("color_v2_384x8", pool, pool_dir, loader_workers=8)
    assert cfg.model_config["hidden"] == 384 and cfg.model_config["layers"] == 8
    assert cfg.model_config["color_tokens"] is True and cfg.model_config["color_v2"] is True
    assert cfg.learner.learning_rate == 1e-4
    assert cfg.learner.weight_decay == 1e-4
    assert cfg.learner.checkpoint_every_steps == 2500
    assert cfg.training_workers == 4
    assert cfg.loader_workers == 8
    assert math.ceil(cfg.draw_exposures * train_positions / cfg.learner.batch_size) == 200_000

    schedule = runner.validation_steps_schedule()
    assert len(schedule) == 80
    assert schedule[0] == 2500 and schedule[1] == 5000 and schedule[-1] == 200_000

    cfg_256 = runner.arm_config("color_v2_256x4", pool, pool_dir)
    assert cfg_256.model_config["hidden"] == 256 and cfg_256.model_config["layers"] == 4
    assert cfg_256.model_config["color_v2"] is True
