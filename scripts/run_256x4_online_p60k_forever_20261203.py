#!/usr/bin/env python3
"""Continue the best offline 256x4 checkpoint with a 60k online replay pool."""

import argparse
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from online_256x4_ablation_20261202 import PARENT, ROOT, build_config
from splendor.alphazero_recording import fsync_directory, read_json, sha256, write_json
from splendor.random_budget_iteration import Config, _freeze_collection_search_plan, _round_plan, check, run


RUN = "entity_attention_256x4_online_p60k_forever_20261203"
OUTPUT = ROOT / "runs" / RUN
PARENT_RUN = ROOT / "runs" / PARENT
PARENT_SNAPSHOT = PARENT_RUN / "rounds/round-011/replay_snapshot.json"
PARENT_SNAPSHOT_SHA = "1ca7d0adc427a038c1c7bf0d5c19957c43e0d5e959dfa7faf13df3659c2369e2"
REPLAY_GAMES = 60000
STEPS_PER_ROUND = 3000
EVALUATION_PERIOD = 6
EVALUATION_PAIRS = 10000
COLLECTION_CHANGE_FROM_ROUND = 42
COLLECTION_DETERMINIZATIONS = 1
COLLECTION_SEARCH_PLAN = {"from_round": 53, "simulations": 4096, "determinizations": 4}
COLLECTION_BATCH = 768
COLLECTION_BATCH_BUCKETS = [64, 128, 256, 500, COLLECTION_BATCH]


def collection_batch_config(raw):
    raw["selfplay"]["execution"].update(
        max_batch_size=COLLECTION_BATCH, batch_buckets=COLLECTION_BATCH_BUCKETS,
    )
    return raw


def active_config(raw):
    raw = collection_batch_config(raw)
    raw["selfplay"]["search_config"]["determinizations"] = COLLECTION_DETERMINIZATIONS
    return Config.from_dict(raw)


def prepare_inputs(directory, published_at):
    if sha256(PARENT_SNAPSHOT) != PARENT_SNAPSHOT_SHA:
        raise ValueError(f"source replay snapshot SHA-256 mismatch: {PARENT_SNAPSHOT}")
    games = read_json(PARENT_SNAPSHOT)["games"]
    counts = Counter(game["round_index"] for game in games)
    if counts != {index: 10000 for index in range(99, 105)}:
        raise ValueError(f"unexpected source replay rounds: {counts}")
    manifest = directory / "history.jsonl"
    with manifest.open("x", encoding="utf-8") as handle:
        for game in games:
            path = Path(game["path"])
            relative = path.relative_to(path.parents[4])
            handle.write(json.dumps({**game, "path": str(PARENT_RUN / relative)}, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())

    raw = collection_batch_config(build_config("baseline", ROOT))
    raw.pop("initial_collection_run_id")
    raw.update(
        run_id=RUN, first_round=min(counts)+1, last_round=max(counts)+1,
        history_manifest={"path": str(published_at / manifest.name), "sha256": sha256(manifest)},
        replay_max_games=REPLAY_GAMES, updates_per_round=STEPS_PER_ROUND,
        validation_steps=[step for step in raw["validation_steps"] if step <= STEPS_PER_ROUND],
        greedy_evaluation_every_rounds=EVALUATION_PERIOD,
        search_evaluation_every_rounds=EVALUATION_PERIOD,
    )
    for name in ("greedy_evaluation", "search_evaluation"):
        panel = raw[name]
        panel.update(pairs=EVALUATION_PAIRS, seed_start=62100000, policy_seed_base=62120000,
                     bootstrap_seed=62140000)
        panel["policy_a"]["name"] = RUN
        for side in ("policy_a", "policy_b"):
            if "search_config" in panel[side]:
                panel[side]["search_config"]["seed"] = 62150000
    write_json(directory / "source_pool.json", {
        "snapshot": {"path": str(PARENT_SNAPSHOT), "sha256": PARENT_SNAPSHOT_SHA},
        "games_by_data_round": dict(sorted(counts.items())),
    })
    write_json(directory / "config.json", raw)
    return raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="validate inputs without starting training")
    parser.add_argument("--rounds", type=int, help="optional absolute completed-round target")
    args = parser.parse_args()
    if args.rounds is not None and args.rounds < 1:
        parser.error("--rounds must be positive")

    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(variable, "1")
    os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "4")
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(ROOT / "runtime/torchinductor_cache"))
    os.chdir(ROOT)

    inputs = ROOT / "runtime" / RUN / "inputs"
    if args.check:
        with TemporaryDirectory(prefix="splendor-256x4-p60k-") as temporary:
            path = Path(temporary)
            raw = read_json(inputs / "config.json") if inputs.is_dir() else prepare_inputs(path, path)
            config = active_config(raw)
            _, report = check(config)
            if (OUTPUT / "config.json").is_file():
                state = read_json(OUTPUT / "state.json")
                _round_plan(config, OUTPUT, state, COLLECTION_CHANGE_FROM_ROUND, publish=False)
                _freeze_collection_search_plan(config, OUTPUT, state, COLLECTION_SEARCH_PLAN, publish=False)
            print(json.dumps({
                "output": str(OUTPUT),
                "source_pool": read_json((inputs if inputs.is_dir() else path) / "source_pool.json"),
                "updates_per_round": raw["updates_per_round"],
                "evaluation_every_rounds": raw["greedy_evaluation_every_rounds"],
                "evaluation_pairs": raw["greedy_evaluation"]["pairs"],
                "collection_search_total_simulations": config.selfplay.search_config["simulations"],
                "collection_search_determinizations": config.selfplay.search_config["determinizations"],
                "collection_change_from_round": COLLECTION_CHANGE_FROM_ROUND,
                "collection_search_plan": COLLECTION_SEARCH_PLAN,
                "collection_batch": raw["selfplay"]["execution"]["max_batch_size"],
                "collection_batch_buckets": raw["selfplay"]["execution"]["batch_buckets"],
                **report,
            }, indent=2))
        return

    inputs.parent.mkdir(parents=True, exist_ok=True)
    with (inputs.parent / ".inputs.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not inputs.exists():
            with TemporaryDirectory(prefix=".inputs-", dir=inputs.parent) as temporary:
                path = Path(temporary)
                prepare_inputs(path, inputs)
                path.rename(inputs)
                fsync_directory(inputs.parent)
    config = active_config(read_json(inputs / "config.json"))
    run(config, OUTPUT, rounds=args.rounds, round_plan_from=COLLECTION_CHANGE_FROM_ROUND,
        collection_search_plan=COLLECTION_SEARCH_PLAN)


if __name__ == "__main__":
    main()
