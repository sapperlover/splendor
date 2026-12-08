#!/usr/bin/env python3
"""Fork the 256x4 online run at the start of R42 with outcome lambda 0.6."""

import argparse
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from splendor.alphazero_recording import fsync_directory, read_json, sha256, write_json
from splendor.random_budget_iteration import Config, check, collection_request, run


RUN = "entity_attention_256x4_online_r42_lambda06_20261207"
OUTPUT = ROOT / "runs" / RUN
INPUTS = ROOT / "runtime" / RUN / "inputs"
PARENT = ROOT / "runs/entity_attention_256x4_online_p60k_forever_20261203"
PRIOR_ROUND = PARENT / "rounds/round-040"
FIRST_DATA_ROUND = 146  # R42, after R41's final checkpoint.
OUTCOME_LAMBDA = 0.6


def frozen_input(path, digest):
    return {"path": str(path), "sha256": digest}


PARENT_CONFIG = frozen_input(PARENT / "config.json",
    "5b47225d1982dc8a9f1a6d67d921dfe0630b94e3b1de901b26654936b1252060")
PRIOR_COLLECTION = frozen_input(PRIOR_ROUND / "collection_config.json",
    "a561090f092149d794ab250d8f23e76105cdd7aec33207c86f84a7b6c9927f49")
PRIOR_SNAPSHOT = frozen_input(PRIOR_ROUND / "replay_snapshot.json",
    "0343a167dea14a7c2a90ee38db2943dfb665804be458de40011c3f9add15de41")
INITIAL_CHECKPOINT = frozen_input(PRIOR_ROUND / "checkpoints/final.pt",
    "210c02dbc9a3883f4189bbfa60aa45bb561ef059a6e7c95bd6ddcc089f2ad6a1")
INITIAL_HOLDOUT = frozen_input(PARENT / "fixed_holdout/blocks/iterations-037-042/manifest.json",
    "7c7dfb77752fb788e024f1160e6236d9b871be8e59869ff2b3e2b828d00687dc")


def read_frozen(reference):
    path = Path(reference["path"])
    if sha256(path) != reference["sha256"]:
        raise ValueError(f"source changed: {path}")
    return read_json(path)


def prepare_inputs(directory, published_at):
    raw = read_frozen(PARENT_CONFIG)
    collection = read_frozen(PRIOR_COLLECTION)["config"]
    snapshot = read_frozen(PRIOR_SNAPSHOT)
    games = snapshot["games"]
    counts = Counter(game["round_index"] for game in games)
    expected = dict.fromkeys(range(FIRST_DATA_ROUND - 6, FIRST_DATA_ROUND), raw["new_games_per_round"])
    if counts != expected or len(games) != raw["replay_max_games"]:
        raise ValueError(f"unexpected R41 replay window: {counts}")

    history = directory / "history.jsonl"
    with history.open("x", encoding="utf-8") as handle:
        for game in games:
            handle.write(json.dumps(game, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())

    raw.update(
        run_id=RUN, initial_checkpoint=INITIAL_CHECKPOINT, outcome_lambda=OUTCOME_LAMBDA,
        first_round=min(counts) + 1, last_round=FIRST_DATA_ROUND,
        history_manifest=frozen_input(published_at / history.name, sha256(history)),
    )
    for key in ("search_config", "budget_randomization", "execution"):
        raw["selfplay"][key] = collection[key]
    raw["six_round_holdout"]["manifest"] = INITIAL_HOLDOUT
    for panel in ("greedy_evaluation", "search_evaluation"):
        raw[panel]["policy_a"]["name"] = RUN
    write_json(directory / "source_pool.json", {
        "parent_config": PARENT_CONFIG,
        "collection_config": PRIOR_COLLECTION,
        "snapshot": PRIOR_SNAPSHOT,
        "games_by_data_round": dict(sorted(counts.items())),
    })
    write_json(directory / "config.json", raw)
    return raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="validate inputs without starting training")
    parser.add_argument("--rounds", type=int, help="optional total number of rounds in this fork")
    args = parser.parse_args()
    if args.rounds is not None and args.rounds < 1:
        parser.error("--rounds must be positive")

    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(variable, "1")
    os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "4")
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(ROOT / "runtime/torchinductor_cache"))
    os.chdir(ROOT)

    if args.check:
        with TemporaryDirectory(prefix="splendor-r42-lambda06-") as temporary:
            directory = INPUTS if INPUTS.is_dir() else Path(temporary)
            raw = read_json(directory / "config.json") if directory == INPUTS else prepare_inputs(directory, directory)
            config = Config.from_dict(raw)
            _, report = check(config)
            collection = collection_request(config, config.initial_checkpoint, 0)
            print(json.dumps({
                "output": str(OUTPUT),
                "initial_checkpoint": config.initial_checkpoint,
                "source_pool": read_json(directory / "source_pool.json"),
                "first_data_round": collection["round_index"],
                "collection_search": collection["search_config"],
                "collection_budget_randomization": collection["budget_randomization"],
                "collection_batch": collection["execution"]["max_batch_size"],
                "evaluation_every_rounds": config.greedy_evaluation_every_rounds,
                "evaluation_pairs": raw["greedy_evaluation"]["pairs"],
                **report,
            }, indent=2))
        return

    INPUTS.parent.mkdir(parents=True, exist_ok=True)
    with (INPUTS.parent / ".inputs.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not INPUTS.exists():
            with TemporaryDirectory(prefix=".inputs-", dir=INPUTS.parent) as temporary:
                directory = Path(temporary)
                prepare_inputs(directory, INPUTS)
                directory.rename(INPUTS)
                fsync_directory(INPUTS.parent)

    config = Config.from_dict(read_json(INPUTS / "config.json"))
    run(config, OUTPUT, rounds=args.rounds)


if __name__ == "__main__":
    main()
