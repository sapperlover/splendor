"""Replay archived moves in the production GPU pool and publish policy-only labels."""
import argparse
from dataclasses import replace
from pathlib import Path
import time

import numpy as np

from run_r41_p3 import CHECKPOINT, SHA, SOURCE
from splendor.decision_probe import digest, read, write
from splendor.multiworker_gpu import collect
from splendor.selfplay_data import game_path, load_game
from splendor.selfplay_fast import FastSelfPlayConfig, _GameSession


class ReplaySession(_GameSession):
    def __init__(self, config, game_id, evaluator, model_version):
        a, meta = load_game(game_path(SOURCE / "selfplay", game_id))
        if (meta["checkpoint_sha256"] != SHA or meta["game_id"] != game_id
                or meta["run_id"] != config.run_id or meta["round_index"] != config.round_index):
            raise ValueError(f"source mismatch {game_id}")
        super().__init__(config, game_id, evaluator, model_version, seed_attempt=meta.get("game_seed_attempt", 0))
        self.archive = a
        self.trace = meta["trace"]
        self.target = a["policy_target"].copy()
        self.searched = 0

    def advance_archive(self):
        i = self.stepper.decision_count
        self.stepper.apply(int(self.archive["chosen_candidate_index"][i]))
        if self.stepper.trace["actions"][i] != self.trace["actions"][i]:
            raise ValueError(f"action mismatch {self.game_id}/{i}")

    def ensure_job(self):
        if self.job is not None:
            return
        while not self.finished and not self.archive["policy_weight"][self.stepper.decision_count]:
            self.advance_archive()
        if not self.finished:
            super().ensure_job()

    def take_result(self):
        a = self.archive
        i = self.stepper.decision_count
        lo, hi = a["candidate_offsets"][i:i+2]
        result = self.job.result
        if (self.low_budget or self.sampling_seed != int(a["sampling_seed"][i])
                or a["simulations"][i] != 1024 or sum(result.root_visit_counts) != 1024
                or result.transition_cap_hits or not result.searchable
                or not np.array_equal(self.encoded.candidate_features, a["candidate_features"][lo:hi])):
            raise ValueError(f"search alignment failed {self.game_id}/{i}")
        self.target[lo:hi] = result.policy_target
        self.searched += 1
        self.advance_archive()
        self.job = self.encoded = None

    def commit(self, root, fingerprint, checkpoint_sha, *, writer=None):
        if self.trace != self.stepper.trace or self.searched != np.count_nonzero(self.archive["policy_weight"]):
            raise ValueError(f"incomplete replay {self.game_id}")
        dest = root / f"game-{self.game_id:06d}.npy"
        tmp = dest.with_suffix(".tmp.npy")
        np.save(tmp, self.target, allow_pickle=False)
        tmp.replace(dest)
        return dict(game_id=self.game_id, decisions=self.searched, simulations=1024*self.searched)


def configure(source, arm):
    chance = arm in ("C", "D")
    return replace(source, add_root_noise=arm in ("A", "C"),
                   search_backend="native_chance" if chance else "native",
                   search_config=replace(source.search_config, determinizations=1 if chance else 4),
                   chance_widening=dict(k=1., alpha=.5) if chance else None)


def run(arm, output, limit):
    source = FastSelfPlayConfig.from_dict(read(SOURCE / "collection_config.json")["config"])
    search = source.search_config
    if (Path(source.checkpoint) != CHECKPOINT or digest(CHECKPOINT) != SHA
            or source.execution.precision != "bfloat16" or source.execution.backend != "native_cuda_pool"
            or (search.simulations, search.determinizations, search.root_noise_fraction,
                search.dirichlet_alpha, search.fpu_reduction, search.c_puct) != (1024, 4, .25, .3, .3, 1.)):
        raise ValueError("unexpected P0-B search source")
    config = configure(source, arm)
    games = read(SOURCE / "collection_index.json")["games"][:limit]
    if limit is not None:
        config = replace(config, num_games=len(games), execution=replace(
            config.execution, inference_mode="eager", compile_mode=None, batch_buckets=()))
    output.mkdir(parents=True, exist_ok=True)
    spec = dict(arm=arm, limit=limit, config=config.to_dict(), sha=SHA)
    manifest = output / "config.json"
    if manifest.exists() and read(manifest) != spec:
        raise ValueError("search configuration changed")
    write(manifest, spec)
    missing = []
    for g in games:
        gid = g["game_id"]
        path = game_path(SOURCE / "selfplay", gid)
        stat = path.stat()
        if str(path) != g["path"] or (stat.st_size, stat.st_mtime_ns) != (g["size"], g["mtime_ns"]):
            raise ValueError(f"archive changed {path}")
        if not (output / f"game-{gid:06d}.npy").exists():
            missing.append(gid)
    print(arm, "games to relabel", len(missing), flush=True)
    if not missing:
        return
    start = time.monotonic()

    def progress(done, total):
        if done % 100 == 0 or done == total:
            print(arm, f"{done}/{total}", round(time.monotonic()-start, 1), "s", flush=True)

    results, _ = collect(config, output, tuple(missing), digest(manifest), SHA,
                         progress_callback=progress, completed_before=len(games)-len(missing),
                         session_factory=ReplaySession)
    if {g["game_id"] for worker in results for g in worker["completed"]} != set(missing):
        raise ValueError("incomplete search batch")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=list("ABCD"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    run(args.arm, args.output, args.limit)
