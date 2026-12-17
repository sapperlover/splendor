"""R41 P3: paired fixed-root search diagnostics and same-network arenas."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from itertools import combinations
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

from splendor.compact_trace import decode_request, replay_trace
from splendor.contracts import DecisionRequest
from splendor.decision_probe import code_identity, digest, jsd, locked, object_digest, read, write
from splendor.mcts_policy import MCTSConfig
from splendor.native_policy import (ChanceWideningConfig, NativeBatchRunner,
                                    NativeChancePUCTSearchPolicy, NativePUCTSearchPolicy)
from splendor.opponent_pool import load_frozen_actor_critic_checkpoint
from splendor.replay import to_primitive
from splendor.search_inference import FrozenSearchInference, InferenceConfig
from splendor.selfplay_data import load_game

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "runs/entity_attention_256x4_online_p60k_forever_20261203/rounds/round-040/checkpoints/final.pt"
SHA = "210c02dbc9a3883f4189bbfa60aa45bb561ef059a6e7c95bd6ddcc089f2ad6a1"
SOURCE = ROOT / "runs/r41_iteration_20261215/bf16_s256n4/rounds/round-000"
OUTPUT = ROOT / "runs/r41_p3_20261217"
METHODS = {"native": None, "chance": None, "cpw025": .25, "cpw05": .5, "cpw1": 1.}
REFERENCES = ("native", "cpw05")
SEED = 20261217


def build_bank(source, count, sha):
    games = [g for g in read(source / "collection_index.json")["games"] if g["split"] == "validation"]
    rng = random.Random(SEED)
    rng.shuffle(games)
    # Balance game thirds, at most two distinct stages per game.
    stages = ("early", "middle", "late")
    quota = Counter(stages[i % 3] for i in range(count))
    bank = []
    for g in games:
        arrays, meta = load_game(Path(g["path"]))
        if (meta["checkpoint_sha256"] != sha or meta["split"] != "validation"
                or meta["game_id"] != g["game_id"] or meta["run_id"] != g["run_id"]):
            raise ValueError(f"unexpected source game {g['game_id']}")
        trace = meta["trace"]
        actions = trace["actions"]
        eligible = np.flatnonzero((arrays["policy_weight"] > 0) & (arrays["simulations"] == 1024))
        buckets = {s: [] for s in stages}
        for i in eligible.tolist():
            buckets[stages[3 * i // len(actions)]].append(i)
        taken = 0
        for stage in sorted(stages, key=quota.get, reverse=True):
            if not quota[stage] or not buckets[stage]:
                continue
            i = rng.choice(buckets[stage])
            req = replay_trace(dict(trace, actions=actions[:i]), require_terminal=False)
            if (not isinstance(req, DecisionRequest) or len(req.legal_actions) < 2
                    or len(req.legal_actions) != np.diff(arrays["candidate_offsets"])[i]
                    or to_primitive(req.legal_actions[actions[i]["candidate_index"]]) != actions[i]["action"]):
                raise ValueError(f"replay mismatch at {g['game_id']}/{i}")
            hidden = any(c.card is None for c in req.observation.opponent_public.reserved_cards)
            bank.append(dict(game=g["game_id"], index=i, stage=stage, blind=hidden,
                             phase=req.observation.phase.value, request=to_primitive(req)))
            quota[stage] -= 1
            taken += 1
            if len(bank) == count:
                rng.shuffle(bank)
                return bank
            if taken == 2:
                break
    raise ValueError(f"insufficient validation roots, missing {quota}")


def plan(smoke):
    for ref, methods in ((True, REFERENCES), (False, METHODS)):
        for method in methods:
            for noise in ((False,) if ref else (True, False)):
                name = "ref_" + method if ref else method + ("_noise" if noise else "_clean")
                yield name, dict(method=method, k=METHODS[method], noise=noise,
                                 roots=(3 if ref else 6) if smoke else (200 if ref else 1000),
                                 repeats=2 if smoke else (4 if ref else 8),
                                 budget=(16 if ref else 8) if smoke else (4096 if ref else 1024),
                                 seed=(66000000 if ref else 66100000))


def run_batch(model, evaluator, runner, requests, spec, repeat):
    native = spec["method"] == "native"
    config = MCTSConfig(simulations=spec["budget"], determinizations=4 if native else 1,
                        seed=spec["seed"] + repeat, c_puct=1., fpu_reduction=.3,
                        dirichlet_alpha=.3, root_noise_fraction=.25 if spec["noise"] else 0.)
    if native:
        policy = NativePUCTSearchPolicy(model, evaluator=evaluator, config=config)
    else:
        widening = ChanceWideningConfig(k=spec["k"], alpha=.5) if spec["k"] else None
        policy = NativeChancePUCTSearchPolicy(model, evaluator=evaluator, config=config,
                                              chance_widening=widening)
    start = time.perf_counter()
    jobs = [policy.start_job(r, add_root_noise=spec["noise"], temperature=0.,
                             sampling_seed=config.seed + 1000000) for r in requests]
    while pending := [j for j in jobs if not j.done]:
        if runner.run(pending) <= 0:
            raise RuntimeError("search made no progress")
    rows = []
    for job in jobs:
        result = job.result
        n = config.simulations
        if sum(result.root_visit_counts) != n or result.transition_cap_hits:
            raise ValueError("incomplete search or transition cap hit")
        stats = job.core.stats()
        rows.append(dict(policy=result.policy_target, top=result.chosen_candidate_index,
                         prior_top=int(np.argmax(result.root_network_prior)),
                         q=sum(map(sum, result.per_world_root_value_sums)) / n,
                         depth=stats["tree_depth_sum"] / n, terminal=stats["terminal_hits"] / n))
    return dict(config=asdict(config), seconds=time.perf_counter() - start, rows=rows)


def metrics(rows, refs):
    policies = np.array([r["policy"] for r in rows])
    pairs = list(combinations(range(len(rows)), 2))
    entropy = [-np.sum(p[p > 0] * np.log(p[p > 0])) for p in policies]
    out = dict(js=np.mean([jsd(policies[i], policies[j]) for i, j in pairs]),
               agreement=np.mean([rows[i]["top"] == rows[j]["top"] for i, j in pairs]),
               q_std=np.std([r["q"] for r in rows]), entropy=np.mean(entropy),
               change=np.mean([r["top"] != r["prior_top"] for r in rows]),
               depth=np.mean([r["depth"] for r in rows]), terminal=np.mean([r["terminal"] for r in rows]))
    for key, ref in refs.items():
        out["js_to_" + key] = np.mean([jsd(p, ref) for p in policies])
    return out


def summarize(raw, specs, bank):
    refs = {}
    table = {}
    for name, spec in specs.items():
        runs = [read(raw / name / f"{i}.json") for i in range(spec["repeats"])]
        grouped = list(zip(*(run["rows"] for run in runs), strict=True))
        if len(grouped) != spec["roots"]:
            raise ValueError(f"incomplete {name}")
        if name.startswith("ref_"):
            refs[spec["method"]] = [np.mean([r["policy"] for r in rows], axis=0) for rows in grouped]
            continue
        values = [metrics(rows, {k: v[i] for k, v in refs.items() if i < len(v)})
                  for i, rows in enumerate(grouped)]
        summary = {k: float(np.mean([v[k] for v in values if k in v])) for k in values[0]}
        summary["sims_per_second"] = spec["budget"] * len(grouped) * len(runs) / sum(r["seconds"] for r in runs)
        summary["reference_js"] = sum(summary["js_to_" + k] for k in REFERENCES) / len(REFERENCES)
        table[name] = summary
    ranked = sorted(list(METHODS)[1:], key=lambda m: table[m + "_clean"]["reference_js"])
    return dict(roots=len(bank), stages=dict(Counter(r["stage"] for r in bank)),
                blind_roots=sum(r["blind"] for r in bank), table=table, candidates=ranked[:2])


def probe(output, smoke):
    specs = dict(plan(smoke))
    raw = output / "raw"
    buckets = (16, 32, 48, 64)
    inference = InferenceConfig(mode="eager" if smoke else "compiled", candidate_buckets=buckets,
                                compile_mode=None if smoke else "native-cudagraph",
                                batch_buckets=() if smoke else (64, 128, 256),
                                compile_failure_policy="fail_fast")
    manifest = output / "manifest.json"
    identity = dict(sha=SHA, index=digest(SOURCE / "collection_index.json"), seed=SEED,
                    code=code_identity(), script=digest(Path(__file__)), specs=specs,
                    inference=inference.to_dict(), torch=str(torch.__version__))
    path = output / "bank.json"
    if manifest.exists():
        old = read(manifest)
        if old["identity"] != json.loads(json.dumps(identity)) or digest(path) != old["bank_sha"]:
            raise ValueError("P3 inputs changed, use a new output")
        bank = read(path)
    else:
        if raw.exists():
            raise ValueError("raw results without manifest")
        print("Reconstructing B validation roots", flush=True)
        bank = build_bank(SOURCE, specs["native_clean"]["roots"], SHA)
        write(path, bank)
        write(manifest, dict(identity=identity, bank_sha=digest(path)))
    requests = [decode_request(r["request"]) for r in bank]
    runner = None
    for name, spec in specs.items():
        size = 64 if name.startswith("ref_") else 256
        for repeat in range(spec["repeats"]):
            dest = raw / name / f"{repeat}.json"
            if dest.exists():
                continue
            if runner is None:
                model = load_frozen_actor_critic_checkpoint(CHECKPOINT, device="cuda")
                evaluator = FrozenSearchInference(model, device="cuda", config=inference)
                runner = NativeBatchRunner(evaluator, NativePUCTSearchPolicy(model, evaluator=evaluator).catalog,
                                           capacity=256, buckets=buckets)
                print("Warmup seconds", runner.warmup(), flush=True)
            chunks = []
            for start in range(0, spec["roots"], size):
                chunk = requests[start:min(start + size, spec["roots"])]
                chunks.append(run_batch(model, evaluator, runner, chunk, spec, repeat))
            seconds = sum(c["seconds"] for c in chunks)
            write(dest, dict(config=chunks[0]["config"], seconds=seconds,
                             rows=[r for c in chunks for r in c["rows"]]))
            print(name, repeat + 1, "/", spec["repeats"], round(seconds, 1), "s", flush=True)
    summary = summarize(raw, specs, bank)
    write(output / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    return summary["candidates"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("probe", "arena"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--candidates", nargs="+", choices=list(METHODS)[1:])
    parser.add_argument("--budget", type=int, choices=(1024, 3072), default=1024)
    parser.add_argument("--smoke", action="store_true", help="tiny isolated probe, no strength games")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    if args.smoke:
        if args.stage != "probe":
            parser.error("--smoke requires probe")
        output = output / "smoke"
    if args.stage == "probe" and (args.candidates or args.budget != 1024):
        parser.error("--candidates and --budget are arena options")
    if args.candidates and len(set(args.candidates)) != len(args.candidates):
        parser.error("duplicate candidates")
    if args.dry_run and args.stage == "probe":
        print(json.dumps(dict(plan(args.smoke)), indent=2))
        return
    if not args.dry_run and digest(CHECKPOINT) != SHA:
        raise ValueError("unexpected R41 checkpoint")
    if args.stage == "arena":
        from r41_p3_arena import arena
        candidates = args.candidates
        if not candidates:
            manifest = read(output / "manifest.json")
            if manifest["identity"]["sha"] != SHA or manifest["identity"]["specs"] != dict(plan(False)):
                raise ValueError("incompatible probe")
            candidates = read(output / "summary.json")["candidates"]
            if args.budget == 3072:
                candidates = candidates[:1]
        if args.dry_run:
            arena(CHECKPOINT, output, candidates, args.budget, 1000, True)
            return
    with locked(output):
        with (output / "commands.jsonl").open("a") as log:
            print(json.dumps(dict(argv=sys.argv, timestamp=time.time(), sha=SHA, code=code_identity(),
                                  script=digest(Path(__file__)))), file=log)
        if args.stage == "probe":
            probe(output, args.smoke)
        else:
            print("Arena candidates", candidates, flush=True)
            arena(CHECKPOINT, output, candidates, args.budget, 1000, False)


if __name__ == "__main__":
    main()
