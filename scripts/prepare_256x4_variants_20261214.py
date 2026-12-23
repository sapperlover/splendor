"""Generate controlled 256x4 offline variants and matched R42 online forks."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from splendor.actor_critic import model_config_from_dict
from splendor.alphazero_recording import read_json, sha256, write_json
from splendor.attention_variants import dual_config, fork_checkpoint
from splendor.offline_outcome import OutcomeOfflineConfig
from splendor.random_budget_iteration import Config

ROOT = Path(__file__).resolve().parents[1]
BASE = read_json(ROOT / "configs/entity_attention_v1/model_relations_256x4.json")
COLOR = BASE | {"color_tokens": True, "architecture": "entity_attention_v2"}
MODELS = {
    "relations": BASE,
    "dual": dual_config(BASE),
    "color_market": COLOR,
    "structured": COLOR | {"structured_policy": "contextual"},
    "color_v2": COLOR | {"color_v2": True},
    "color_v3": COLOR | {"color_v2": True, "color_v3": True},
    "structured_color_v2": COLOR | {"color_v2": True, "structured_policy": "contextual"},
    "value_token": COLOR | {"value_readout": "value_token"},
    "combined": {
        "architecture": "entity_attention_dual_v1",
        "policy_branch": COLOR | {"color_v2": True, "structured_policy": "contextual"},
        "value_branch": COLOR | {"color_v2": True, "value_readout": "value_token"},
    },
}


def online_config(directory, destination, arm):
    # Reuse the frozen R41 provenance, snapshot checks and R42 seed schedule.
    from run_256x4_online_r42_lambda06_20261207 import prepare_inputs
    raw = prepare_inputs(directory, destination)
    run_id = f"entity_attention_256x4_r42_{arm}_20261214"
    initial = raw["initial_checkpoint"]
    path = Path(initial["path"])
    if sha256(path) != initial["sha256"]:
        raise ValueError("R41 checkpoint changed")
    if arm == "dual":
        converted = fork_checkpoint(path, directory / "dual.pt", dual=True)
        raw["initial_checkpoint"] = dict(converted, path=str(destination / "dual.pt"))
    raw.update(run_id=run_id, outcome_lambda=0.8, training_workers=4)
    for name in ("greedy_evaluation", "search_evaluation"):
        raw[name + "_every_rounds"] = 1
        panel = raw[name]
        panel.update(pairs=2000, seed_start=64100000, policy_seed_base=64120000, bootstrap_seed=64140000)
        panel["execution"]["total_active_games"] = 4000
        panel["policy_a"]["name"] = run_id
        for side in ("policy_a", "policy_b"):
            if name == "search_evaluation":
                panel[side]["search_config"].update(simulations=128, determinizations=1,
                    fpu_reduction=0.3, c_puct=1.0, seed=64150000, root_noise_fraction=0.0)
    Config.from_dict(raw)
    return raw


def offline_config(path, arm):
    raw = read_json(path)
    if raw["outcome_objective"] != "scalar_lambda" or raw["outcome_lambda_source"] != "archive_search":
        raise ValueError("expected an archived scalar lambda recipe with an existing pool")
    raw.update(model_config=MODELS[arm], training_workers=4)
    OutcomeOfflineConfig.from_dict(raw)
    return raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    sub.add_parser("models", help="show and validate all presets without reading any experiment")
    fork = sub.add_parser("fork", help="convert a shared scalar training checkpoint")
    fork.add_argument("--source", type=Path, required=True)
    fork.add_argument("--dual", action="store_true")
    fork.add_argument("--structured", action="store_true")
    fork.add_argument("--output", type=Path, required=True)
    for mode in ("online", "offline"):
        cmd = sub.add_parser(mode)
        cmd.add_argument("--arm", choices=("relations", "dual") if mode == "online" else MODELS, required=True)
        cmd.add_argument("--output", type=Path, required=True, help="new input directory")
        if mode == "offline":
            cmd.add_argument("--base-config", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "models":
        for model in MODELS.values():
            model_config_from_dict(model)
        print(json.dumps(MODELS, indent=2))
    elif args.mode == "fork":
        print(json.dumps(fork_checkpoint(args.source, args.output, dual=args.dual, structured=args.structured)))
    else:
        dest = args.output.resolve()
        if dest.exists():
            parser.error(f"already prepared, use the existing inputs or a new directory: {dest}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=dest.parent) as tmp:
            directory = Path(tmp)
            raw = (online_config(directory, dest, args.arm) if args.mode == "online"
                   else offline_config(args.base_config, args.arm))
            write_json(directory / "config.json", raw)
            directory.rename(dest)
        print(dest / "config.json")


if __name__ == "__main__":
    main()
