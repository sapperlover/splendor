"""Prepare R41 collection controls or a fixed-policy / fixed-value tournament. Never run games."""
import argparse
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from prepare_256x4_variants_20261214 import online_config
from splendor.actor_critic import MODEL_WEIGHTS_FORMAT_VERSION
from splendor.alphazero_checkpoint import load_alphazero_checkpoint
from splendor.alphazero_recording import read_json, sha256, write_json
from splendor.entity_attention import EntityAttentionPolicyValue, EntityAttentionPolicyValueConfig
from splendor.evaluation import FixedEvaluationConfig
from splendor.features import FEATURE_SCHEMA_VERSION
from splendor.opponent_pool import load_frozen_actor_critic_checkpoint
from splendor.random_budget_iteration import Config, collection_request
from splendor.replay import RULESET_ID
from splendor.selfplay_fast import FastSelfPlayConfig


ROOT = Path(__file__).resolve().parents[1]
ARMS = {
    "fp32_s256n4": ("float32", 1024),
    "bf16_s256n4": ("bfloat16", 1024),
    "bf16_s768n4": ("bfloat16", 3072),
}


def prepare_online(directory, dest):
    base = online_config(directory, dest, "relations")
    for mode in ("greedy", "search"):
        panel = deepcopy(base[mode + "_evaluation"])
        panel["policy_a"].update(name="R41_initial", checkpoint=base["initial_checkpoint"]["path"])
        FixedEvaluationConfig.from_dict(panel)
        write_json(directory / f"initial_{mode}.json", panel)
    for arm, (precision, total) in ARMS.items():
        raw = deepcopy(base)
        raw["run_id"] = f"r41_{arm}_20261215"
        raw["selfplay"]["execution"]["precision"] = precision
        raw["selfplay"]["search_config"].update(simulations=total, determinizations=4)
        for panel in ("greedy_evaluation", "search_evaluation"):
            raw[panel]["policy_a"]["name"] = raw["run_id"]
            FixedEvaluationConfig.from_dict(raw[panel])
        config = Config.from_dict(raw)
        FastSelfPlayConfig.from_dict(collection_request(config, config.initial_checkpoint, 0))
        write_json(directory / f"{arm}.json", raw)
    # The source helper also writes the intermediate lambda=0.6 recipe.
    # Replace it with an index so it cannot be selected as an experimental arm.
    write_json(directory / "config.json", {"arms": list(ARMS), "generator": sha256(Path(__file__))})


def compose(output, policy, value):
    model = EntityAttentionPolicyValue(EntityAttentionPolicyValueConfig(
        policy_branch=policy.model_config, value_branch=value.model_config))
    model.policy_model.load_state_dict(policy.model_state_dict)
    model.value_model.load_state_dict(value.model_state_dict)
    torch.save({
        "checkpoint_schema": "splendor-frozen-actor-critic-v1",
        "format_version": MODEL_WEIGHTS_FORMAT_VERSION,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "config": asdict(model.config), "state_dict": model.state_dict(),
        "metadata": {"rules_version": RULESET_ID},
    }, output)
    load_frozen_actor_critic_checkpoint(output)


def prepare_arena(directory, dest, incumbent, challenger, *, joint_only=False):
    old, new = load_alphazero_checkpoint(incumbent), load_alphazero_checkpoint(challenger)
    if old.model_config != new.model_config or old.model_config["architecture"] != "entity_attention_v1":
        raise ValueError("expected matching v1 checkpoints")
    if old.model_sha256 == new.model_sha256:
        raise ValueError("the two checkpoints have identical model weights")
    panels = {"joint": challenger}
    if not joint_only:
        compose(directory / "new_p.pt", new, old)
        compose(directory / "new_v.pt", old, new)
        for side in ("p", "v"):
            panels[f"new_{side}"] = panels[f"confirm_{side}"] = dest / f"new_{side}.pt"
    template = read_json(ROOT / "configs/entity_attention_v1/evaluation_online_search_a_fpu_r37.json")
    for name, path in panels.items():
        panel = deepcopy(template)
        seed = 65200000 if name.startswith("new_") else 65300000
        panel.update(pairs=2000, seed_start=seed, policy_seed_base=seed + 20000,
                     bootstrap_seed=seed + 40000)
        panel["execution"]["total_active_games"] = 4000
        for key, label, file in (("policy_a", name, path), ("policy_b", "incumbent", incumbent)):
            panel[key].update(name=label, checkpoint=str(file))
            panel[key]["search_config"].update(seed=seed + 50000, simulations=128,
                determinizations=1, c_puct=1.0, fpu_reduction=0.3, root_noise_fraction=0.0)
        FixedEvaluationConfig.from_dict(panel)
        write_json(directory / f"{name}.json", panel)
    write_json(directory / "sources.json", {
        str(file): sha256(file) for file in (incumbent, challenger, Path(__file__))})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    for mode in ("online", "arena"):
        command = commands.add_parser(mode)
        command.add_argument("--output", type=Path, required=True)
        if mode == "arena":
            command.add_argument("--joint-only", action="store_true")
            command.add_argument("--incumbent", type=Path, required=True)
            command.add_argument("--challenger", type=Path, required=True)
    args = parser.parse_args()
    dest = args.output.resolve()
    if dest.exists():
        parser.error(f"reuse existing inputs or choose a new directory: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        directory = Path(tmp)
        if args.mode == "online":
            prepare_online(directory, dest)
        else:
            prepare_arena(directory, dest, args.incumbent.resolve(), args.challenger.resolve(),
                          joint_only=args.joint_only)
        directory.rename(dest)
    print(dest)


if __name__ == "__main__":
    main()
