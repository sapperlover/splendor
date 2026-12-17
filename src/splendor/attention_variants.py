"""Fork scalar attention checkpoints and export independent holdout selections."""
from __future__ import annotations

import copy
from dataclasses import asdict, replace
from pathlib import Path

import torch

from .actor_critic import MODEL_WEIGHTS_FORMAT_VERSION, build_actor_critic
from .alphazero_checkpoint import load_alphazero_checkpoint, model_state_sha256, save_alphazero_checkpoint
from .alphazero_recording import sha256, write_json
from .alphazero_train import AlphazeroLearner, LearnerConfig
from .replay import RULESET_ID
from .rng import DeterministicRng


def dual_config(shared: dict) -> dict:
    value = dict(shared)
    if "structured_policy" in value:
        value["structured_policy"] = False
    return dict(architecture="entity_attention_dual_v1", policy_branch=dict(shared), value_branch=value)


def fork_checkpoint(source: Path, destination: Path, *, dual: bool, structured: bool = False):
    """Preserve the source function and split AdamW moments by original parameter name."""
    if destination.exists():
        raise FileExistsError(destination)
    if not dual and not structured:
        raise ValueError("choose a dual network or a structured policy")
    old = load_alphazero_checkpoint(source)
    if old.model_config.get("architecture") not in ("entity_attention_v1", "entity_attention_v2"):
        raise ValueError("fork requires a shared scalar entity attention checkpoint")
    if old.model_sha256 != model_state_sha256(old.model_state_dict):
        raise ValueError("source model digest mismatch")
    shared = dict(old.model_config)
    if structured:
        if not shared.get("color_tokens") or shared.get("structured_policy"):
            raise ValueError("structured warm start requires existing color tokens and no structured head")
        shared.update(architecture="entity_attention_v2", structured_policy="contextual")
    config = dual_config(shared) if dual else shared
    # Always operate on CPU, even for an original CUDA run. Do not initialize a
    # CUDA optimizer or capture the conversion machine's RNG in the new fork.
    learner_config = LearnerConfig.from_dict(old.learner_config)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(0)
        base = old.build_model()
        learner = AlphazeroLearner(build_actor_critic(config), replace(learner_config, device="cpu"),
                                   sampling_rng=DeterministicRng.restore(old.sampling_rng_state))
    source_groups = old.optimizer_state_dict["param_groups"]
    if len(source_groups) != 1:
        raise ValueError("expected one source AdamW parameter group")
    group = source_groups[0]
    old_ids = dict(zip(dict(base.named_parameters()), group["params"], strict=True))
    for target in learner.optimizer.param_groups:
        target.update({k: v for k, v in group.items() if k != "params"})
    weights = learner.model.state_dict()
    for name in weights:
        key = name.split(".", 1)[1] if dual else name
        if structured and key.startswith("structured_policy."):
            continue
        weights[name] = old.model_state_dict[key]
    learner.model.load_state_dict(weights, strict=True)
    moments = old.optimizer_state_dict["state"]
    for name, parameter in learner.model.named_parameters():
        key = name.split(".", 1)[1] if dual else name
        if key in old_ids and old_ids[key] in moments:
            learner.optimizer.state[parameter] = copy.deepcopy(moments[old_ids[key]])
    parent = dict(path=str(source.resolve()), sha256=sha256(source))
    save_alphazero_checkpoint(
        destination, model=learner.model, optimizer=learner.optimizer,
        learner_config=old.learner_config, round_index=old.round_index,
        round_train_step=old.round_train_step, total_train_step=old.total_train_step,
        round_steps_target=old.round_steps_target, parent_checkpoint=parent,
        replay_identity=old.replay_identity, sampling_rng_state=old.sampling_rng_state,
        rng_source=old, metadata=dict(dual=dual, structured=structured, fork_seed=0))
    return dict(path=str(destination.resolve()), sha256=sha256(destination))


def export_dual_selection(output: Path, selection: dict) -> dict:
    """Use only the complete, identity-checked validation rows of select_checkpoint."""
    rows = selection["candidates"]
    selected = {}
    for branch, metric in (("policy", "policy_kl"), ("value", "value_loss")):
        row = min(rows, key=lambda x: (x["metrics"][metric], x["step"]))
        selected[branch] = dict(step=row["step"], metric=metric, score=row["metrics"][metric],
                                checkpoint_sha256=row["checkpoint_sha256"])
    report = export_dual_weights(output / "checkpoints", selected, output / "checkpoints/best_dual.pt")
    write_json(output / "selection_dual.json", report)
    return report


def export_dual_weights(checkpoints: Path, selected: dict, path: Path) -> dict:
    """Combine two explicitly selected branches into a frozen inference checkpoint."""
    state = {}
    for branch in ("policy", "value"):
        row = selected[branch]
        source = checkpoints / (f"step-{row['step']:09d}.pt" if row["step"] else "initial.pt")
        if sha256(source) != row["checkpoint_sha256"]:
            raise ValueError("selected branch checkpoint changed")
        saved = load_alphazero_checkpoint(source)
        if saved.model_config["architecture"] != "entity_attention_dual_v1":
            raise ValueError("independent selection requires a dual network")
        if branch == "policy":
            model = saved.build_model()
        elif saved.model_config != asdict(model.config):
            raise ValueError("selected branch architectures differ")
        state.update({k: v for k, v in saved.model_state_dict.items() if k.startswith(branch + "_model.")})
    model.load_state_dict(state, strict=True)
    # Different steps have no single consistent optimizer/RNG history.
    tmp = path.with_suffix(".tmp")
    torch.save(dict(checkpoint_schema="splendor-frozen-actor-critic-v1",
                    format_version=MODEL_WEIGHTS_FORMAT_VERSION,
                    feature_schema_version=model.config.feature_schema_version,
                    config=asdict(model.config), state_dict=state,
                    metadata=dict(rules_version=RULESET_ID, branches=selected)), tmp)
    tmp.replace(path)
    return dict(branches=selected, checkpoint=str(path.resolve()), checkpoint_sha256=sha256(path))
