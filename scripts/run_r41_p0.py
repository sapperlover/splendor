#!/usr/bin/env python3
"""Local P0 launcher for the R41 iteration: prepare, initial, train, and joint."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUTS = Path("runtime/r41_iteration_probe_20261215/online_inputs")
DEFAULT_OUTPUT = Path("runs/r41_iteration_20261215")
PREPARE_TOOL = ROOT / "scripts/prepare_r41_iteration_20261215.py"
EVALUATION_TOOL = ROOT / "scripts/run_recorded_evaluation.py"
LOG_NAME = "r41_p0_commands.jsonl"
ARMS = {
    "A": "fp32_s256n4",
    "B": "bf16_s256n4",
    "C": "bf16_s768n4",
}
INITIAL_PANELS = ("initial_greedy", "initial_search")
INPUT_FILES = (
    "config.json", "history.jsonl",
    *(f"{panel}.json" for panel in INITIAL_PANELS),
    *(f"{arm}.json" for arm in ARMS.values()),
)
JOINT_ROUND = "round-005"


def _resolve(path: Path) -> Path:
    path = path.expanduser()
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def _environment() -> dict[str, str]:
    environment = os.environ.copy()
    src = str(ROOT / "src")
    existing = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = src if not existing else f"{src}{os.pathsep}{existing}"
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        environment.setdefault(name, "1")
    environment.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "4")
    environment.setdefault("TORCHINDUCTOR_CACHE_DIR", str(ROOT / "runtime/torchinductor_cache"))
    return environment


def _git_identity() -> dict[str, str]:
    def git(*args: str) -> str:
        result = subprocess.run(
            ["git", *args], cwd=ROOT, check=True, capture_output=True, text=True
        )
        return result.stdout

    return {
        "git_head": git("rev-parse", "HEAD").strip(),
        "git_status": git("status", "--short").strip(),
    }


def _evaluation_command(config: Path, output: Path) -> list[str]:
    command = [sys.executable, str(EVALUATION_TOOL), "--config", str(config),
               "--output", str(output), "--summary-every", "200", "--progress-every", "100"]
    if output.exists() or Path(f"{output}.games").exists():
        command.append("--resume")
    return command


def _prepare_commands(inputs: Path, check: bool) -> list[list[str]]:
    commands = []
    if not inputs.exists():
        commands.append([sys.executable, str(PREPARE_TOOL), "online", "--output", str(inputs)])
    else:
        missing = [name for name in INPUT_FILES if not (inputs / name).is_file()]
        if missing:
            raise ValueError(f"prepared inputs are incomplete: {inputs} (missing: {', '.join(missing)})")
    if check:
        for arm in ARMS.values():
            commands.append([sys.executable, "-m", "splendor.random_budget_iteration",
                             "--config", str(inputs / f"{arm}.json"), "--check"])
    return commands


def _initial_commands(inputs: Path, output: Path) -> list[list[str]]:
    return [_evaluation_command(inputs / f"{panel}.json", output / "initial" / f"{panel}.json")
            for panel in INITIAL_PANELS]


def _train_commands(inputs: Path, output: Path, arm: str, rounds: int) -> list[list[str]]:
    name = ARMS[arm]
    return [[sys.executable, "-m", "splendor.random_budget_iteration",
             "--config", str(inputs / f"{name}.json"), "--output", str(output / name),
             "--rounds", str(rounds)]]


def _joint_commands(output: Path) -> list[list[str]]:
    folder = output / "joint"
    config = folder / "joint.json"
    incumbent = output / ARMS["A"] / "rounds" / JOINT_ROUND / "checkpoints/final.pt"
    challenger = output / ARMS["C"] / "rounds" / JOINT_ROUND / "checkpoints/final.pt"
    commands = []
    if not config.is_file():
        if folder.exists():
            raise ValueError(f"joint directory exists without joint.json: {folder}")
        commands.append([sys.executable, str(PREPARE_TOOL), "arena", "--joint-only",
                         "--incumbent", str(incumbent), "--challenger", str(challenger),
                         "--output", str(folder)])
    commands.append(_evaluation_command(config, folder / "results/joint.json"))
    return commands


def _append_invocation_log(output: Path, record: dict[str, object]) -> None:
    output.mkdir(parents=True, exist_ok=True)
    with (output / LOG_NAME).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _execute(
    commands: list[list[str]],
    *,
    stage: str,
    arm: str | None,
    rounds: int,
    inputs: Path,
    output: Path,
) -> int:
    started = time.monotonic()
    git = _git_identity()
    environment = _environment()
    executed: list[dict[str, object]] = []
    returncode = 0
    try:
        for command in commands:
            print(shlex.join(command), flush=True)
            entry: dict[str, object] = {"command": command, "returncode": None}
            executed.append(entry)
            completed = subprocess.run(
                command, cwd=ROOT, env=environment, check=False
            )
            entry["returncode"] = completed.returncode
            if completed.returncode != 0:
                returncode = completed.returncode
                break
    finally:
        _append_invocation_log(
            output,
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "wall_seconds": time.monotonic() - started,
                "stage": stage,
                "arm": arm if stage == "train" else None,
                "rounds": rounds if stage == "train" else None,
                "inputs": str(inputs),
                "output": str(output),
                "cwd": str(ROOT),
                **git,
                "commands": executed,
            },
        )
    return returncode


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=DEFAULT_INPUTS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--stage", choices=("prepare", "initial", "train", "joint"), required=True
    )
    parser.add_argument("--arm", choices=tuple(ARMS))
    parser.add_argument(
        "--rounds", type=int, default=1, help="cumulative completed rounds (train)"
    )
    parser.add_argument(
        "--check", action="store_true", help="validate prepared inputs (prepare only)"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print commands without writing files or running them",
    )
    args = parser.parse_args(argv)

    if args.rounds <= 0:
        parser.error("--rounds must be positive")
    if args.stage == "train" and args.arm is None:
        parser.error("--arm is required for --stage train")
    if args.stage != "train" and args.arm is not None:
        parser.error("--arm only applies to --stage train")
    if args.stage != "prepare" and args.check:
        parser.error("--check only applies to --stage prepare")

    inputs = _resolve(args.inputs)
    output = _resolve(args.output)
    if args.stage == "prepare":
        commands = _prepare_commands(inputs, args.check)
    elif args.stage == "initial":
        commands = _initial_commands(inputs, output)
    elif args.stage == "train":
        commands = _train_commands(inputs, output, args.arm, args.rounds)
    else:
        commands = _joint_commands(output)

    if args.dry_run:
        for command in commands:
            print(shlex.join(command), flush=True)
        return 0
    return _execute(
        commands,
        stage=args.stage,
        arm=args.arm,
        rounds=args.rounds,
        inputs=inputs,
        output=output,
    )


if __name__ == "__main__":
    raise SystemExit(main())
