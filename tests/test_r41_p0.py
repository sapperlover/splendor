from __future__ import annotations

import json
from pathlib import Path
import shlex
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def p0(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import run_r41_p0

    return run_r41_p0


def dry_run_commands(p0, capsys, argv):
    assert p0.main([*argv, "--dry-run"]) == 0
    return [
        shlex.split(line)
        for line in capsys.readouterr().out.splitlines()
        if line.strip()
    ]


def test_prepare_dry_run_generates_or_reuses_with_checks(tmp_path, capsys, monkeypatch, p0):
    monkeypatch.setattr(
        subprocess, "run", lambda *args, **kwargs: pytest.fail("dry-run ran a command")
    )
    inputs = tmp_path / "inputs"
    output = tmp_path / "out"
    commands = dry_run_commands(
        p0,
        capsys,
        [
            "--stage",
            "prepare",
            "--inputs",
            str(inputs),
            "--output",
            str(output),
            "--check",
        ],
    )
    assert not inputs.exists() and not output.exists()
    assert len(commands) == 4
    assert commands[0] == [
        sys.executable,
        str(ROOT / "scripts/prepare_r41_iteration_20261215.py"),
        "online",
        "--output",
        str(inputs),
    ]
    assert [command[command.index("--config") + 1] for command in commands[1:]] == [
        str(inputs / f"{name}.json") for name in p0.ARMS.values()
    ]
    assert all(command[-1] == "--check" for command in commands[1:])

    inputs.mkdir()
    for name in p0.INPUT_FILES:
        (inputs / name).write_text("{}", encoding="utf-8")
    assert (
        dry_run_commands(
            p0,
            capsys,
            ["--stage", "prepare", "--inputs", str(inputs), "--output", str(output)],
        )
        == []
    )
    checks = dry_run_commands(
        p0,
        capsys,
        [
            "--stage",
            "prepare",
            "--inputs",
            str(inputs),
            "--output",
            str(output),
            "--check",
        ],
    )
    assert len(checks) == 3
    assert all(command[1:4] == ["-m", "splendor.random_budget_iteration", "--config"] for command in checks)
    assert not output.exists()

    partial = tmp_path / "partial"
    partial.mkdir()
    with pytest.raises(ValueError, match="incomplete"):
        p0.main(["--stage", "prepare", "--inputs", str(partial), "--dry-run"])


def test_initial_dry_run_uses_distinct_outputs_and_resumes_crashed_store(
    tmp_path, capsys, p0
):
    inputs = tmp_path / "inputs"
    output = tmp_path / "out"
    initial = output / "initial"
    (initial / "initial_greedy.json.games").mkdir(parents=True)

    commands = dry_run_commands(
        p0,
        capsys,
        ["--stage", "initial", "--inputs", str(inputs), "--output", str(output)],
    )
    assert len(commands) == 2
    greedy, search = commands
    assert greedy[1] == str(ROOT / "scripts/run_recorded_evaluation.py")
    assert greedy[greedy.index("--config") + 1] == str(inputs / "initial_greedy.json")
    assert greedy[greedy.index("--output") + 1] == str(
        initial / "initial_greedy.json"
    )
    assert greedy[greedy.index("--summary-every") + 1] == "200"
    assert greedy[greedy.index("--progress-every") + 1] == "100"
    assert greedy[-1] == "--resume"
    assert search[search.index("--config") + 1] == str(inputs / "initial_search.json")
    assert search[search.index("--output") + 1] == str(
        initial / "initial_search.json"
    )
    assert "--resume" not in search
    assert not (initial / "initial_greedy.json").exists()
    assert not (initial / "initial_search.json").exists()


@pytest.mark.parametrize(
    ("arm", "name"),
    (
        ("A", "fp32_s256n4"),
        ("B", "bf16_s256n4"),
        ("C", "bf16_s768n4"),
    ),
)
def test_train_dry_run_maps_arms_and_uses_cumulative_rounds(
    tmp_path, capsys, p0, arm, name
):
    inputs = tmp_path / "inputs"
    output = tmp_path / "out"
    commands = dry_run_commands(
        p0,
        capsys,
        [
            "--stage",
            "train",
            "--arm",
            arm,
            "--rounds",
            "6",
            "--inputs",
            str(inputs),
            "--output",
            str(output),
        ],
    )
    assert commands == [
        [
            sys.executable,
            "-m",
            "splendor.random_budget_iteration",
            "--config",
            str(inputs / f"{name}.json"),
            "--output",
            str(output / name),
            "--rounds",
            "6",
        ]
    ]


def test_actual_run_records_commands_git_and_environment(
    tmp_path, monkeypatch, p0
):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    (inputs / "fp32_s256n4.json").write_text("{}", encoding="utf-8")
    output = tmp_path / "out"
    monkeypatch.setattr(
        p0,
        "_git_identity",
        lambda: {"git_head": "abc123", "git_status": " M scripts/run_r41_p0.py"},
    )
    for name in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "TORCHINDUCTOR_COMPILE_THREADS",
        "TORCHINDUCTOR_CACHE_DIR",
    ):
        monkeypatch.delenv(name, raising=False)
    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert (
        p0.main(
            [
                "--stage",
                "train",
                "--arm",
                "A",
                "--rounds",
                "6",
                "--inputs",
                str(inputs),
                "--output",
                str(output),
            ]
        )
        == 0
    )
    assert len(calls) == 1
    command, kwargs = calls[0]
    assert command == [
        sys.executable,
        "-m",
        "splendor.random_budget_iteration",
        "--config",
        str(inputs / "fp32_s256n4.json"),
        "--output",
        str(output / "fp32_s256n4"),
        "--rounds",
        "6",
    ]
    assert kwargs["cwd"] == p0.ROOT
    assert kwargs["env"]["PYTHONPATH"].startswith(str(ROOT / "src"))
    assert kwargs["env"]["OMP_NUM_THREADS"] == "1"
    assert kwargs["env"]["TORCHINDUCTOR_COMPILE_THREADS"] == "4"
    assert kwargs["env"]["TORCHINDUCTOR_CACHE_DIR"] == str(
        ROOT / "runtime/torchinductor_cache"
    )
    record = json.loads(
        (output / "r41_p0_commands.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )
    assert record["stage"] == "train" and record["arm"] == "A"
    assert record["rounds"] == 6
    assert record["git_head"] == "abc123"
    assert record["git_status"] == " M scripts/run_r41_p0.py"
    assert record["commands"] == [{"command": command, "returncode": 0}]


def test_joint_only_runs_round6_c_vs_a_joint_in_its_own_directory(
    tmp_path, capsys, p0
):
    output = tmp_path / "out"
    commands = dry_run_commands(
        p0, capsys, ["--stage", "joint", "--output", str(output)]
    )
    assert len(commands) == 2
    arena, evaluation = commands
    assert arena[1:] == [
        str(ROOT / "scripts/prepare_r41_iteration_20261215.py"),
        "arena",
        "--joint-only",
        "--incumbent",
        str(
            output
            / "fp32_s256n4"
            / "rounds"
            / "round-005"
            / "checkpoints"
            / "final.pt"
        ),
        "--challenger",
        str(
            output
            / "bf16_s768n4"
            / "rounds"
            / "round-005"
            / "checkpoints"
            / "final.pt"
        ),
        "--output",
        str(output / "joint"),
    ]
    assert evaluation[1] == str(ROOT / "scripts/run_recorded_evaluation.py")
    assert evaluation[evaluation.index("--config") + 1] == str(
        output / "joint" / "joint.json"
    )
    assert evaluation[evaluation.index("--output") + 1] == str(
        output / "joint" / "results" / "joint.json"
    )
    assert "--resume" not in evaluation
    for command in commands:
        line = " ".join(command)
        assert not any(
            panel in line for panel in ("new_p", "new_v", "confirm_p", "confirm_v")
        )

    joint_dir = output / "joint"
    joint_dir.mkdir(parents=True)
    (joint_dir / "joint.json").write_text("{}", encoding="utf-8")
    (joint_dir / "results" / "joint.json.games").mkdir(parents=True)
    resumed = dry_run_commands(
        p0, capsys, ["--stage", "joint", "--output", str(output)]
    )
    assert len(resumed) == 1
    assert resumed[0][resumed[0].index("--config") + 1] == str(joint_dir / "joint.json")
    assert resumed[0][-1] == "--resume"


@pytest.mark.parametrize(
    "argv",
    (
        ["--stage", "train"],
        ["--stage", "train", "--arm", "A", "--rounds", "0"],
        ["--stage", "initial", "--arm", "A"],
        ["--stage", "initial", "--check"],
        ["--stage", "prepare", "--arm", "A"],
    ),
)
def test_cli_validation(p0, argv):
    with pytest.raises(SystemExit) as error:
        p0.main(argv)
    assert error.value.code == 2
