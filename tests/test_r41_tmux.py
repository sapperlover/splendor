from pathlib import Path
import subprocess


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/r41_tmux.sh"


def test_preview_queue_and_single_stage():
    def preview(*args):
        return subprocess.check_output([SCRIPT, "--dry-run", *args], text=True).splitlines()

    both = preview("both")
    assert both == preview("p1") + preview("p0")
    assert len(both) == 7
    assert both[0].endswith("train --until 12000")
    assert both[1].endswith("screen --panel priority")
    assert all(line.endswith(f"--arm {arm} --rounds 1") for line, arm in zip(both[-3:], "ABC"))
    six = preview("p0-six")
    assert len(six) == 4 and six[-1].endswith("--stage joint")
    assert all(line.endswith("--rounds 6") for line in six[:3])
    assert preview("p1", "--stage", "confirm", "--policy", "1000", "--value", "6000")[0].endswith(
        "--stage confirm --policy 1000 --value 6000")


def test_worker_stops_at_failed_stage(tmp_path):
    # Simulate the conda activation and Python command without running any experiment.
    hook = tmp_path / "etc/profile.d/conda.sh"
    hook.parent.mkdir(parents=True)
    hook.write_text('conda() { [[ "$*" == "activate splendor" ]]; }\n'
                    'python() { echo "stub $*"; if [[ "$*" == *"train"* ]]; then return 19; fi; }\n')
    result = subprocess.run([SCRIPT, "--worker", tmp_path, tmp_path, "both"],
                            text=True, capture_output=True)
    assert result.returncode == 19
    assert (tmp_path / "exit_code").read_text().strip() == "19"
    log = (tmp_path / "run.log").read_text()
    assert "stub -u scripts/run_r41_p1.py --stage train" in log
    assert "screen" not in log and "p0.py" not in log
