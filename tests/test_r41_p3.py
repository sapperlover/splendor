import subprocess
from pathlib import Path

import numpy as np
import pytest

from splendor.actor_critic import ActorCritic
from splendor.catalog import load_default_catalog
from splendor.engine import GameEngine
from splendor.native_policy import NativeBatchRunner
from splendor.search_inference import FrozenSearchInference


@pytest.fixture
def p3(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import run_r41_p3
    return run_r41_p3


def test_queue_and_plan(p3):
    def preview(job):
        return subprocess.check_output(["scripts/r41_tmux.sh", "--dry-run", job], text=True)
    assert preview("p3") == preview("p31") + preview("p32")
    assert "--stage probe" in preview("p31")
    assert "--stage arena" in preview("p32")
    plan = dict(p3.plan(False))
    assert len(plan) == 12
    for method in p3.METHODS:
        a, b = (plan[method + suffix] for suffix in ("_noise", "_clean"))
        assert a["noise"] and not b["noise"] and dict(a, noise=False) == b
        assert (a["roots"], a["repeats"], a["budget"]) == (1000, 8, 1024)
        assert a["seed"] != plan["ref_native"]["seed"]


def test_native_batch_and_selection(p3, tmp_path):
    model = ActorCritic().eval()
    evaluator = FrozenSearchInference(model, device="cpu")
    runner = NativeBatchRunner(evaluator, load_default_catalog(), capacity=8, buckets=(16, 32, 48, 64))
    req = GameEngine.new(123, first_player=0).decision()
    specs = dict(p3.plan(True))
    for name, spec in specs.items():
        for repeat in range(spec["repeats"]):
            run = p3.run_batch(model, evaluator, runner, [req] * spec["roots"], spec, repeat)
            assert run["config"]["determinizations"] == (4 if spec["method"] == "native" else 1)
            assert all(np.isclose(sum(r["policy"]), 1) and abs(r["q"]) <= 1 for r in run["rows"])
            p3.write(tmp_path / name / f"{repeat}.json", run)
    summary = p3.summarize(tmp_path, specs, [dict(stage="early", blind=False)] * 6)
    assert len(summary["table"]) == 10
    assert len(set(summary["candidates"])) == 2
    assert "native" not in summary["candidates"]
    row = dict(policy=[1., 0.], top=0, prior_top=1, q=1., depth=2., terminal=0.)
    m = p3.metrics([row, dict(row, policy=[0., 1.], top=1, q=-1.)], {})
    assert m["q_std"] == 1 and m["agreement"] == 0
    assert m["js"] == pytest.approx(np.log(2))
