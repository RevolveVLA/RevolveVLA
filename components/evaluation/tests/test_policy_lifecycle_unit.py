"""When a policy that starts something (a served checkpoint's service) is started and closed by the rollout stage (CPU)."""
import json
import shutil

import pytest
import yaml

from evaluation.core.errors import EvalError
from evaluation.core.interfaces import CkptSource, Policy, ResolvedCkpt
from evaluation.core.registry import REGISTRY
from evaluation.plugins.policies import smolvla as P

import test_cli_unit as T

plugins = T.plugins
EVENTS = []


@REGISTRY.register("policy", "lifecycle")
class Recording(Policy):
    name = "lifecycle"

    def __init__(self, spec, params):
        self.refuse = params.get("refuse_seed")

    def client_args(self, item, ckpt):
        EVENTS.append(("client_args", item.config.seed))
        if item.config.seed == self.refuse:
            raise EvalError(f"no client for seed {item.config.seed}")
        return []

    def close(self):
        EVENTS.append("close")


@pytest.fixture(autouse=True)
def clear():
    EVENTS.clear()


def spec(tmp_path, **edits):
    ck = tmp_path / "runs" / "ckpts" / "c"
    ck.mkdir(parents=True, exist_ok=True)
    (ck / "config.json").write_text(json.dumps({"chunk_size": 50}))
    return T.SPEC | {"ckpt": {"source": "local", "path": "runs/ckpts/c"}, "policy": {"plugin": "lifecycle", "needs_ckpt": True},
                     **edits}


def test_the_policy_is_closed_after_the_rollouts(tmp_path):
    assert T.evaluate(tmp_path, "rollout", spec=spec(tmp_path)) == 0
    assert EVENTS[-1] == "close" and EVENTS.count("close") == 1 and ("client_args", 100) in EVENTS


def test_a_config_the_policy_refuses_closes_it_and_runs_no_rollout(tmp_path):
    bad = spec(tmp_path, policy={"plugin": "lifecycle", "refuse_seed": 101})
    assert T.evaluate(tmp_path, "rollout", spec=bad) == 1
    assert EVENTS[-1] == "close" and T.calls(tmp_path) == []


def test_nothing_is_started_for_a_runner_the_checkpoint_cannot_serve(tmp_path):
    too_long = spec(tmp_path, runner={"n_action_steps": 60})                 # the checkpoint's chunk_size is 50
    assert T.evaluate(tmp_path, "rollout", spec=too_long) == 1
    assert EVENTS == [] and T.calls(tmp_path) == []


# ------------------------------------------------------------------ one resolve of the checkpoint per run
RESOLVED, SERVICES, SEEN = [], [], []
HEALTH = {"ready": True, "cameras": ["overhead_left", "overhead_right", "wrist"], "state_dim": 11, "action_dim": 11}


@REGISTRY.register("ckpt", "counting")
class Counting(CkptSource):
    root = None

    def __init__(self, spec, params):
        pass

    def resolve(self):                                   # a different dir on each call: the counter is the class's, not the instance's
        RESOLVED.append(len(RESOLVED) + 1)
        d = Counting.root / "ckpts" / f"c{RESOLVED[-1]}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "config.json").write_text(json.dumps({"chunk_size": 50}))
        return ResolvedCkpt(str(d), f"counting {RESOLVED[-1]}")


class FakeService:
    url = "http://127.0.0.1:1"

    def __init__(self, ckpt, state_dim):
        self.ckpt, self.state_dim, self.stopped = ckpt, state_dim, 0
        SERVICES.append(self)

    def start(self, timeout_s):
        return HEALTH

    def stop(self):
        self.stopped += 1


@REGISTRY.register("policy", "seen")
class Seen(Policy):
    name = "seen"
    needs_ckpt = False

    def __init__(self, spec, params):
        pass

    def client_args(self, item, ckpt):
        SEEN.append(ckpt)
        return []


def test_smolvla_serves_the_one_checkpoint_the_pipeline_resolved_and_recorded(tmp_path, monkeypatch):    # C1: one resolve, same ckpt
    RESOLVED.clear(), SERVICES.clear()
    Counting.root = tmp_path
    for rel in ("robots/mobile_panda/contract.yaml", "tasks/open_fridge_door/task.yaml"):
        (tmp_path / "specs" / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(P.REPO / "specs" / rel, tmp_path / "specs" / rel)
    (tmp_path / "train.yaml").write_text(yaml.safe_dump(T.TRAIN | {"task": "open_fridge_door", "robot": "mobile_panda"}))
    monkeypatch.setattr(P.SmolVLA, "new_service", lambda self, ckpt, state_dim: FakeService(ckpt, state_dim))
    monkeypatch.setattr(P.atexit, "register", lambda *a, **k: None)
    sp = T.SPEC | {"ckpt": {"source": "counting"}, "policy": {"plugin": "smolvla"}, "sets": {"heldout": T.SPEC["sets"]["heldout"]},
                   "runner": {"n_action_steps": 20, "chunk_size_threshold": 0}}
    assert T.evaluate(tmp_path, "rollout", spec=sp) == 0
    got = json.loads((tmp_path / "run" / "results.json").read_text())["ckpt"]
    assert got == {"path": str(tmp_path / "ckpts" / "c1"), "origin": "counting 1"} and RESOLVED == [1]
    assert [str(s.ckpt) for s in SERVICES] == [got["path"]] and SERVICES[0].state_dim == 11 and SERVICES[0].stopped == 1


def test_a_run_without_a_checkpoint_hands_the_policy_none(tmp_path):                                      # C1: no ckpt -> None
    SEEN.clear()
    assert T.evaluate(tmp_path, "rollout", spec={k: v for k, v in T.SPEC.items() if k != "ckpt"} | {"policy": {"plugin": "seen"}}) == 0
    assert len(SEEN) == 5 and all(c is None for c in SEEN)
