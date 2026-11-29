"""When a policy that starts something (a served checkpoint's service) is started and closed by the rollout stage (CPU)."""
import json

import pytest

from evaluation.core.errors import EvalError
from evaluation.core.interfaces import Policy
from evaluation.core.registry import REGISTRY

import test_cli_unit as T

plugins = T.plugins
EVENTS = []


@REGISTRY.register("policy", "lifecycle")
class Recording(Policy):
    name = "lifecycle"

    def __init__(self, spec, params):
        self.refuse = params.get("refuse_seed")

    def client_args(self, item):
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
