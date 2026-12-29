"""policy loose_grip: the oracle's replay with the hand never closed past `squeeze_m` (the finger joint [m]; the oracle squeezes
past closed) from `from_s` seconds into the episode on: a grasp too weak to hold, the handle slips out while the robot pulls.
Params: `squeeze_m` (required), `from_s` (default 0: the whole episode)."""
from __future__ import annotations

import numpy as np
from evaluation.core.errors import EvalError
from evaluation.core.registry import REGISTRY
from evaluation.oracle_actions import ACTION_HZ
from evaluation.plugins.policies.oracle import Oracle
from revolve_common.supervision.core import is_gripper


def perturb(series, params):
    """The series with its hand references no lower than `squeeze_m` from tick `from_s` x ACTION_HZ on."""
    k = int(params.get("from_s", 0.0) * ACTION_HZ)
    positions = dict(series.positions)
    for c, p in series.positions.items():
        if all(is_gripper(j) for j in series.joints[c]):
            positions[c] = np.concatenate([p[:k], np.maximum(p[k:], params["squeeze_m"])])
    return type(series)(series.joints, positions, series.base)


@REGISTRY.register("policy", "loose_grip")
class LooseGrip(Oracle):
    name = "loose_grip"

    def __init__(self, spec, params):
        if unknown := sorted(set(params) - {"squeeze_m", "from_s"}):
            raise EvalError(f"policy loose_grip: unknown parameters {unknown} (known: ['from_s', 'squeeze_m'])")
        if "squeeze_m" not in params:
            raise EvalError("policy loose_grip: squeeze_m is required")
        self.squeeze_m, self.from_s = float(params["squeeze_m"]), float(params.get("from_s", 0.0))

    def perturbation(self, item):
        return {"name": "loose_grip", "squeeze_m": self.squeeze_m, "from_s": self.from_s}
