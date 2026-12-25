"""policy loose_grip: the oracle's replay with the hand never closed past `squeeze_m` (the finger joint [m]; the oracle squeezes
past closed): a grasp too weak to hold, the handle slips out when the robot pulls. Params: `squeeze_m` (required)."""
from __future__ import annotations

import numpy as np
from evaluation.core.errors import EvalError
from evaluation.core.registry import REGISTRY
from evaluation.plugins.policies.oracle import Oracle
from revolve_common.supervision.core import is_gripper


def perturb(series, params):
    """The series with its hand references no lower than `squeeze_m`."""
    hand = lambda c: all(is_gripper(j) for j in series.joints[c])
    return type(series)(series.joints, {c: np.maximum(p, params["squeeze_m"]) if hand(c) else p for c, p in series.positions.items()},
                        series.base)


@REGISTRY.register("policy", "loose_grip")
class LooseGrip(Oracle):
    name = "loose_grip"

    def __init__(self, spec, params):
        if unknown := sorted(set(params) - {"squeeze_m"}):
            raise EvalError(f"policy loose_grip: unknown parameters {unknown} (known: ['squeeze_m'])")
        if "squeeze_m" not in params:
            raise EvalError("policy loose_grip: squeeze_m is required")
        self.squeeze_m = float(params["squeeze_m"])

    def perturbation(self, item):
        return {"name": "loose_grip", "squeeze_m": self.squeeze_m}
