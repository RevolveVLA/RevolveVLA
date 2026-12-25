"""policy fumble: the oracle's replay until `at_s` seconds into the episode; from there the arm and the base slow to a stop
(EASE_S) and the hand closes (CLOSE_S): a policy that closes its hand short of the handle (a misgrasp). Params: `at_s` (required)."""
from __future__ import annotations

import numpy as np
from evaluation.core.errors import EvalError
from evaluation.core.registry import REGISTRY
from evaluation.oracle_actions import ACTION_HZ
from evaluation.plugins.policies.oracle import Oracle
from revolve_common.supervision.core import is_gripper

EASE_S = 0.5        # the replay decelerates to a stop over this long (constant deceleration: half the distance it had left)
CLOSE_S = 0.5       # then the hand closes over this long


def perturb(series, params):
    """The series altered from tick `at_s` x ACTION_HZ on: the replay slows to a stop over EASE_S, then the hand references ramp
    to their most closed of the episode (the squeeze) over CLOSE_S; arm references and a zero base twist are held after the stop."""
    n, last = int(EASE_S * ACTION_HZ), series.ticks - 1
    k = min(int(params["at_s"] * ACTION_HZ), last)
    j = np.clip(np.arange(series.ticks) - k, 0, n).astype(float)
    at = np.minimum(np.minimum(np.arange(series.ticks), k) + j - j * j / (2 * n), last)      # the replay's (fractional) tick
    lo, w = np.floor(at).astype(int), (at % 1)[:, None]
    hi = np.minimum(lo + 1, last)
    close = np.clip((np.arange(series.ticks) - k - n) / (CLOSE_S * ACTION_HZ), 0, 1)[:, None]
    positions = {}
    for c, p in series.positions.items():
        q = (1 - w) * p[lo] + w * p[hi]
        positions[c] = (1 - close) * q + close * p.min(axis=0) if all(is_gripper(x) for x in series.joints[c]) else q
    return type(series)(series.joints, positions, series.base[lo] * (1 - j / n)[:, None])


@REGISTRY.register("policy", "fumble")
class Fumble(Oracle):
    name = "fumble"

    def __init__(self, spec, params):
        if unknown := sorted(set(params) - {"at_s"}):
            raise EvalError(f"policy fumble: unknown parameters {unknown} (known: ['at_s'])")
        if "at_s" not in params or float(params["at_s"]) <= 0:
            raise EvalError(f"policy fumble: at_s must be > 0, got {params.get('at_s')!r}")
        self.at_s = float(params["at_s"])

    def perturbation(self, item):
        return {"name": "fumble", "at_s": self.at_s}
