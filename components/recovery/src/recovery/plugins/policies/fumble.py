"""policy fumble: the oracle's replay until `at_s` seconds into the episode; from there the arm and the base slow to a stop
(EASE_S) and the hand closes (CLOSE_S): a policy that closes its hand short of the handle (a misgrasp). It then carries on as
if it held the handle: the oracle's motion after its own grasp, from where the arm stopped. Params: `at_s` (required)."""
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
    to their most closed of the episode (the squeeze) over CLOSE_S. From the tick the oracle's own hand starts to close (not
    before this hand is closed) the oracle's arm motion goes on, shifted to start at the stop pose, with its base twist."""
    n, close_n, ticks, last = int(EASE_S * ACTION_HZ), int(CLOSE_S * ACTION_HZ), np.arange(series.ticks), series.ticks - 1
    k = min(int(params["at_s"] * ACTION_HZ), last)
    j = np.clip(ticks - k, 0, n).astype(float)
    at = np.minimum(np.minimum(ticks, k) + j - j * j / (2 * n), last)      # the replay's (fractional) tick
    lo, w = np.floor(at).astype(int), (at % 1)[:, None]
    hi = np.minimum(lo + 1, last)
    close = np.clip((ticks - k - n) / close_n, 0, 1)[:, None]
    hand = lambda c: all(is_gripper(x) for x in series.joints[c])
    closing = [np.nonzero(p[:, 0] < p[0, 0] - 1e-4)[0] for c, p in series.positions.items() if hand(c)]
    on = max(int(closing[0][0]), k + n + close_n) if closing and len(closing[0]) else series.ticks     # the oracle's motion resumes
    positions, base = {}, series.base[lo] * (1 - j / n)[:, None]
    for c, p in series.positions.items():
        q = (1 - w) * p[lo] + w * p[hi]
        if hand(c):
            q = (1 - close) * q + close * p.min(axis=0)
        elif on <= last:
            q[on:] = p[on:] + (q[on] - p[on])
        positions[c] = q
    base[on:] = series.base[on:]
    return type(series)(series.joints, positions, base)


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
