"""Loop termination (an experiment's `stop:` block): the held-out metrics of each turn and the conditions over them. Pure:
specs.py validates the block, the manager (plan.should_stop) applies it after each turn's held-out evaluation.

  heldout.success_rate               first-try passed / rollouts (the held-out sets, pooled)
  heldout.success_rate_with_retries  passed with retries / rollouts
A condition holds at a turn when its metric there compares with its threshold (ge gt le lt), or, `plateau`, when the best value so
far has not risen by more than min_delta for `patience` turns (Keras-style early stopping; turns without a value are left out).
It is met when it holds at each of the last for_turns turns. A missing value never holds.
"""
from __future__ import annotations

import operator

OPS = {"ge": operator.ge, "gt": operator.gt, "le": operator.le, "lt": operator.lt}
COUNTS = {"success_rate": "first_try_passed", "success_rate_with_retries": "passed_with_retries"}
METRICS = tuple(f"heldout.{m}" for m in COUNTS)
EPS = 1e-9                                       # rates are k/n: keep float noise out of plateau gains


def turn_metrics(heldout):
    """The held-out evaluation's outputs ({rollouts, first_try_passed, passed_with_retries}) -> {metric: rate}, those it gives."""
    return {f"heldout.{m}": heldout[key] / heldout["rollouts"] for m, key in COUNTS.items()
            if heldout.get(key) is not None and heldout.get("rollouts")}


def plateaued(values, patience, min_delta):
    if values[-1] is None:
        return False
    v = [x for x in values if x is not None]
    best, wait = v[0], 0
    for x in v[1:]:
        best, wait = (x, 0) if x - best > min_delta + EPS else (best, wait + 1)
    return wait >= patience


def holds(c, values):
    """values: the metric per turn up to the turn in question (None = missing)."""
    if c.plateau is not None:
        return plateaued(values, c.plateau.patience, c.plateau.min_delta)
    return values[-1] is not None and OPS[c.op](values[-1], c.threshold)


def met(c, values):
    n = len(values)
    return n >= c.for_turns and all(holds(c, values[:j]) for j in range(n - c.for_turns + 1, n + 1))


def text(c, value=None):
    rule = (f"plateau (patience {c.plateau.patience}, min_delta {c.plateau.min_delta})" if c.plateau is not None
            else f"{c.op} {c.threshold}")
    return f"{c.metric} {rule}" + (f" for {c.for_turns} turns" if c.for_turns > 1 else "") + \
        (f" (now {value:.3f})" if value is not None else "")


def check(stop, turns):
    """turns: [{metric: value}] per turn, oldest first -> the met conditions as text (any: those met; all: every one) or None."""
    series = {c.metric: [t.get(c.metric) for t in turns] for c in stop.conditions}
    hit = [c for c in stop.conditions if met(c, series[c.metric])]
    if not hit or (stop.mode == "all" and len(hit) < len(stop.conditions)):
        return None
    return "; ".join(text(c, series[c.metric][-1]) for c in hit)
