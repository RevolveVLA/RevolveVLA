"""Rules of one episode that differ from the task's: what a live recorder's supervised episodes get, so that a mistake can be
corrected before the evaluator ends them. Only how long things may take or last changes (`budget_s`, a phase's `timeout_s`, the
`for_s` a `while` or sanity violation has to last); the task's name, prompt, targets and `done` conditions stay. As yaml:

  {budget_s: 90, phases: {open: {timeout_s: 60, while: {for_s: 30}}}, sanity: {robot_contacts: {for_s: 5}}}

`parse` checks the keys, `apply` gives the task and sanity checks with them. The evaluator takes them as its parameter `rules`
(JSON) for the next episode only."""
from __future__ import annotations

from pydantic import Field

from .specs import SpecError, Strict
from .supervision.core import parse as validate


class Lasting(Strict):
    for_s: float = Field(gt=0)


class PhaseRules(Strict):
    timeout_s: float | None = Field(default=None, gt=0)
    while_: Lasting | None = Field(default=None, alias="while")


class Rules(Strict):
    budget_s: float | None = Field(default=None, gt=0)
    phases: dict[str, PhaseRules] = {}
    sanity: dict[str, Lasting] = {}


def parse(raw, path: str = "rules") -> Rules:
    return validate(Rules, raw, path)


def apply(rules: Rules, task, sanity, path: str = "rules"):
    """-> (task, sanity) under `rules`; SpecError for a phase or sanity check the task does not have."""
    names = [p.name for p in task.phases]
    if unknown := sorted(set(rules.phases) - set(names)):
        raise SpecError(f"{path}.phases: unknown phase {unknown} (phases: {', '.join(names)})")
    if unknown := sorted(set(rules.sanity) - set(sanity)):
        raise SpecError(f"{path}.sanity: unknown check {unknown} (checks: {', '.join(sanity)})")
    lasting = lambda c, rule: c.model_copy(update={"for_s": rule.for_s})
    phases = []
    for p in task.phases:
        r, update = rules.phases.get(p.name), {}
        if r and r.timeout_s is not None:
            update["timeout_s"] = r.timeout_s
        if r and r.while_:
            if not p.while_:
                raise SpecError(f"{path}.phases.{p.name}.while: the phase has no `while` condition")
            update["while_"] = [lasting(c, r.while_) for c in p.while_]
        phases.append(p.model_copy(update=update))
    budget = {} if rules.budget_s is None else {"budget_s": rules.budget_s}
    return (task.model_copy(update={"phases": phases, **budget}),
            {k: lasting(c, rules.sanity[k]) if k in rules.sanity else c for k, c in sanity.items()})
