"""The task's own limits, not a recorder's `live.rules`, that a correction is held to after its back-off: the sanity checks on
`penetration` (any robot contact, the target included) and, while it pulls, the `while` conditions on `contacts` and `slip`."""
from __future__ import annotations

from typing import Mapping, Sequence

from revolve_common.supervision import compare


class Limits:
    def __init__(self, conditions: Mapping[str, Sequence]):
        """`conditions`: {metric: the task's conditions on it}."""
        self.conditions = conditions

    @classmethod
    def of(cls, task) -> Limits:
        """From a `specs.Resolved`."""
        pulls = [c for p in task.task.phases for c in p.while_]
        return cls({"penetration": [c for c in task.sanity.values() if c.metric == "penetration"],
                    **{m: [c for c in pulls if c.metric == m] for m in ("contacts", "slip")}})

    def over(self, metric: str, value: float) -> str | None:
        """Why `value` of `metric` breaks one of the task's conditions on it, else None."""
        for c in self.conditions.get(metric, ()):
            if not compare(value, c.op, c.value):
                return f"{metric} {value:.4g} ({c.op} {c.value:g})"
        return None
