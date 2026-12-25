"""near_miss: the hand closed near the target and held nothing for `for_s` seconds.
`{plugin: near_miss, finger: panda_finger_joint1, closed: 0.02, empty: 0.004, distance: "approach.done[0]", near: 0.2,
contacts: "grasp.done[0]"}`; `distance` = a value key that is the hand's distance to the target, `near` its limit [m]; the finger
and grip keys: supervision/grip.py."""
from __future__ import annotations

from ...specs import SpecError
from ..core import Held, Tick
from ..grip import EMPTY, MOVING, Grip, GripSpec
from . import register


class Spec(GripSpec):
    distance: str
    near: float = 0.2
    for_s: float = 1.5


@register("near_miss")
class NearMiss:
    Spec = Spec

    def __init__(self, params, task, *, path="near_miss", **_):
        if not task.has_value(params.distance):
            raise SpecError(f"{path}.distance: unknown value {params.distance!r} (values: {', '.join(sorted(task.values))})")
        self.p, self.phases = params, tuple(params.phases) if params.phases else None
        self.grip, self.held = Grip(params, task, path), Held(params.for_s)

    def reset(self) -> None:
        self.grip.reset()
        self.held.reset()

    def check(self, tick: Tick) -> str | None:
        d = tick.values.get(self.p.distance)
        state = self.grip.state(tick)
        if self.held.update(tick.t, state in (EMPTY, MOVING) and d is not None and d <= self.p.near):
            return f"closed {d:.3f} m from the target and held nothing for {self.p.for_s:g} s"
        return None
