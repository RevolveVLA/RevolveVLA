"""lost_grip: the hand held the target, then has not for `for_s` seconds while the phase is not done.
`{plugin: lost_grip, finger: panda_finger_joint1, closed: 0.02, empty: 0.004, contacts: "grasp.done[0]", for_s: 0.5}`
(supervision/grip.py)."""
from __future__ import annotations

from ..core import Held, Tick
from ..grip import HOLDING, Grip, GripSpec
from . import register


class Spec(GripSpec):
    for_s: float = 0.5


@register("lost_grip")
class LostGrip:
    Spec = Spec

    def __init__(self, params, task, *, path="lost_grip", **_):
        self.p, self.task, self.phases = params, task, tuple(params.phases) if params.phases else None
        self.grip, self.lost = Grip(params, task, path), Held(params.for_s)
        self.reset()

    def reset(self) -> None:
        self.grip.reset()
        self.lost.reset()
        self.held = False

    def check(self, tick: Tick) -> str | None:
        state = self.grip.state(tick)
        if state is None:
            return None
        self.held = self.held or state == HOLDING
        if self.lost.update(tick.t, self.held and state != HOLDING and not self.task.is_done(tick.phase, tick.values)):
            return f"held the target, then lost it for {self.p.for_s:g} s"
        return None
