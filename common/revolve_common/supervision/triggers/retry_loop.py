"""retry_loop: the hand closed on nothing `count` times in a row without ever holding (and without the phase advancing).
`{plugin: retry_loop, finger: panda_finger_joint1, closed: 0.02, empty: 0.004, contacts: "grasp.done[0]", count: 3}`
(supervision/grip.py)."""
from __future__ import annotations

from pydantic import Field

from ..core import Tick
from ..grip import EMPTY, HOLDING, OPEN, Grip, GripSpec
from . import register


class Spec(GripSpec):
    count: int = Field(default=3, ge=1)


@register("retry_loop")
class RetryLoop:
    Spec = Spec

    def __init__(self, params, task, *, path="retry_loop", **_):
        self.p, self.phases = params, tuple(params.phases) if params.phases else None
        self.grip = Grip(params, task, path)
        self.reset()

    def reset(self) -> None:
        self.grip.reset()
        self.closes, self.was_open = 0, False       # a hand that starts closed is not a try

    def check(self, tick: Tick) -> str | None:
        state = self.grip.state(tick)
        if state == OPEN:
            self.was_open = True
        elif state == HOLDING:
            self.closes, self.was_open = 0, False
        elif state == EMPTY and self.was_open:
            self.closes, self.was_open = self.closes + 1, False
        return f"closed on nothing {self.closes} times in a row" if self.closes >= self.p.count else None
