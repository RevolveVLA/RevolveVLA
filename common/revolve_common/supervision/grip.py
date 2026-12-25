"""What the hand is doing, read from the MEASURED finger joint (never the command): open, holding, closed on nothing, or still
moving. It holds with both fingers on the target, or stopped short of empty with (when `contacts` is given) a finger on it; from
then on it holds, however it jitters, until it opens, goes empty or has had no finger on the target for `still_s`. `closed` and
`empty` are openings of the finger joint in the robot's own units (the hand closes towards smaller values). The grip triggers
(near_miss, retry_loop, lost_grip) share it."""
from __future__ import annotations

from pydantic import model_validator

from ..specs import SpecError
from .core import Held, Tick, TriggerSpec

OPEN, HOLDING, EMPTY, MOVING = "open", "holding", "empty", "moving"
STILL = 5e-4            # [m]: the finger moved less than this over `still_s`: it has stopped


class GripSpec(TriggerSpec):
    finger: str                     # the hand joint of /joint_states, e.g. panda_finger_joint1
    closed: float                   # an opening below this: the hand is closed (or closing)
    empty: float                    # at or below this it has closed on nothing
    contacts: str | None = None     # a value key: how many fingers touch the target (2 = it is held)
    still_s: float = 0.2

    @model_validator(mode="after")
    def _ordered(self):
        if not self.empty < self.closed:
            raise ValueError("empty must be below closed")
        return self

    def check_hand(self, joints, path: str) -> None:
        """SpecError when `finger` is not a joint of the robot's hand (the trigger would never see it)."""
        if self.finger not in joints:
            raise SpecError(f"{path}.finger: {self.finger!r} is not a joint of the robot's hand ({', '.join(sorted(joints))})")


class Grip:
    def __init__(self, params: GripSpec, task, path: str):
        if params.contacts and not task.has_value(params.contacts):
            raise SpecError(f"{path}.contacts: unknown value {params.contacts!r} (values: {', '.join(sorted(task.values))})")
        self.p, self.still, self.untouched = params, Held(params.still_s), Held(params.still_s)
        self.gripping = False
        self.reset()

    def reset(self) -> None:
        """A new phase or episode: the timers start over; what the finger stopped on is the hand's and stays until it lets go."""
        self.still.reset()
        self.untouched.reset()
        self.at = None

    def state(self, tick: Tick) -> str | None:
        """None: this tick does not carry the finger joint."""
        opening = (tick.joints or {}).get(self.p.finger)
        if opening is None:
            return None
        moved = self.at is None or abs(opening - self.at) > STILL
        if moved:
            self.at = opening
        stopped = self.still.update(tick.t, not moved)
        fingers = (tick.values.get(self.p.contacts) or 0) if self.p.contacts else None
        dropped = self.untouched.update(tick.t, fingers == 0)
        if not self.p.empty < opening < self.p.closed or dropped:
            self.gripping = False
        elif fingers is None and stopped or fingers is not None and (fingers >= 2 or stopped and fingers):
            self.gripping = True
        if fingers is not None and fingers >= 2:
            return HOLDING
        if opening >= self.p.closed:
            return OPEN
        if opening <= self.p.empty:
            return EMPTY
        return HOLDING if self.gripping else MOVING
