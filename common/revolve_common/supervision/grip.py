"""What the hand is doing, read from the MEASURED finger joint (never the command): open, holding (both fingers on the target,
or stopped short of empty), closed on nothing, or still moving. A finger that stopped short of empty holds until it opens or goes
empty (on an object it jitters). The grip triggers (near_miss, retry_loop, lost_grip) share it."""
from __future__ import annotations

from ..specs import SpecError
from .core import Held, Tick, TriggerSpec

OPEN, HOLDING, EMPTY, MOVING = "open", "holding", "empty", "moving"
STILL = 5e-4            # [m]: the finger moved less than this over `still_s`: it has stopped


class GripSpec(TriggerSpec):
    finger: str                     # the hand joint of /joint_states, e.g. panda_finger_joint1
    closed: float = 0.02            # an opening below this: the hand is closed (or closing)
    empty: float = 0.004            # at or below this it has closed on nothing
    contacts: str | None = None     # a value key: how many fingers touch the target (2 = it is held)
    still_s: float = 0.2


class Grip:
    def __init__(self, params: GripSpec, task, path: str):
        if params.contacts and not task.has_value(params.contacts):
            raise SpecError(f"{path}.contacts: unknown value {params.contacts!r} (values: {', '.join(sorted(task.values))})")
        self.p, self.still = params, Held(params.still_s)
        self.reset()

    def reset(self) -> None:
        self.still.reset()
        self.at, self.gripping = None, False

    def state(self, tick: Tick) -> str | None:
        """None: this tick does not carry the finger joint."""
        opening = (tick.joints or {}).get(self.p.finger)
        if opening is None:
            return None
        moved = self.at is None or abs(opening - self.at) > STILL
        if moved:
            self.at = opening
        stopped = self.still.update(tick.t, not moved)
        short_of_empty = self.p.empty < opening < self.p.closed
        self.gripping = short_of_empty and (self.gripping or stopped)
        if self.p.contacts and (tick.values.get(self.p.contacts) or 0) >= 2:
            return HOLDING
        if opening >= self.p.closed:
            return OPEN
        if opening <= self.p.empty:
            return EMPTY
        return HOLDING if self.gripping else MOVING
