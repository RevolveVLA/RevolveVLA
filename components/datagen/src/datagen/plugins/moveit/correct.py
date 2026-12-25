"""The correcting expert: a task expert (experts.py) that takes over from a mistake where the robot is: hold, open the hand, back
off (backoff.py), reach the handle from here (fold and drive only without a plan from here), then the demos' own squeeze and
open. It never pulls with an empty hand. What it did and whether the episode is worth keeping is in its notes."""
from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
from revolve_common.supervision import Held

from . import resume as R
from .backoff import BackOff, Touches
from .experts import SETTLE_S, OpenDrawer, OpenFridgeDoor
from .robot_io import EpisodeOver, Stopped
from .setup import Setup, build as build_setup

BACKOFF_M = 0.06
MIN_BACKOFF_M = 0.05        # less than this is no back-off: the clip is dropped
PLANNING_S = 30.0           # wall time one takeover may spend planning
REGRASPS = 2                # tries after a first grasp that came up empty or was lost in the pull
HELD_S, LOST_S = 0.3, 0.3   # both fingers on the handle / not, this long [sim s]


class Correcting:
    """Mixin over a task Expert."""

    def __init__(self, s: Setup, touches: Touches, backoff_m: float = BACKOFF_M, planning_s: float = PLANNING_S,
                 keep_fold_drive: bool = False):
        super().__init__(s)
        self.closed, self.touches, self.planning_limit, self.keep_fold_drive = s, touches, planning_s, keep_fold_drive
        self.back = BackOff(self.io, self.planner, touches, s.case, s.robot.frames, backoff_m)
        self.fingers = set(s.robot.groups["fingers"])

    def correct(self, stop=None) -> tuple[str, str | None]:
        """Take over -> (the notes, why the episode is not worth keeping or None)."""
        outer = stop or (lambda: False)
        self.io.begin_episode()
        self.io.stop = outer
        self.log, self.t0 = [], self.io.client.now()
        self.T_cur, self.T_b, self.skip_link, self.s = self.T_h, None, None, self.closed
        self.moved, self.regrasped, self.route, self.drove, self.faults = 0.0, False, None, False, set()
        self.planner.planning_s, self.planner.limit_s = 0.0, self.planning_limit
        self.touches.seen = None
        self.io.record_arm(1.0)
        try:
            self.mark("correct", **vars(self.observe()))
            for attempt in range(1 + REGRASPS):
                self.regrasped = False              # of this try: a bar lost in the pull before does not count
                self.release()
                moved = self.back.run(self.mark)
                if attempt == 0:
                    self.moved = moved
                    self.touches.watch()
                self.reach_again()
                self.squeeze()
                self.io.wait(HELD_S)
                if not self.holding():
                    self.faults.add("closed empty")
                    self.mark("empty_grasp", tcp_mm=self.tcp_in_handle().tolist())
                    continue
                self.regrasped = True
                if self.pull(outer):
                    break
                self.regrasped = False
                self.faults.add("lost the handle")
        except EpisodeOver:
            self.mark("episode_over")
        except Stopped:
            self.mark("stopped")
            self.settle()
        finally:
            self.io.stop = lambda: False
            self.planner.limit_s = math.inf
            self.mark("first_second", max_delta_action=R.max_delta_action(self.io.arm_trace, self.t0))
            self.mark("kept", backoff_m=round(self.moved, 4), regrasped=self.regrasped, route=self.route,
                      planning_s=round(self.planner.planning_s, 2), touched=sorted(self.touches.seen or ()),
                      dropped=self.dropped())
            self.io.end_episode()
        return json.dumps(self.log), self.dropped()

    def dropped(self) -> str | None:
        if self.moved < MIN_BACKOFF_M:
            return f"backed off {self.moved:.3f} m < {MIN_BACKOFF_M} m"
        if not self.regrasped:
            return "no regrasp"
        if self.faults:                             # a clip that teaches its own mistake
            return f"the expert {' and '.join(sorted(self.faults))}"
        if self.drove and not self.keep_fold_drive:              # in any of the tries
            return "folded and drove to reach the handle"
        if self.touches.seen:
            return f"touched {', '.join(sorted(self.touches.seen))} after the back-off"
        return None

    def release(self) -> None:
        """Hold the measured arm and open the hand (the stream's base twist is zero since the episode began)."""
        now = self.io.joints()
        self.mark("hold", arm=self.io.move_arm([now[j] for j in self.s.case["arm_joints"]], SETTLE_S))
        self.mark("open_hand", code=self.io.move_hand(self.s.case["hand_open"], 0.5))

    def reach_again(self) -> None:
        """The demos' reach for the handle where it is now, from the base and arm posture the robot has; with no plan from here
        (also from the demos' arm posture), as at the start: fold, drive to the stand-off, reach."""
        ajar = R.is_ajar(self.observe())
        self.T_cur = self.handle_now() if ajar else self.T_h
        self.s = moved_link(self.closed, self.T_cur @ np.linalg.inv(self.T_h)) if ajar else self.closed
        self.T_b = self.io.base()[0]
        now = self.io.joints()
        for seed in ([now[j] for j in self.s.case["arm_joints"]], type(self).SEED):
            self.SEED, self.route = seed, "from_here"
            self.reach()
            if self.reached:
                break
        else:
            self.route, self.drove = "fold_drive", True
            self.fold_arm()
            self.drive()
            self.reach()
        self.mark("route", route=self.route, ajar=ajar, ok=self.reached)

    def approach(self, *args, **kw) -> bool:
        self.reached = super().approach(*args, **kw)
        return self.reached

    def holding(self) -> bool:
        return self.fingers <= self.touches.on_target()

    def pull(self, outer) -> bool:
        """The demos' opening motion, halted when the grip is lost -> whether it went through."""
        lost = Held(LOST_S)
        self.io.stop = lambda: outer() or lost.update(self.io.client.now(), not self.holding())
        try:
            self.open()
            return True
        except Stopped:
            if outer():
                raise
            self.mark("lost_grip", tcp_mm=self.tcp_in_handle().tolist())
            return False
        finally:
            self.io.stop = outer


def moved_link(s: Setup, motion: np.ndarray) -> Setup:
    """`s` with the collision boxes of the articulated link moved by `motion` (world): the planning scene of an ajar door."""
    child = s.articulation[1].child
    boxes = [b._replace(T=motion @ b.T) if b.link == child else b for b in s.geometry.boxes]
    return replace(s, geometry=s.geometry._replace(boxes=boxes))


class CorrectFridgeDoor(Correcting, OpenFridgeDoor):
    pass


class CorrectDrawer(Correcting, OpenDrawer):
    pass


CORRECTORS = {"open_fridge_door": CorrectFridgeDoor, "open_drawer": CorrectDrawer}


def build(client, instance, task: str, robot: str, repo: Path, **params) -> Correcting:
    """The task's correcting expert on a live sim, listening to the robot's contact sensors."""
    from revolve_sim.robot import describe
    s = build_setup(client, instance, task, robot, repo)
    touches = Touches(s.robot.name, "::".join((s.handle.model, s.handle.name, s.handle.collision)), client.now)
    touches.subscribe(client.node, s.world, describe(repo, s.robot.name)[3])
    return CORRECTORS[task](s, touches, **params)
