"""The correcting takeover's sequence and keep rule (plugins/moveit/correct.py) over a small stub task: no assets, no ROS, so it
runs in CI. What the real task experts plan and stream is in test_moveit_correct_unit.py."""
import json
import math
from types import SimpleNamespace

import numpy as np

from datagen.plugins.moveit import correct
from datagen.plugins.moveit.robot_io import Stopped


class IO:
    """RobotIO of a still robot: a clock that runs, the stop hook polled by every wait."""

    def __init__(self):
        self.t, self.stop, self.arm_trace, self.log = 1.0, lambda: False, [], []
        self.client = SimpleNamespace(now=self.now)

    def now(self):
        self.t += 0.05
        return self.t

    def begin_episode(self): ...
    def end_episode(self): ...
    def record_arm(self, window_s): ...
    def phase(self): return "open"
    def joints(self): return {"a": 0.0}
    def base(self): return np.eye(4), (0.0, 0.0, 0.0)
    def wait_for(self, pred, wall_s): return pred()

    def move_arm(self, q, duration):
        self.log.append("arm")
        return 0

    def move_hand(self, q, duration):
        self.log.append("open_hand")
        return 0

    def wait(self, sim_s):
        self.check()

    def check(self):
        if self.stop():
            raise Stopped()


class Task:
    """A task expert whose steps only log: `grips` = how each squeeze ends, `slips` = per pull, whether the grip is lost."""
    SEED = [0.0]

    def __init__(self, s):
        self.s, self.io, self.planner, self.T_h = s, s.io, s.planner, np.eye(4)

    def observe(self):
        return correct.R.Situation(self.from_bar, 0.0, 0.0, "open")

    def mark(self, what, **kw):
        self.log.append({"what": what, **kw})

    def tcp_in_handle(self):
        return np.zeros(3)

    def reach(self):
        self.io.log.append("reach")
        self.reached = self.plans

    def fold_arm(self):
        self.io.log.append("fold")

    def drive(self):
        self.io.log.append("drive")

    def squeeze(self):
        self.io.log.append("squeeze")
        self.held = self.grips.pop(0) if self.grips else True

    def open(self):
        self.io.log.append("pull")
        if self.slips and self.slips.pop(0):
            self.held = False
        for _ in range(20):
            self.io.check()


class Expert(correct.Correcting, Task):
    def holding(self):
        return self.held


def takeover(grips=(), slips=(), plans=True, from_bar=0.5):
    io = IO()
    s = SimpleNamespace(io=io, planner=SimpleNamespace(planning_s=0.0, limit_s=math.inf), case={"arm_joints": ["a"], "hand_open": 0.04},
                        robot=SimpleNamespace(frames={}, groups={"fingers": ["left", "right"]}))
    expert = Expert(s, SimpleNamespace(seen=None, watch=lambda: None))
    expert.grips, expert.slips, expert.plans, expert.from_bar, expert.held = list(grips), list(slips), plans, from_bar, False
    expert.back = SimpleNamespace(run=lambda mark=None: io.log.append("back_off") or 0.06)
    return expert, io


def marks(notes, what):
    return [m for m in json.loads(notes) if m["what"] == what]


def test_a_clean_takeover_is_kept():
    expert, io = takeover()
    notes, dropped = expert.correct()
    assert dropped is None and io.log.count("pull") == 1 and marks(notes, "kept")[0]["regrasped"]


def test_a_grasp_lost_in_the_pull_is_no_regrasp_when_none_follows():
    expert, io = takeover(grips=[True, False, False], slips=[True])
    notes, dropped = expert.correct()
    assert dropped == "no regrasp" and marks(notes, "kept")[0]["regrasped"] is False
