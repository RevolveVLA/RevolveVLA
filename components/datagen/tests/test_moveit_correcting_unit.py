"""The correcting takeover's sequence and keep rule (plugins/moveit/correct.py) over a small stub task: no assets, no ROS, so it
runs in CI. What the real task experts plan and stream is in test_moveit_correct_unit.py."""
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from revolve_common import specs

from datagen.plugins.moveit import correct
from datagen.plugins.moveit.limits import Limits
from datagen.plugins.moveit.robot_io import Stopped

TASK = specs.resolve(Path(__file__).resolve().parents[3] / "specs", "open_fridge_door", assets=False)


class IO:
    """RobotIO of a still robot: a clock that runs, the stop hook polled by every wait."""

    def __init__(self):
        self.t, self.stop, self.arm_trace, self.log = 1.0, lambda: False, [], []
        self.client, self.commanded_t = SimpleNamespace(now=self.now), 1.0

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
        return np.array([0.0, self.drifted, 0.0])                  # [mm]

    def reach(self):
        self.io.log.append("reach")
        self.reached = self.plans or ("drive" in self.io.log and getattr(self.io, "plan_after_drive", False))

    def fold_arm(self):
        self.io.log.append("fold")

    def drive(self):
        self.io.log.append("drive")

    def squeeze(self):
        self.io.log.append("squeeze")
        self.held, self.drifted, self.one_finger = self.grips.pop(0) if self.grips else True, 0.0, False

    def open(self):
        self.io.log.append("pull")
        if self.slips and self.slips.pop(0):
            self.held = False
        for i in range(20):
            if i == 5:                                              # in the pull, for a few polls
                self.drifted, self.one_finger = self.drift, self.flicker
            if i == 7:
                self.one_finger = False
            self.io.check()


class Expert(correct.Correcting, Task):
    def holding(self):
        return self.held


def takeover(grips=(), slips=(), plans=True, from_bar=0.5, drift=0.0, flicker=False, depth=0.0, **params):
    io = IO()
    s = SimpleNamespace(io=io, planner=SimpleNamespace(planning_s=0.0, limit_s=math.inf), case={"arm_joints": ["a"], "hand_open": 0.04},
                        robot=SimpleNamespace(frames={}, groups={"fingers": ["left", "right"]}))
    touches = SimpleNamespace(seen=None, watch=lambda: setattr(touches, "depth", depth),     # what is touched after the back-off
                              on_target=lambda: set() if not expert.held else {"left"} if expert.one_finger else {"left", "right"})
    expert = Expert(s, touches, Limits.of(TASK), **params)
    expert.grips, expert.slips, expert.plans, expert.from_bar, expert.held = list(grips), list(slips), plans, from_bar, False
    expert.drift, expert.flicker, expert.drifted, expert.one_finger = drift, flicker, 0.0, False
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


def test_only_a_clean_correction_is_kept():
    expert, _ = takeover(grips=[False, True])
    assert expert.correct()[1] == "the expert closed empty"
    expert, io = takeover(grips=[True, True], slips=[True])
    assert expert.correct()[1] == "the expert lost the handle" and io.log.count("pull") == 2


def test_a_clip_that_folded_and_drove_is_dropped_unless_the_expert_is_told_to_keep_it():
    expert, io = takeover(plans=False)
    io.plan_after_drive = True
    notes, dropped = expert.correct()
    assert dropped == "folded and drove to reach the handle" and marks(notes, "kept")[0]["route"] == "fold_drive"
    expert, io = takeover(plans=False, keep_fold_drive=True)
    io.plan_after_drive = True
    assert expert.correct()[1] is None


def test_the_correction_is_held_to_the_tasks_own_limits():
    """Penetration (the handle included), the slip against the expert's own grasp and both fingers on while it pulls: the task's,
    not the episode's relaxed ones."""
    assert takeover(drift=12.0, depth=0.009)[0].correct()[1] is None                       # within: slip le 0.013, penetration lt 0.01
    assert takeover(depth=0.012)[0].correct()[1] == "over the task's limits: penetration 0.012 (lt 0.01)"
    assert takeover(drift=15.0)[0].correct()[1] == "over the task's limits: slip 0.015 (le 0.013)"
    notes, dropped = takeover(flicker=True)[0].correct()                                   # too short to halt the pull
    assert dropped == "over the task's limits: contacts 1 (eq 2)" and not marks(notes, "lost_grip")
