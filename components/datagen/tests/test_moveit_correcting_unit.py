"""The correcting takeover's sequence and keep rule (plugins/moveit/correct.py) over a small stub task: no assets, no ROS, so it
runs in CI. What the real task experts plan and stream is in test_moveit_correct_unit.py."""
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from revolve_common import specs

from datagen.plugins.moveit import backoff as B, correct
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

    def wait(self, sim_s, wall_s=None):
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
        self.approach(None, np.eye(4))

    def approach(self, T_b, T_grasp, *args):
        """-> whether the last of its plans (the centring) went through; the TCP ends `off` m from the grasp."""
        ok = self.plans or ("drive" in self.io.log and getattr(self.io, "plan_after_drive", False))
        self.stands = 0.0 if ok else self.off
        return ok

    def tcp_world(self, T_b):
        return np.array([0.0, 0.0, self.stands, 1.0])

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
            if i == 5 + self.polls:
                self.drifted, self.one_finger = self.drift if self.polls > 1 else 0.0, False
            self.io.check()


class Expert(correct.Correcting, Task):
    def holding(self):
        if self.dropouts:
            self.dropouts -= 1
            return False
        return self.held


def takeover(grips=(), slips=(), plans=True, from_bar=0.5, off=0.1, dropouts=0, drift=0.0, flicker=False, polls=2, depth=0.0, **params):
    io = IO()
    s = SimpleNamespace(io=io, planner=SimpleNamespace(planning_s=0.0, limit_s=math.inf), case={"arm_joints": ["a"], "hand_open": 0.04},
                        robot=SimpleNamespace(frames={}, groups={"fingers": ["left", "right"]}))
    touches = SimpleNamespace(seen=None, watch=lambda: setattr(touches, "depth", depth),     # what is touched after the back-off
                              on_target=lambda: set() if not expert.held else {"left"} if expert.one_finger else {"left", "right"})
    expert = Expert(s, touches, Limits.of(TASK), **params)
    expert.grips, expert.slips, expert.plans, expert.from_bar, expert.held = list(grips), list(slips), plans, from_bar, False
    expert.drift, expert.flicker, expert.drifted, expert.one_finger = drift, flicker, 0.0, False
    expert.off, expert.dropouts, expert.polls = off, dropouts, polls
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


def test_one_poll_over_the_slip_limit_is_no_violation_but_a_lost_finger_is():
    assert takeover(drift=15.0, polls=1)[0].correct()[1] is None
    assert takeover(flicker=True, polls=1)[0].correct()[1] == "over the task's limits: contacts 1 (eq 2)"


def test_a_reach_that_stopped_short_at_the_bar_is_no_clean_correction():
    expert, io = takeover(plans=False, off=0.05, from_bar=0.02)
    reach = expert.reach
    def second_goes_through():
        expert.plans = "reach" in io.log
        reach()
    expert.reach = second_goes_through
    notes, dropped = expert.correct()
    assert marks(notes, "kept")[0]["route"] == "from_here" and dropped == "the expert stopped short at the handle"


def test_a_failed_centring_with_the_hand_on_the_bar_is_a_reach():
    expert, io = takeover(plans=False, off=0.004)                     # the last LIN failed, the hand is on the bar
    notes, dropped = expert.correct()
    assert dropped is None and io.log.count("reach") == 1 and "fold" not in io.log and marks(notes, "kept")[0]["route"] == "from_here"


def test_nothing_is_planned_or_folded_from_the_bar_without_backing_off_again():
    expert, io = takeover(plans=False, off=0.05, from_bar=0.02)        # each try stops short of the grasp, still at the bar
    expert.correct()
    for i, step in enumerate(io.log):
        if step in ("reach", "fold"):
            assert io.log[i - 1] in ("back_off", "drive"), io.log[:i + 1]
    assert "fold" in io.log


def test_with_nothing_reached_even_after_folding_it_stops_there():
    expert, io = takeover(plans=False)
    notes, dropped = expert.correct()
    assert dropped == "no regrasp" and io.log.count("fold") == 1 and "squeeze" not in io.log and marks(notes, "unreached")


def test_one_contact_dropout_after_the_squeeze_does_not_reopen_a_good_grasp():
    expert, io = takeover(dropouts=1)
    notes, dropped = expert.correct()
    assert dropped is None and io.log.count("squeeze") == 1 and not marks(notes, "empty_grasp")


def test_the_back_off_is_measured_along_the_retreat():
    """A hand that could only go sideways (away from what it touched) has not backed off."""
    at, moves = np.zeros(4) + [0, 0, 0, 1.0], []

    def play(channel, path):
        at[:3] += moves.pop()
    io = SimpleNamespace(joints=lambda: {"a": 0.0}, base=lambda: (np.eye(4), None), current=lambda c: np.zeros(1), play=play,
                         wait=lambda s, wall_s=None: None, point=lambda frame, base: at if frame == "tcp" else at - [0.05, 0, 0, 0])
    planner = SimpleNamespace(tcp_pose=lambda q: np.eye(4),             # the approach is +z, the retreat -z
                              joints_at=lambda seed, T: None if T[2, 3] < 0 else seed + 0.001)
    touches = SimpleNamespace(current=lambda: [("link", "wall", np.zeros(3))] if moves else [])
    moves[:] = [np.array([-0.06, 0.0, 0.0])]                            # the second move's (the first has no IK)
    back = B.BackOff(io, planner, touches, {"arm_joints": ["a"]}, {"tcp": "tcp", "base": "base"}, 0.06)
    assert back.run() == 0.0 and at[0] == -0.06


def test_a_hand_that_got_free_sideways_finishes_the_retreat():
    """Getting away from a contact at 105 deg to the retreat undoes part of it (0.06 -> 0.044 m): not enough, so it goes on."""
    at, plays = np.array([0.0, 0.0, 0.0, 1.0]), []
    away = np.array([math.sin(math.radians(105)), 0.0, -math.cos(math.radians(105))])

    def play(channel, path):
        at[:3] = path.at(path.duration)
        plays.append(at[:3].copy())

    def pose(q):
        T = np.eye(4)                                                   # the "joints" are the TCP; the approach is +z
        T[:3, 3] = q
        return T
    io = SimpleNamespace(joints=lambda: dict(zip("xyz", at)), base=lambda: (np.eye(4), None), current=lambda c: at[:3].copy(), play=play,
                         wait=lambda s, wall_s=None: None, point=lambda frame, base: at.copy())
    planner = SimpleNamespace(tcp_pose=pose, joints_at=lambda seed, T: T[:3, 3].copy())
    touches = SimpleNamespace(current=lambda: [("link", "door", at[:3] - 0.05 * away)] if len(plays) < 2 else [])
    back = lambda **kw: B.BackOff(io, planner, touches, {"arm_joints": list("xyz")}, {"tcp": "t", "base": "b"}, 0.06, **kw).run()
    assert abs(back() - 0.0445) < 1e-3 and len(plays) == 2
    at[:3], plays[:] = 0.0, []
    assert abs(back(enough=correct.MIN_BACKOFF_M) - 0.06) < 1e-3 and len(plays) == 3


def test_the_back_off_is_measured_between_where_the_hand_is_held_not_from_swing_to_swing():
    """An arm that hit something swings by 1 cm and more, before and after the move: read at the ends of it, 0.06 m looked like
    0.044, and 0.04 m can look like enough."""
    def run(real, start, end):                                          # start, end: the swing's phase there, in periods
        t, moved = [start * B.SWING_S], [0.0]

        def play(channel, path):
            moved[0], t[0] = real, end * B.SWING_S
        hand = lambda: np.array([0.0, 0.0, -moved[0] - 0.016 * math.sin(2 * math.pi * t[0] / B.SWING_S), 1.0])
        io = SimpleNamespace(joints=lambda: {"a": 0.0}, base=lambda: (np.eye(4), None), current=lambda c: np.zeros(1), play=play,
                             wait=lambda s, wall_s=None: t.__setitem__(0, t[0] + s), point=lambda frame, base: hand())
        planner = SimpleNamespace(tcp_pose=lambda q: np.eye(4), joints_at=lambda seed, T: seed + 0.001)
        return B.BackOff(io, planner, SimpleNamespace(current=lambda: []), {"arm_joints": ["a"]}, {"tcp": "tcp", "base": "base"}, 0.06).run()
    assert abs(run(0.06, start=0.25, end=0.0) - 0.06) < 0.002
    assert abs(run(0.04, start=0.0, end=0.25) - 0.04) < 0.002 < correct.MIN_BACKOFF_M - 0.04
