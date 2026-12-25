"""The correcting expert without ROS (plugins/moveit/backoff.py, correct.py): the line and the stream of a back-off, what counts as
touched, and the takeover's sequence on a fake robot, planner and contact sensors."""
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from datagen.plugins.moveit import backoff as B, correct, geometry as G, resume as R
from datagen.plugins.moveit.limits import Limits
from datagen.plugins.moveit.planner import ArmPlanner
from revolve_common import specs
from test_moveit_unit import REPO, FakeClient, FakeRobot, fake_robot, needs_assets, plans

HANDLE = "fridge::top_door::top_door_handle"
DOOR = "fridge::top_door::top_door_door"


def contact(a, b, at=(0.0, 0.0, 0.0), t=1.0, depth=0.0):
    named = lambda n: SimpleNamespace(name=n)
    return SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace(sec=int(t), nanosec=int(t % 1 * 1e9))),
                           contacts=[SimpleNamespace(collision1=named(a), collision2=named(b),
                                                     positions=[SimpleNamespace(x=at[0], y=at[1], z=at[2])], depths=[depth])])


# ------------------------------------------------------------------ the line and its stream
def test_the_line_goes_straight_in_small_steps_and_ends_at_an_ik_jump():
    T = np.eye(4)
    ik = lambda seed, goal: np.full(7, goal[0, 3] * 2.0)                      # 2 rad per metre
    qs = B.line(ik, np.zeros(7), T, (1.0, 0.0, 0.0), 0.06)
    assert len(qs) == 13 and qs[-1] == pytest.approx(np.full(7, 0.12))
    jump = lambda seed, goal: None if goal[0, 3] > 0.031 else np.full(7, goal[0, 3] * 2.0)
    assert len(B.line(jump, np.zeros(7), T, (1.0, 0.0, 0.0), 0.06)) == 7      # as far as there is IK
    flip = lambda seed, goal: seed + (0.5 if goal[0, 3] > 0.02 else 0.01)
    assert len(B.line(flip, np.zeros(7), T, (1.0, 0.0, 0.0), 0.06)) == 5      # another IK branch: not followed


def test_the_streamed_line_never_steps_a_joint_more_than_its_limit_at_30_hz():
    qs = [np.full(7, 0.1 * k) for k in range(13)]                             # 1.2 rad in all
    p = B.path(qs)
    steps = np.diff([p.at(t) for t in np.arange(0.0, p.duration + 1 / 30, 1 / 30)], axis=0)
    assert np.abs(steps).max() <= B.STREAM_STEP + 1e-9 and p.at(p.duration) == pytest.approx(qs[-1]) and (p.at(0) == 0).all()
    assert B.path([np.zeros(7), np.full(7, 1e-3)]).duration == B.MIN_S


def test_touches_leave_out_the_ground_and_the_robot_and_remember_what_was_not_the_target():
    now = [1.0]
    t = B.Touches("mobile_panda", HANDLE, lambda: now[0])
    t.on_contacts("panda_leftfinger", contact("mobile_panda::panda_leftfinger::c", HANDLE, (1, 2, 3)))
    t.on_contacts("panda_link7", contact("ground_plane::link::collision", "mobile_panda::panda_link7::c"))
    t.on_contacts("panda_link7", contact("mobile_panda::panda_link7::c", "mobile_panda::panda_link5::c"))
    assert [(l, o) for l, o, _ in t.current()] == [("panda_leftfinger", HANDLE)] and t.on_target() == {"panda_leftfinger"}
    assert t.current()[0][2] == pytest.approx([1, 2, 3])
    t.watch()
    t.on_contacts("panda_leftfinger", contact("mobile_panda::panda_leftfinger::c", HANDLE, depth=0.004))
    assert t.depth == 0.004                                                   # the handle's counts too
    t.on_contacts("panda_link7", contact(DOOR, "mobile_panda::panda_link7::c"))
    assert t.seen == {DOOR}
    now[0] = 1.2                                                              # nothing reported since: no longer touching
    assert t.current() == [] and t.on_target() == set()


def test_the_planner_plans_nothing_once_its_time_is_spent():
    planner = object.__new__(ArmPlanner)
    planner.planning_s, planner.limit_s = 30.0, 30.0
    assert planner.run("ompl_rrtc", goal=object()) is False


# ------------------------------------------------------------------ the takeover on a fake robot
class Sensors(B.Touches):
    """What the fake robot touches right now: [(link, collision, world point)]."""

    def __init__(self):
        super().__init__("mobile_panda", HANDLE, lambda: 1.0)
        self.touching = []

    def current(self):
        if self.seen is not None:
            self.seen.update(o for _, o, _ in self.touching if o != HANDLE)
        return list(self.touching)


class Robot(FakeRobot):
    """FakeRobot + what a correcting takeover needs: IK by the joint, a clock that runs, a streamed line, sensors. `grips`: how each
    squeeze ends (True: both fingers on the handle), `slips`: the pulls during which the grip is lost."""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.client = Clock()
        self.sensors, self.grips, self.slips, self.goals = Sensors(), [], [], []
        self.no_ik_here, self.stuck, self.planning_s, self.limit_s, self.last_error = False, False, 0.0, math.inf, None
        self.start_pose, self.commanded_t = self.pose, 1.0

    def end_episode(self): self.calls.append(("end",))
    def current(self, channel): return np.array([self.joints()[j] for j in self.case["arm_joints"]])

    def tcp_pose(self, q):
        T = self.T_grasp.copy()
        T[:3, 3] = self.tcp[:3]
        return np.linalg.inv(self.base()[0]) @ T

    def joints_at(self, seed, T):
        if self.stuck:
            return None
        self.goals.append(self.base()[0] @ T)
        return np.asarray(seed) + 0.01

    def play(self, channel, path):
        self.calls.append(("line",))
        self.tcp = np.append(self.goals[-1][:3, 3], 1.0)

    def ik(self, seed, T):
        self.calls.append(("ik",))
        return not (self.no_ik_here and self.pose == self.start_pose), ("goal", self.base()[0] @ T)

    def point(self, frame, in_frame):
        if frame.startswith("panda_") and frame != "panda_tcp":          # a link behind the TCP
            return np.linalg.inv(self.base()[0]) @ (self.tcp - np.append(0.05 * self.T_grasp[:3, 2], 0.0))
        return super().point(frame, in_frame)

    def move_hand(self, q, duration):
        super().move_hand(q, duration)
        if q == self.case["hand_squeeze"] and (self.grips.pop(0) if self.grips else True):
            self.sensors.touching = [(f, HANDLE, self.tcp[:3]) for f in ("panda_leftfinger", "panda_rightfinger")]
        elif q == self.case["hand_open"]:
            self.sensors.touching = []
        return 0

    def pulling(self):
        if self.slips and self.slips.pop(0):
            self.sensors.touching = []
        for _ in range(20):
            self.check()

    def run(self, planner, **kw):
        ok = super().run(planner, **kw)
        if planner == "pilz_circ":
            self.pulling()
        return ok


class Clock(FakeClient):
    def __init__(self):
        self.t = 1.0

    def now(self):
        self.t += 0.05
        return self.t


def takeover(**setting):
    """A CorrectFridgeDoor 3 cm short of the handle with its hand closed, `setting` on the fake robot."""
    S, plain = fake_robot("open_fridge_door", "mobile_panda")
    f = Robot(plain.pose, np.zeros(3))
    f.case, f.folded, f.shoulder, f.hand = plain.case, plain.folded, plain.shoulder, 0.0
    S.io = S.planner = f
    e = correct.CorrectFridgeDoor(S, f.sensors, Limits.of(specs.resolve(REPO / "specs", "open_fridge_door", assets=False)))
    f.T_grasp = e.grasp_at(e.T_h)
    f.tcp = np.append(G.back_off(f.T_grasp, 0.03)[:3, 3], 1.0)
    for key, value in setting.items():
        setattr(f, key, value)
    return S, f, e


def marks(notes, what):
    return [m for m in json.loads(notes) if m["what"] == what]


def pulls(f):
    return plans(f).count("pilz_circ")


@needs_assets
def test_a_takeover_holds_opens_backs_off_and_regrasps_from_where_the_robot_is():
    S, f, e = takeover()
    start = f.tcp.copy()
    notes, dropped = e.correct()
    assert dropped is None
    hand_open, line = ("hand", S.case["hand_open"]), ("line",)
    assert f.calls[0] == ("arm", correct.SETTLE_S) and f.calls.index(hand_open) < f.calls.index(line) < f.calls.index(("ik",))
    assert f.goals[11][:3, 3] - start[:3] == pytest.approx(-0.06 * f.T_grasp[:3, 2])          # straight back, away from the handle
    assert not [c for c in f.calls if c[0] == "drive_to"] and ("arm", 3.0) not in f.calls      # no fold, no drive
    kept = marks(notes, "kept")[0]
    assert (kept["route"], kept["regrasped"], kept["dropped"], kept["touched"]) == ("from_here", True, None, [])
    assert kept["backoff_m"] == pytest.approx(0.06, abs=1e-3) and marks(notes, "first_second")
    assert pulls(f) == 1 and f.calls[-1] == ("end",)


@needs_assets
def test_without_a_plan_from_here_it_folds_and_drives_and_says_so():
    S, f, e = takeover(no_ik_here=True)
    notes, dropped = e.correct()
    assert dropped == "folded and drove to reach the handle" and [c for c in f.calls if c[0] == "drive_to"]
    assert marks(notes, "kept")[0]["route"] == "fold_drive"


@needs_assets
def test_an_empty_grasp_is_never_pulled():
    S, f, e = takeover(grips=[False] * 3)
    notes, dropped = e.correct()
    assert dropped == "no regrasp" and pulls(f) == 0 and not [c for c in f.calls if c[0] == "segment"]
    assert len(marks(notes, "empty_grasp")) == 1 + correct.REGRASPS


@needs_assets
def test_a_grip_lost_in_the_pull_halts_it_and_is_regrasped():
    S, f, e = takeover(slips=[True])
    notes, dropped = e.correct()
    assert dropped.startswith("the expert lost the handle") and len(marks(notes, "lost_grip")) == 1 and pulls(f) == 2
    assert [c for c in f.calls if c[0] == "segment"] == [f.calls[-2]]                          # one orbit, with the bar held
    assert len(marks(notes, "open_hand")) == 2


@needs_assets
def test_a_hand_that_cannot_back_off_drops_the_clip():
    S, f, e = takeover(stuck=True)
    notes, dropped = e.correct()
    assert dropped.startswith("backed off 0.000 m") and marks(notes, "kept")[0]["regrasped"] is True


@needs_assets
def test_touching_anything_but_the_handle_after_the_back_off_drops_the_clip():
    S, f, e = takeover()
    squeeze = f.move_hand

    def bump(q, duration):
        squeeze(q, duration)
        if q == f.case["hand_squeeze"]:
            f.sensors.touching = f.sensors.touching + [("panda_link7", DOOR, f.tcp[:3])]
        return 0
    f.move_hand = bump
    assert e.correct()[1] == f"touched {DOOR} after the back-off"


@needs_assets
def test_a_contact_that_outlasts_the_first_back_off_is_moved_away_from():
    S, f, e = takeover()
    behind = f.tcp.copy() + np.append(0.02 * f.T_grasp[:3, 1], 0.0)          # beside the hand
    f.sensors.touching = [("panda_link7", DOOR, behind[:3])]
    play = f.play

    def clear_on_second(channel, path):
        play(channel, path)
        if sum(c == ("line",) for c in f.calls) == 2:
            f.sensors.touching = []
    f.play = clear_on_second
    moved = e.back.run()
    first, second = f.goals[11][:3, 3], f.goals[23][:3, 3]
    away = (second - first) / np.linalg.norm(second - first)
    assert away @ f.T_grasp[:3, 1] < -0.1 and away @ f.T_grasp[:3, 2] < -0.8 and moved > 0.1


@needs_assets
def test_a_door_left_ajar_is_planned_against_where_it_is():
    S, f, e = takeover(articulation=0.4)
    seen = []
    f.scene_boxes = lambda boxes, T_base, skip_link=None: seen.append(boxes)
    e.correct()
    closed = {b.name: b.T[:3, 3] for b in S.geometry.boxes}
    moved = {b.name: b.T[:3, 3] for b in seen[0]}
    assert np.linalg.norm(moved["top_door_handle"] - closed["top_door_handle"]) > 0.1
    assert moved["body_wall_left"] == pytest.approx(closed["body_wall_left"])
