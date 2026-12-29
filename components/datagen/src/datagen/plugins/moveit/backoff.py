"""Getting the hand out of where it is without the planner, which refuses a start state in collision: a straight Cartesian line,
IK by IK seeded with the step before, streamed as it is; and what the robot's links are touching (the gz contact sensors)."""
from __future__ import annotations

import math

import numpy as np

from . import stream

STEP_M = 0.005              # between two IK points of the line
MAX_JOINT_STEP = 0.1        # [rad] between two of them: an IK branch jump ends the line
STREAM_STEP = 0.05          # [rad]: the most a 30 Hz step of the streamed line moves a joint
MIN_S = 1.0                 # the shortest a line is streamed over
TRIES = 3
SWING_S = 0.5               # an arm stopped by a contact swings about its held pose for a second or more, a period is about this


def line(ik, q, T, direction, distance: float) -> list:
    """Joint waypoints of the TCP going from `T` (the pose at the joints `q`) `distance` m along the unit `direction`: it ends
    early at the first pose without an IK solution close to the one before. `ik(seed, T)` -> joints or None."""
    qs = [np.asarray(q, dtype=float)]
    n = max(1, math.ceil(distance / STEP_M))
    for k in range(1, n + 1):
        goal = np.array(T)
        goal[:3, 3] = goal[:3, 3] + np.asarray(direction) * distance * k / n
        q = ik(qs[-1], goal)
        if q is None or np.max(np.abs(q - qs[-1])) > MAX_JOINT_STEP:
            break
        qs.append(np.asarray(q, dtype=float))
    return qs


def path(qs) -> stream.Path:
    """The waypoints as a rest-to-rest path (quintic ease), slow enough for STREAM_STEP."""
    qs = np.asarray(qs, dtype=float)
    total = float(np.abs(np.diff(qs, axis=0)).max(axis=1).sum())
    duration = max(MIN_S, 1.875 * total / (STREAM_STEP * 30))           # 1.875: the ease's peak over its mean speed
    u = np.linspace(0.0, 1.0, int(duration * 50) + 2)
    at = (10 * u**3 - 15 * u**4 + 6 * u**5) * (len(qs) - 1)
    return stream.Path(u * duration, np.column_stack([np.interp(at, range(len(qs)), c) for c in qs.T]))


class Touches:
    """What the robot's links touch (the ground and the robot itself left out), and since `watch()` what of it was not the
    collision `allowed` (the task's target)."""
    WINDOW_S = 0.1          # a contact counts this long after its stamp (the sensors publish only while touching)

    def __init__(self, robot: str, allowed: str, now):
        self.robot, self.allowed, self.now = robot, allowed, now
        self.latest = {}            # (link, other collision) -> (time, contact point in the world)
        self.seen = None            # the other collisions touched since `watch()`
        self.depth = 0.0            # the deepest penetration since `watch()` [m], the allowed collision included

    def subscribe(self, node, world: str, links) -> None:
        from ros_gz_interfaces.msg import Contacts
        for link in links:
            node.create_subscription(Contacts, f"/world/{world}/model/{self.robot}/link/{link}/sensor/contact/contact",
                                     lambda m, link=link: self.on_contacts(link, m), 50)

    def on_contacts(self, link: str, msg) -> None:
        at = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9     # not the arrival: queued messages arrive late
        for c in msg.contacts:
            if self.seen is not None:
                self.depth = max(self.depth, max(c.depths, default=0.0))
            a, b = c.collision1.name, c.collision2.name
            other = b if a.split("::")[0] == self.robot else a
            if other.split("::")[0] in (self.robot, "ground_plane"):
                continue
            p = c.positions[0] if c.positions else None
            self.latest[link, other] = at, None if p is None else np.array([p.x, p.y, p.z])
            if other != self.allowed and self.seen is not None:
                self.seen.add(other)

    def current(self) -> list:
        """[(link, collision, point)] touched now."""
        since = self.now() - self.WINDOW_S
        return [(link, other, p) for (link, other), (t, p) in list(self.latest.items()) if t >= since]

    def on_target(self) -> set:
        """The links touching the allowed collision now."""
        return {link for link, other, _ in self.current() if other == self.allowed}

    def watch(self) -> None:
        self.seen, self.depth = set(), 0.0


class BackOff:
    """The hand `distance` m back along its own approach axis (the TCP's +z); while something (the target too: a finger can
    hook it) is still touched, `distance` m away from that; free, but with less than `enough` m of the retreat made (getting away
    can undo some of it), the rest of the retreat. At most TRIES moves."""

    def __init__(self, io, planner, touches: Touches, case: dict, frames: dict, distance: float, enough: float = 0.0):
        self.enough = enough
        self.io, self.planner, self.touches, self.case, self.frames, self.distance = io, planner, touches, case, frames, distance

    def tcp(self) -> np.ndarray:
        """The TCP in the world."""
        return (self.io.base()[0] @ self.io.point(self.frames["tcp"], self.frames["base"]))[:3]

    def held_at(self) -> np.ndarray:
        """Where the hand is held: the TCP averaged over SWING_S, not one moment of a swing."""
        seen = [self.tcp()]
        for _ in range(round(SWING_S / 0.02)):
            self.io.wait(0.02, wall_s=5)                # a stopped clock is not waited for
            seen.append(self.tcp())
        return np.mean(seen, axis=0)

    def away(self, touching, default) -> np.ndarray:
        """The unit direction (base frame) from the touched points to the links touching them."""
        T_inv = np.linalg.inv(self.io.base()[0])
        total = np.zeros(3)
        for link, _, point in touching:
            if point is None:
                continue
            v = self.io.point(link, self.frames["base"])[:3] - (T_inv @ np.append(point, 1.0))[:3]
            total += v / max(np.linalg.norm(v), 1e-9)
        norm = np.linalg.norm(total)
        return total / norm if norm > 1e-6 else default

    def run(self, mark=lambda what, **kw: None) -> float:
        """-> how far the TCP got back from where it was, along the retreat (the approach axis it had) [m]."""
        start, retreat, moved = self.held_at(), None, 0.0
        for attempt in range(TRIES):
            joints = self.io.joints()
            q = [joints[j] for j in self.case["arm_joints"]]
            T = self.planner.tcp_pose(q)
            if retreat is None:
                retreat = -self.io.base()[0][:3, :3] @ T[:3, 2]
            touching = self.touches.current()
            direction, distance = -T[:3, 2], self.distance
            if attempt and touching:
                direction = self.away(touching, direction)
            elif attempt:
                if moved >= self.enough:
                    break
                direction, distance = self.io.base()[0][:3, :3].T @ retreat, self.distance - moved
            qs = line(self.planner.joints_at, q, T, direction, distance)
            if len(qs) > 1:
                self.io.play("arm", path(qs).starting_from(self.io.current("arm")))
            moved = float((self.held_at() - start) @ retreat)       # it may still swing
            mark("back_off", touching=sorted({c[1] for c in touching}), points=len(qs) - 1,
                 moved_m=round(moved, 4),
                 still_touching=sorted({c[1] for c in self.touches.current()}))
            if not self.touches.current() and moved >= self.enough:
                break
        return round(moved, 4) + 0.0          # never -0.0
