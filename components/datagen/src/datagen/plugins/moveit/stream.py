"""Pure arm motion of the MoveIt expert: what `RobotIO` streams. The recorded action is the streamed
`/<controller>/joint_trajectory` points (DATAGEN-v2.md 5.2, 5.3), so a planned trajectory is time-sampled, not executed as a
FollowJointTrajectory goal. Nothing here knows ROS; a trajectory is given as plain lists.

A `Path` is a joint-space reference over time: `at(t)` -> the joint values `t` seconds after its start (clamped to its ends),
`duration`. Planned trajectories (`from_points`) are interpolated between their waypoints (cubic Hermite when the planner
gave velocities, else linear); a point-to-point move (`min_jerk`) is a quintic ease from one pose to the other."""
from __future__ import annotations

import numpy as np

LEAD_S = 0.1            # each streamed point asks the controller to reach the reference this far ahead (the contract test's value)
SETTLE_S = 0.2          # after a move's last reference: the controller's lag, before the expert reads the arm
BLEND_S = 0.5           # a planned path that starts off the held reference closes the gap over this long


class Path:
    def __init__(self, times, positions, velocities=None):
        self.t = np.asarray(times, dtype=float)
        self.q = np.asarray(positions, dtype=float)
        self.v = None if velocities is None else np.asarray(velocities, dtype=float)
        self.offset, self.blend_s = 0.0, 0.0
        if len(self.t) == 0 or self.q.shape[0] != len(self.t) or np.any(np.diff(self.t) < 0):
            raise ValueError("a path needs at least one waypoint, positions for each, and times that do not go back")

    @property
    def duration(self) -> float:
        return float(self.t[-1])

    def starting_from(self, q, blend_s: float = BLEND_S) -> "Path":
        """The same path, but at its start at `q` (the reference held when it begins): the gap to its first waypoint is
        closed linearly over `blend_s` (at most the path's duration), so a consumer sees no step."""
        self.offset, self.blend_s = np.asarray(q, dtype=float) - self.q[0], min(blend_s, self.duration)
        return self

    def at(self, t: float) -> np.ndarray:
        q = self._at(t)
        if self.blend_s <= 0.0:
            return q
        return q + self.offset * max(0.0, 1.0 - max(t, 0.0) / self.blend_s)

    def _at(self, t: float) -> np.ndarray:
        if t <= self.t[0]:
            return self.q[0].copy()
        if t >= self.t[-1]:
            return self.q[-1].copy()
        i = int(np.searchsorted(self.t, t, side="right")) - 1
        h = self.t[i + 1] - self.t[i]
        u = (t - self.t[i]) / h
        if self.v is None:
            return (1 - u) * self.q[i] + u * self.q[i + 1]
        h00, h10, h01, h11 = 2 * u**3 - 3 * u**2 + 1, u**3 - 2 * u**2 + u, -2 * u**3 + 3 * u**2, u**3 - u**2
        return h00 * self.q[i] + h10 * h * self.v[i] + h01 * self.q[i + 1] + h11 * h * self.v[i + 1]


def from_points(points, joint_names, order) -> Path:
    """A planned trajectory (`trajectory_msgs/JointTrajectory`-like: `.points` with `time_from_start`, `positions` and
    maybe `velocities`; `joint_names`) as a Path over the joints in `order` (the controller's joint order)."""
    cols = [list(joint_names).index(j) for j in order]
    t = [p.time_from_start.sec + p.time_from_start.nanosec * 1e-9 for p in points]
    q = [[p.positions[c] for c in cols] for p in points]
    v = [[p.velocities[c] for c in cols] for p in points] if all(len(p.velocities) == len(joint_names) for p in points) else None
    return Path(t, q, v)


def min_jerk(q0, q1, duration: float) -> Path:
    """A rest-to-rest move from `q0` to `q1` in `duration` s: the quintic ease 10u^3 - 15u^4 + 6u^5, sampled finely enough
    that the Hermite interpolation of `Path` follows it."""
    q0, q1 = np.asarray(q0, dtype=float), np.asarray(q1, dtype=float)
    n = max(2, int(np.ceil(duration * 50)) + 1)
    u = np.linspace(0.0, 1.0, n)
    s, ds = 10 * u**3 - 15 * u**4 + 6 * u**5, (30 * u**2 - 60 * u**3 + 30 * u**4) / max(duration, 1e-9)
    d = q1 - q0
    return Path(u * duration, q0 + s[:, None] * d, ds[:, None] * d)
