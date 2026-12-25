"""The robot side of the MoveIt expert on a live sim (rclpy; imported inside the client container only): ground-truth base
pose, door / slide joint, ramped base segments on cmd_vel, and the arm and hand as single-point joint-trajectory messages on
the controllers' topics, all in sim time and through the controllers' interfaces (DATAGEN-v2.md 5). The recorded action is
what is streamed, so one thread publishes the base twist, the arm and the hand continuously at `motion.RATE_HZ` from the
start of an episode to its end: a move installs the reference the stream follows, between moves the last one is held. A
client that streams on its own (the automoma generator) starts its episode with `begin_episode(stream=False)`: no thread, and
`twist` publishes at once. It adds its subscriptions to the node of the `SimClient`, which is already spun by that client's
executor."""
from __future__ import annotations

import math
import threading
import time

import numpy as np

from . import motion, stream
from .geometry import rpy_matrix


class EpisodeOver(Exception):
    """The evaluator ended the episode (its result is out): nothing left to command."""


class Stopped(Exception):
    """The caller asked the expert to stop (a live recorder handing control back): halt cleanly where it is."""


class RobotIO:
    def __init__(self, client, robot: str, world: str, case: dict, joint_topic: tuple):
        """`case`: {arm_controller, arm_joints, hand_controller, hand_joint}; `joint_topic` = (model, joint) of the door /
        drawer (its position is `articulation`)."""
        import rclpy
        from geometry_msgs.msg import TwistStamped
        from sensor_msgs.msg import JointState
        from tf2_msgs.msg import TFMessage
        from trajectory_msgs.msg import JointTrajectory
        self.client, self.node, self.case = client, client.node, case
        self._rclpy, self._twist_type, self._jt_type = rclpy, TwistStamped, JointTrajectory
        self._lock = threading.Lock()
        self._pose, self._joints, self.articulation = None, {}, None
        self._twist, self._ref, self._thread, self._stop = (0.0, 0.0, 0.0), {}, None, threading.Event()   # the stream's state
        self._stream_error = None
        self.arm_trace, self._trace_until = [], 0.0      # (sim time, arm joints) while `record_arm` runs
        self.commanded_t = None                    # sim time the stream's first command of this episode was out
        self.stop = lambda: False                  # polled with the episode's result: True -> Stopped
        self._seen = set(client.results)           # results already there: the episode being driven is a new one
        model, joint = joint_topic
        self.node.create_subscription(TFMessage, f"/model/{robot}/pose", self._on_pose, 50)
        self.node.create_subscription(JointState, "/joint_states", self._on_joints, 50)
        self.node.create_subscription(JointState, f"/world/{world}/model/{model}/joint_state",
                                      lambda m: self._on_articulation(joint, m), 10)
        self.cmd = self.node.create_publisher(TwistStamped, "/omni_wheel_drive_controller/cmd_vel", 10)
        self.pubs = {c: self.node.create_publisher(JointTrajectory, f'/{case[f"{c}_controller"]}/joint_trajectory', 10)
                     for c in ("arm", "hand")}
        self.joint_names = {"arm": list(case["arm_joints"]), "hand": [case["hand_joint"]]}

    # --- subscriptions
    def _on_pose(self, m) -> None:
        t = m.transforms[-1].transform
        q = t.rotation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        with self._lock:
            self._pose = (t.translation.x, t.translation.y, t.translation.z, yaw)

    def _on_joints(self, m) -> None:
        with self._lock:
            self._joints = dict(zip(m.name, m.position))
            if (t := self.client.now()) <= self._trace_until:
                self.arm_trace.append((t, [self._joints[j] for j in self.case["arm_joints"] if j in self._joints]))

    def _on_articulation(self, joint, m) -> None:
        if joint in m.name:
            self.articulation = m.position[m.name.index(joint)]

    # --- state
    def begin_episode(self, stream: bool = True) -> None:
        """Results of earlier episodes no longer end this one. Starts the stream (`stream`): zero twists, the arm and the hand
        held where they are, until the expert moves them."""
        self._seen = set(self.client.results)
        self.end_episode()
        self._twist, self._stream_error, self.commanded_t = (0.0, 0.0, 0.0), None, None
        if not stream:
            return
        names = [j for c in self.joint_names for j in self.joint_names[c]]
        if not self.wait_for(lambda: all(j in self.joints() for j in names), 30):
            raise RuntimeError("no /joint_states of the arm and hand joints")
        now = self.joints()
        self._ref, self._stop = {c: _hold(np.array([now[j] for j in n])) for c, n in self.joint_names.items()}, threading.Event()
        self._thread = threading.Thread(target=self._stream, args=(self._stop,), daemon=True, name="moveit-stream")
        self._thread.start()

    def end_episode(self) -> None:
        """Stops the stream (the next episode starts its own) and leaves the base with one zero twist."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(5.0)
            self._thread = None
            self._publish_twist((0.0, 0.0, 0.0))

    def record_arm(self, window_s: float) -> None:
        """Keep the arm's joint states of the next `window_s` sim seconds in `arm_trace` (a new trace)."""
        with self._lock:
            self.arm_trace, self._trace_until = [], self.client.now() + window_s

    def check(self) -> None:
        """EpisodeOver once the evaluator published the result of the episode being driven; Stopped when `stop()` says so;
        RuntimeError when the stream thread died (the episode would run on with no action)."""
        if set(self.client.results) - self._seen:
            raise EpisodeOver()
        if self.stop():
            raise Stopped()
        if self._thread is not None and not self._thread.is_alive() and not self._stop.is_set():
            raise RuntimeError(f"the action stream stopped: {self._stream_error or 'its thread ended'}")

    def phase(self):
        s = self.client.state()
        return s["phase"] if s else None

    def base(self):
        """-> (4x4 world pose of base_footprint, (x, y, yaw)) from the gz ground truth."""
        self.wait_for(lambda: self._pose is not None, 10)
        with self._lock:
            x, y, z, yaw = self._pose
        return rpy_matrix(x, y, z, 0, 0, yaw), (x, y, yaw)

    def joints(self) -> dict:
        with self._lock:
            return dict(self._joints)

    def point(self, frame: str, in_frame: str) -> np.ndarray:
        """`frame`'s origin in `in_frame` (tf of the sim's robot_state_publisher), homogeneous."""
        tr = self.client.tf.lookup_transform(in_frame, frame, self._rclpy.time.Time(),
                                             timeout=self._rclpy.duration.Duration(seconds=2)).transform.translation
        return np.array([tr.x, tr.y, tr.z, 1.0])

    # --- waiting, in sim time
    def wait(self, sim_s: float, wall_s: float = 120.0) -> None:
        w0 = time.time()
        while self.client.now() == 0.0 and time.time() - w0 < wall_s:      # no /clock yet
            time.sleep(0.005)
        t0 = self.client.now()
        while self.client.now() - t0 < sim_s and time.time() - w0 < wall_s:
            self.check()
            time.sleep(0.005)

    def wait_for(self, pred, wall_s: float) -> bool:
        w0 = time.time()
        while not pred() and time.time() - w0 < wall_s:
            time.sleep(0.02)
        return pred()

    # --- the stream
    def _stream(self, stop: threading.Event) -> None:
        """Publishes the twist and the arm and hand references at `motion.RATE_HZ` in sim time until `stop`."""
        dt = 1.0 / motion.RATE_HZ
        try:
            nxt = 0.0
            while not stop.is_set():
                t = self.client.now()
                if t == 0.0 or t < nxt:                     # no /clock yet, or not yet time for the next tick
                    time.sleep(0.002)
                    continue
                nxt = t + dt if t > nxt + 5 * dt else nxt + dt        # a stall is not made up for
                with self._lock:
                    twist, refs = self._twist, {c: f(t) for c, f in self._ref.items()}
                self._publish_twist(twist)
                for c, q in refs.items():
                    self._publish_point(c, q)
                if self.commanded_t is None:
                    self.commanded_t = self.client.now()
        except Exception as e:                              # `check` raises it in the expert: the episode has no action
            import sys
            import traceback
            traceback.print_exc(file=sys.stderr)
            self._stream_error = f"{type(e).__name__}: {e}"

    def _publish_twist(self, v) -> None:
        m = self._twist_type()
        m.header.stamp = self.node.get_clock().now().to_msg()
        m.header.frame_id = "base_footprint"
        m.twist.linear.x, m.twist.linear.y, m.twist.angular.z = (float(c) for c in v)
        self.cmd.publish(m)

    def _publish_point(self, channel: str, q) -> None:
        """One single-point JointTrajectory (zero header stamp: "start now") reaching `q` in `stream.LEAD_S`."""
        from builtin_interfaces.msg import Duration
        from trajectory_msgs.msg import JointTrajectoryPoint
        m = self._jt_type()
        m.joint_names = self.joint_names[channel]
        m.points = [JointTrajectoryPoint(positions=[float(x) for x in q],
                                         time_from_start=Duration(sec=0, nanosec=int(stream.LEAD_S * 1e9)))]
        self.pubs[channel].publish(m)

    # --- base
    def twist(self, v) -> None:
        """The twist the stream publishes from now on (without a stream: published now)."""
        with self._lock:
            self._twist = tuple(float(c) for c in v)
        if self._thread is None:
            self._publish_twist(self._twist)

    def segment(self, direction, amount: float, rate: float) -> None:
        """A ramped constant body twist `direction` x peak rate covering `amount` (m or rad), then zero twists."""
        peak, total = motion.profile(amount, rate)
        t0 = self.client.now()
        try:
            while (t := self.client.now() - t0) < total:
                self.check()
                self.twist(motion.ramp(t, total) * peak * np.asarray(direction))
                self.wait(1.0 / motion.RATE_HZ)
            for _ in range(5):
                self.twist((0.0, 0.0, 0.0))
                self.wait(1.0 / motion.RATE_HZ)
        except (EpisodeOver, Stopped):
            self.twist((0.0, 0.0, 0.0))
            raise

    def drive_to(self, goal_xy, yaw_goal: float, v: float, w: float) -> None:
        """Open loop to a world pose: rotate to `yaw_goal` (w rad/s), then translate straight to `goal_xy` (v m/s)."""
        self.segment(*motion.rotation(self.base()[1][2], yaw_goal, w))
        self.segment(*motion.translation(self.base()[1], goal_xy, v))

    # --- arm and hand
    def play(self, channel: str, path: stream.Path) -> float | None:
        """Follows `path` (the arm or hand joints over time) on the stream, then holds its end; returns once the controller has
        had `stream.SETTLE_S` to reach it. Each streamed point is the path `stream.LEAD_S` ahead, which it reaches in that time.
        -> the tracking error left at that moment. The stream publishes a reference and no controller result comes back, so
        this is the only evidence that the arm reached where the recorded action says it was sent."""
        t0 = self.client.now()
        with self._lock:
            self._ref[channel] = lambda now: path.at(now - t0 + stream.LEAD_S)
        self.wait(path.duration + stream.SETTLE_S)
        with self._lock:
            self._ref[channel] = _hold(path.at(path.duration))
        return self.tracking_error(channel)

    def tracking_error(self, channel: str) -> float | None:
        """How far the channel's joints are from the reference the stream holds them at [rad]: the largest absolute
        difference over its joints. None while a joint has no /joint_states yet, so the expert's log stays valid JSON."""
        want, have = self.current(channel), self.joints()
        errors = [abs(float(w) - have[j]) for w, j in zip(want, self.joint_names[channel]) if j in have]
        return max(errors) if errors else None

    def current(self, channel: str) -> np.ndarray:
        """Where the stream holds (or is moving) the arm or the hand now."""
        with self._lock:
            return np.asarray(self._ref[channel](self.client.now()))

    def follow(self, trajectory) -> float | None:
        """A planned `trajectory_msgs/JointTrajectory` for the arm, time-sampled onto the stream (never a goal: DATAGEN-v2.md 5.2).
        It starts from the reference held now, not from the measured joints it was planned from: the recorded action does not
        step by the controller's tracking error."""
        path = stream.from_points(trajectory.points, trajectory.joint_names, self.case["arm_joints"])
        return self.play("arm", path.starting_from(self.current("arm")))

    def move_arm(self, q, duration: float) -> float | None:
        return self.play("arm", stream.min_jerk(self.current("arm"), q, duration))

    def move_hand(self, q: float, duration: float) -> float | None:
        return self.play("hand", stream.min_jerk(self.current("hand"), [q], duration))


def _hold(q):
    q = np.asarray(q, dtype=float)
    return lambda now: q
