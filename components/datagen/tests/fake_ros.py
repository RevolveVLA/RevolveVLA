"""Stand-ins for the ROS pieces `plugins/moveit/robot_io.py` and `plugins/automoma/execute.py` import inside the client
container (rclpy and the message packages), so their stream logic runs on the host: `install(monkeypatch)` puts the fake
modules in `sys.modules`; `FakeClient` is the `SimClient` (sim time = a wall clock that starts at 1 s, results, a node
that records every message published, by topic)."""
import sys
import time
from types import ModuleType, SimpleNamespace as NS


class Msg:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class TwistStamped(Msg):
    def __init__(self):
        super().__init__(header=NS(stamp=None, frame_id=""), twist=NS(linear=NS(x=0.0, y=0.0, z=0.0), angular=NS(z=0.0)))


class JointTrajectory(Msg):
    def __init__(self):
        super().__init__(joint_names=[], points=[])


class JointTrajectoryPoint(Msg):
    def __init__(self, positions=(), time_from_start=None):
        super().__init__(positions=list(positions), time_from_start=time_from_start)


class Duration(Msg):
    def __init__(self, sec=0, nanosec=0):
        super().__init__(sec=sec, nanosec=nanosec)


def install(monkeypatch):
    mods = {"rclpy": {}, "geometry_msgs": {}, "geometry_msgs.msg": {"TwistStamped": TwistStamped}, "sensor_msgs": {},
            "sensor_msgs.msg": {"JointState": Msg}, "tf2_msgs": {}, "tf2_msgs.msg": {"TFMessage": Msg},
            "trajectory_msgs": {}, "trajectory_msgs.msg": {"JointTrajectory": JointTrajectory,
                                                           "JointTrajectoryPoint": JointTrajectoryPoint},
            "builtin_interfaces": {}, "builtin_interfaces.msg": {"Duration": Duration}}
    for name, attrs in mods.items():
        m = ModuleType(name)
        m.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, m)


class Pub:
    def __init__(self, log, topic):
        self.log, self.topic, self.fail = log, topic, None

    def publish(self, msg):
        if self.fail:
            raise self.fail
        self.log.setdefault(self.topic, []).append((time.monotonic(), msg))


class Node:
    def __init__(self):
        self.published, self.pubs = {}, {}

    def create_subscription(self, *a, **k):
        return None

    def create_publisher(self, typ, topic, depth):
        self.pubs[topic] = Pub(self.published, topic)
        return self.pubs[topic]

    def get_clock(self):
        return NS(now=lambda: NS(to_msg=lambda: None))


class FakeClient:
    def __init__(self):
        self.node, self.results, self.t0 = Node(), set(), time.monotonic() - 1.0

    def now(self) -> float:
        return time.monotonic() - self.t0

    def state(self):
        return {"phase": "approach"}
