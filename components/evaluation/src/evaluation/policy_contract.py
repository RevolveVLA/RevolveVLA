"""What a served checkpoint's observation and action vectors mean on a robot of the new simulator (plain numpy and yaml, no ROS).

The robot's Rosetta contract (`specs/robots/<robot>/contract.yaml`) is the one definition the dataset was built with, so the
policy client reads the same file: the checkpoint reads the state `[base twist (vx, vy, wz), the contract's joints]` and the
cameras `observation.images.<name>`, and writes the action `[base twist, arm joint targets, hand target]`. The base twist goes to
the omni controller's `cmd_vel`, the arm and hand targets to the joint trajectory controllers (single-point trajectories at 30 Hz,
DATAGEN-v2.md 5.2). The contract names no limits, so those are kept here per robot (a checkpoint is not trusted with a limit)."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import yaml

TWIST = 3
IMAGE_KEY = "observation.images."
CAMERA_TOPIC = re.compile(r"^/(?P<camera>[^/]+)/image/compressed$")
TRAJECTORY_TOPIC = re.compile(r"^/(?P<controller>[^/]+)/joint_trajectory$")
ODOM_TWIST = ["twist.twist.linear.x", "twist.twist.linear.y", "twist.twist.angular.z"]
CMD_TWIST = ["twist.linear.x", "twist.linear.y", "twist.angular.z"]


@dataclass(frozen=True)
class Contract:
    robot: str
    cameras: Mapping[str, str]                  # the checkpoint's camera name -> the sim's camera (topic /<camera>/image/compressed)
    odom: str                                   # nav_msgs/Odometry: its twist is the state's base twist
    state_joints: Sequence[str]                 # the state's joints after the twist, in the checkpoint's order
    arm_controller: str
    arm_joints: Sequence[str]
    hand_controller: str
    hand_joint: str                             # the actuated hand joint: the action's last entry
    arm_limits: Sequence[tuple[float, float]]   # the actions are clipped to these
    hand_limits: tuple[float, float]
    twist_limits: tuple[float, float, float]    # |vx|, |vy|, |wz|

    @property
    def state_dim(self) -> int:
        return TWIST + len(self.state_joints)

    @property
    def action_dim(self) -> int:
        return TWIST + len(self.arm_joints) + 1

    @property
    def joints(self) -> dict[str, list[str]]:
        """Joint names by trajectory controller, as the streamer publishes them."""
        return {self.arm_controller: list(self.arm_joints), self.hand_controller: [self.hand_joint]}

    def fit(self, health: Mapping) -> str | None:
        """Why the checkpoint a policy service reports (its /health: `cameras`, `state_dim`, `action_dim`) does not fit this
        contract, None when it does. A checkpoint trained on other camera names or widths would pass its warm-up and then
        fail every request."""
        problems = [f"{what} {have} where the contract has {want}" for what, have, want in (
            ("cameras", sorted(health.get("cameras") or ()), sorted(self.cameras)),
            ("state_dim", health.get("state_dim"), self.state_dim),
            ("action_dim", health.get("action_dim"), self.action_dim)) if have != want]
        return "; ".join(problems) or None

    def state(self, twist: Sequence[float], joints: Mapping[str, float]) -> np.ndarray:
        """The state vector from the odometry twist and the joint states by name."""
        return np.array([*twist, *(joints[j] for j in self.state_joints)], dtype=np.float32)

    def action(self, a: Sequence[float]) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """One action vector as (positions by controller, base twist), limited; ValueError on a wrong size or a non-finite value."""
        a = np.asarray(a, dtype=np.float64)
        if a.shape != (self.action_dim,) or not np.isfinite(a).all():
            raise ValueError(f"action of shape {a.shape} (want {self.action_dim}) or with non-finite values: {a}")
        lim = np.array(self.twist_limits)
        arm = np.clip(a[TWIST:-1], *np.array(self.arm_limits).T)
        return ({self.arm_controller: arm, self.hand_controller: np.clip(a[-1:], *self.hand_limits)},
                np.clip(a[:TWIST], -lim, lim))


# Franka Emika Panda's joint ranges; the hand: 0.04 open, a goal past closed squeezes (DATAGEN-v2.md 5.2)
PANDA_ARM_LIMITS = ((-2.8973, 2.8973), (-1.7628, 1.7628), (-2.8973, 2.8973), (-3.0718, -0.0698), (-2.8973, 2.8973),
                    (-0.0175, 3.7525), (-2.8973, 2.8973))
LIMITS = {"mobile_panda": dict(arm_limits=PANDA_ARM_LIMITS, hand_limits=(-0.04, 0.04), twist_limits=(0.3, 0.3, 0.6))}


def _selects(sources, topic_type: str) -> list[tuple[str, list[str]]]:
    """[(topic, select)] of a contract key's sources of one message type."""
    return [(s["channel"]["topic"], list(s["select"])) for s in sources if s["channel"]["type"].endswith(topic_type)]


def parse(data: Mapping, limits: Mapping | None = None) -> Contract:
    """The `Contract` of a loaded contract.yaml; ValueError for a contract this client cannot drive (what it expects: state =
    the odometry twist then joint positions; action = a TwistStamped `cmd_vel`, an arm and a one-joint hand trajectory)."""
    robot = data["robot_type"]
    if (limits := limits or LIMITS.get(robot)) is None:
        raise ValueError(f"no safety limits for robot {robot!r} (known: {sorted(LIMITS)})")
    try:
        cameras = {k.removeprefix(IMAGE_KEY): CAMERA_TOPIC.fullmatch(v["channel"]["topic"])["camera"]
                   for k, v in data["observations"].items() if k.startswith(IMAGE_KEY)}
        state = data["observations"]["observation.state"]
        odom = _selects(state, "Odometry")
        joints = _selects(state, "JointState")
        action = data["actions"]["action"]
        cmd = _selects(action, "TwistStamped")
        trajectories = _selects(action, "JointTrajectory")
        (odom_topic, odom_select), (_, state_select) = odom[0], joints[0]
        arm, hand = trajectories
        if odom_select != ODOM_TWIST or cmd[0][1] != CMD_TWIST or len(hand[1]) != 1 or len(state) != 2:
            raise ValueError("unexpected selects")
        prefix = "position."
        if not all(j.startswith(prefix) for j in (*state_select, *arm[1], *hand[1])):
            raise ValueError("a joint select that is not a position")
        arm_c, hand_c = (TRAJECTORY_TOPIC.fullmatch(t)["controller"] for t in (arm[0], hand[0]))
        return Contract(robot, cameras, odom_topic, [j.removeprefix(prefix) for j in state_select], arm_c,
                        [j.removeprefix(prefix) for j in arm[1]], hand_c, hand[1][0].removeprefix(prefix),
                        **limits)
    except (KeyError, IndexError, TypeError, ValueError) as e:
        raise ValueError(f"contract of robot {robot!r}: this client cannot drive it ({type(e).__name__}: {e}); it expects "
                         "the state = odometry twist then joint positions, the action = cmd_vel then an arm and a one-joint hand "
                         "trajectory") from e


def load(robot: str, specs_dir: Path | None = None) -> Contract:
    """The contract of `robot` from `<specs>/robots/<robot>/contract.yaml` (default: the repo's specs/)."""
    if specs_dir is None:
        from revolve_common.sim_session import REPO
        specs_dir = REPO / "specs"
    path = Path(specs_dir) / "robots" / robot / "contract.yaml"
    if not path.is_file():
        raise ValueError(f"no contract for robot {robot!r}: {path} does not exist")
    return parse(yaml.safe_load(path.read_text()))
