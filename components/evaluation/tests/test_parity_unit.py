"""Train/inference parity: the layout of state, action and images at inference must match the dataset's, which Rosetta builds
from specs/robots/mobile_panda/contract.yaml (sources in listed order, each source's `select` in order)."""
import random
from pathlib import Path

import numpy as np
import pytest
import yaml

from evaluation import policy_contract as PC
from evaluation import served as S

SPEC = yaml.safe_load((Path(__file__).resolve().parents[3] / "specs/robots/mobile_panda/contract.yaml").read_text())
ODOM, JOINTS = SPEC["observations"]["observation.state"]
CMD, ARM, HAND = SPEC["actions"]["action"]
joint = lambda sel: [s.removeprefix("position.") for s in sel]              # noqa: E731
STATE_JOINTS, ARM_JOINTS, HAND_JOINT = joint(JOINTS["select"]), joint(ARM["select"]), joint(HAND["select"])[0]
# Safety limits (lo, hi) per action slot, in the yaml's order: base twist, arm, finger.
PANDA = {"panda_joint1": (-2.8973, 2.8973), "panda_joint2": (-1.7628, 1.7628), "panda_joint3": (-2.8973, 2.8973),
         "panda_joint4": (-3.0718, -0.0698), "panda_joint5": (-2.8973, 2.8973), "panda_joint6": (-0.0175, 3.7525),
         "panda_joint7": (-2.8973, 2.8973), "panda_finger_joint1": (-0.04, 0.04)}      # Franka Emika Panda datasheet
LIMITS = [(-0.3, 0.3), (-0.3, 0.3), (-0.6, 0.6)] + [PANDA[j] for j in ARM_JOINTS + [HAND_JOINT]]
# Distinct in-limit values, float32-exact so equality is exact whatever dtype comes back.
IN_LIMIT = [float(np.float32(lo + (hi - lo) * (0.2 + 0.05 * i) if i > 2 else 0.05 * (i + 1) * (-1) ** i))
            for i, (lo, hi) in enumerate(LIMITS)]


def flat(contract, vec):
    twist_out, pos = (lambda r: (r[1], r[0]))(contract.action(vec))
    return np.concatenate([twist_out, pos[contract.arm_controller], pos[contract.hand_controller]])


@pytest.fixture(scope="module")
def contract():
    return PC.load("mobile_panda")


def state_inputs():
    twist = [1.0, 2.0, 3.0]
    joints = {n: 10.0 + i for i, n in enumerate(STATE_JOINTS)}
    joints.update({"wheel_fl": 100.0, "wheel_fr": 101.0, "wheel_rl": 102.0, "wheel_rr": 103.0, "panda_finger_joint2": 104.0})
    items = list(joints.items())
    random.Random(0).shuffle(items)
    expected = np.array(twist + [10.0 + i for i in range(len(STATE_JOINTS))], dtype=np.float32)
    return twist, dict(items), expected


def test_parity_state_layout(contract):                                     # point 1: state slot order
    twist, joints, expected = state_inputs()
    assert contract.state_dim == len(expected) == len(ODOM["select"]) + len(JOINTS["select"])
    out = contract.state(twist, joints)
    assert out.dtype == np.float32 and out.shape == (contract.state_dim,)
    assert np.array_equal(out, expected)


def test_parity_action_roundtrip(contract):                                 # point 2: recorded action decodes to itself
    assert contract.action_dim == len(IN_LIMIT)
    assert (contract.arm_controller, contract.hand_controller) == (
        ARM["channel"]["topic"].split("/")[1], HAND["channel"]["topic"].split("/")[1])
    assert list(contract.arm_joints) == ARM_JOINTS and contract.hand_joint == HAND_JOINT
    assert np.array_equal(flat(contract, IN_LIMIT), np.array(IN_LIMIT))


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("slot", range(len(LIMITS)))
def test_parity_action_limits(contract, slot, sign):                        # point 3: one channel clipped, others untouched
    vec = list(IN_LIMIT)
    vec[slot] = sign * 10.0
    out = flat(contract, vec)
    assert out[slot] == pytest.approx(LIMITS[slot][sign > 0], abs=1e-6)
    others = np.arange(len(vec)) != slot
    assert np.array_equal(out[others], np.array(IN_LIMIT)[others])


def encode_sim_jpeg(cv2, rgb):
    ok, buf = cv2.imencode(".jpg", rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])  # "rgb8; jpeg compressed bgr8"
    assert ok
    return buf.tobytes()


@pytest.mark.parametrize("size", [None, 240])
def test_parity_state_and_image_through_observer(contract, size):           # points 1 and 4: observer state, channel order
    cv2 = pytest.importorskip("cv2")
    y, x = np.mgrid[0:480, 0:480]
    rgb = np.stack([x * 255 // 479, y * 255 // 479, 40 + (x + y) // 48], axis=-1).astype(np.uint8)
    twist, joints, expected = state_inputs()
    obs = S.Observer(contract, image_size=size)
    for sim_name in contract.cameras.values():
        obs.feed_image(sim_name, encode_sim_jpeg(cv2, rgb))
    obs.feed_joints(list(joints), list(joints.values()))
    obs.feed_twist(*twist)
    images, state = obs.observe()
    assert np.array_equal(state, expected)
    assert set(images) == set(contract.cameras)
    want = rgb if size is None else cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    for img in images.values():
        assert img.dtype == np.uint8 and img.shape == want.shape == (size or 480, size or 480, 3)
        assert np.abs(img.astype(int) - want).max() <= 12
        assert np.abs(img.astype(int) - want[..., ::-1]).mean() > 50        # a swapped R/B would fail the line above
