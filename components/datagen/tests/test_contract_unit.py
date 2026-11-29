"""contract.py: the manifest check on a golden output (tests/data/contract_golden), the bag check on a synthetic bag
(the frozen topics, JPEG cameras at 30 Hz, /tf_static, the 30 Hz action series)."""
import json
import shutil
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from datagen import contract

GOLDEN = Path(__file__).parent / "data" / "contract_golden"
ARM, HAND, CMD, CAM = "/arm_controller/joint_trajectory", "/hand_controller/joint_trajectory", "/omni/cmd_vel", "/cam/image/compressed"
ARM_STATE, HAND_STATE = "/arm_controller/controller_state", "/hand_controller/controller_state"
EXPECTED = ["/clock", "/tf_static", ARM_STATE, HAND_STATE, ARM, HAND, CMD, "/w/model/r/link/l/sensor/contact/contact", CAM]
ROBOT = Path(__file__).resolve().parents[3] / "specs" / "robots"
CONTRACT = {                    # the shape of specs/robots/<r>/contract.yaml: observations, actions (one topic per channel), task
    "x-image": {"channel": {"topic": "/anchor/only"}},
    "observations": {"observation.images.cam": {"channel": {"topic": CAM, "type": "sensor_msgs/msg/CompressedImage"}}},
    "actions": {"action": [
        {"channel": {"topic": CMD, "type": "geometry_msgs/msg/TwistStamped"}, "select": ["twist.linear.x", "twist.angular.z"]},
        {"channel": {"topic": ARM, "type": "trajectory_msgs/msg/JointTrajectory"}, "select": ["position.j2", "position.j1"]},
        {"channel": {"topic": HAND, "type": "trajectory_msgs/msg/JointTrajectory"}, "select": ["position.f"]}]},
    "tasks": {"task": {"channel": {"topic": "/task/prompt"}}},
}


@pytest.fixture
def out(tmp_path):
    shutil.copytree(GOLDEN, tmp_path / "o")
    return tmp_path / "o"


def edit(out, name, f):
    p = out / name
    p.write_text(json.dumps(f(json.loads(p.read_text()))))


def test_the_golden_manifest_is_valid(out):
    assert contract.check_manifest(out) == []


@pytest.mark.parametrize("name, f, word", [
    ("manifest.json", lambda m: m.pop("created") and m, "created missing"),
    ("manifest.json", lambda m: m["episodes"][0].pop("datagen") and m, "datagen missing"),
    ("manifest.json", lambda m: m["episodes"][0].update(result="scene_0/nope.json") or m, "result scene_0/nope.json"),
    ("manifest.json", lambda m: m["episodes"][0].update(bag="scene_0") or m, "not a bag directory"),
    ("manifest.json", lambda m: m["episodes"][0].update(passed=False) or m, "passed differs"),
    ("manifest.json", lambda m: m["counts"].update(attempted=2) or m, "counts.attempted"),
    ("manifest.json", lambda m: m["episodes"][0].update(robot="other") or m, "robot 'other'"),
])
def test_a_broken_manifest_is_reported(out, name, f, word):
    edit(out, name, f)
    assert any(word in p for p in contract.check_manifest(out))


def test_a_missing_manifest_and_a_bad_instance_are_reported(out):
    (out / "scene_0" / "scene.yaml").write_text("name: kitchen_partnet\nmodels: {x: {model: nope}}\nrobot_start: 3\n")
    assert any(p.startswith("instance scene_0/scene.yaml") for p in contract.check_manifest(out))
    (out / "manifest.json").unlink()
    assert contract.check_manifest(out)[0].startswith("manifest.json")


# ------------------------------------------------------------------ bags
def twist(vx, wz=0.0):
    return NS(twist=NS(linear=NS(x=vx, y=0.0, z=0.0), angular=NS(z=wz)))


def point(*q, names=("j1", "j2")):
    return NS(joint_names=list(names), points=[NS(positions=list(q))])


def bag(cam_hz=30.0, drop=(), fmt="rgb8; jpeg compressed bgr8", span=2.0, action_hz=50.0):
    ts = [i * 0.001 for i in range(int(span * 1000))]
    act = [i / action_hz for i in range(int(span * action_hz))]
    times = {t: list(ts) for t in EXPECTED if "contact" not in t}
    times.update({CAM: [i / cam_hz for i in range(int(span * cam_hz))], ARM: act, HAND: act, CMD: act, "/task/prompt": [0.0]})
    msgs = {ARM: [point(0.1 * t, t) for t in act], HAND: [point(0.04, names=("f",)) for _ in act],
            CMD: [twist(0.2, 0.1) for _ in act], CAM: [NS(format=fmt)] * 5}
    types = {t: "T" for t in times if t not in drop}
    return types, times, msgs


def check(images=True, **kw):
    return contract.check_bag(*bag(**kw), EXPECTED, images, CONTRACT)


def test_a_good_bag_passes_and_reports_the_action_series():
    bad, rep = check()
    assert bad == [] and rep["camera_hz"] == {CAM: 30.0}
    assert rep["action"]["topic_hz"] == {CMD: 50.0, ARM: 50.0, HAND: 50.0}
    assert rep["action"]["dims"] == {CMD: [rep["action"]["n"], 2], ARM: [rep["action"]["n"], 2], HAND: [rep["action"]["n"], 1]}


def test_a_followjointtrajectory_style_bag_fails():
    # the old expert: goals leave no joint_trajectory messages; only the controllers' own controller_state (a diagnostic)
    for drop in ([ARM, HAND], [ARM], [HAND]):
        types, times, msgs = bag(drop=drop)
        for t in drop:
            times.pop(t), msgs.pop(t)
        bad = contract.check_bag(types, times, msgs, EXPECTED, True, CONTRACT)[0]
        assert all(f"topic {t} missing" in bad for t in drop), bad
        assert any("no action" in p for p in bad), bad


def test_a_contract_topic_in_the_bag_without_messages_fails_and_none_is_on_demand_but_contacts():
    types, times, msgs = bag()
    times[CMD], msgs[CMD] = [], []
    assert f"topic {CMD} has no messages" in contract.check_bag(types, times, msgs, EXPECTED, True, CONTRACT)[0]
    assert f"topic {CMD} missing" in check(drop=[CMD])[0]
    assert check(drop=["/task/prompt"])[0] == ["topic /task/prompt missing"]
    assert check(drop=["/clock"])[0] == ["topic /clock missing"]
    assert "topic /tf_static missing" in check(drop=["/tf_static"])[0]
    assert check()[0] == []                     # the contact topic is in EXPECTED and in no bag


def test_a_contract_topic_that_is_not_a_frozen_topic_is_required_too():
    types, times, msgs = bag()
    bad = contract.check_bag(types, times, msgs, [t for t in EXPECTED if t != ARM], True, CONTRACT)[0]
    assert bad == []                            # still required, and present
    del types[ARM]
    assert f"topic {ARM} missing" in contract.check_bag(types, times, msgs, [t for t in EXPECTED if t != ARM], True, CONTRACT)[0]


def test_the_action_must_be_streamed_at_30_hz_or_faster():
    assert any(f"action {ARM} streamed at 20.0 Hz" in p for p in check(action_hz=20.0)[0])
    assert check(action_hz=30.0)[0] == []


def test_non_finite_actions_and_selects_the_messages_lack_are_problems():
    types, times, msgs = bag()
    msgs[CMD][3] = twist(float("nan"))
    assert "action series has non-finite values" in contract.check_bag(types, times, msgs, EXPECTED, True, CONTRACT)[0]
    types, times, msgs = bag()
    msgs[HAND] = [point(0.04, names=("other",)) for _ in msgs[HAND]]
    assert any("do not match the contract's select" in p for p in contract.check_bag(types, times, msgs, EXPECTED, True, CONTRACT)[0])


def test_cameras_must_be_jpeg_at_about_30_hz():
    assert any("15.0 Hz" in p for p in check(cam_hz=15.0)[0])
    assert any("not JPEG" in p for p in check(fmt="rgb8")[0])
    assert check(images=False, cam_hz=15.0, fmt="rgb8")[0] == []


def test_a_contract_without_actions_is_a_problem():
    assert "the robot's contract has no action channels" in contract.check_bag(*bag(), EXPECTED, True, {"tasks": {}})[0]


def test_action_series_decodes_by_the_contracts_select_and_holds_the_last_message_at_any_age():
    acts = contract.channels(CONTRACT, "actions")
    times = {CMD: [1.0], ARM: [0.0, 1.0], HAND: [0.5]}
    msgs = {CMD: [twist(0.5, -0.1)], ARM: [point(1.0, 2.0), point(3.0, 4.0)], HAND: [point(0.02, names=("f",))]}
    grid, s = contract.action_series(acts, times, msgs, 0.0, 3.0)
    assert len(grid) == 90
    assert s[CMD][0].tolist() == [0.0, 0.0] and s[CMD][-1].tolist() == [0.5, -0.1]        # zeros first, then held for 2 s
    assert s[ARM][0].tolist() == [2.0, 1.0] and s[ARM][-1].tolist() == [4.0, 3.0]          # selected in the contract's order
    assert s[HAND][0, 0] == 0.0 and s[HAND][-1, 0] == 0.02


def test_contract_topics_skip_anchor_definitions_and_list_each_topic_once():
    assert contract.contract_topics(CONTRACT) == [CAM, CMD, ARM, HAND, "/task/prompt"]


@pytest.mark.parametrize("robot", sorted(p.name for p in ROBOT.iterdir() if (p / "contract.yaml").is_file()))
def test_the_shipped_contracts_name_the_topics_the_dataset_requires(robot):
    # datagen reads the topics the way components/dataset does (dataset.contract.topics): one file, one answer
    import importlib.util
    path = Path(contract.__file__).parents[3] / "dataset" / "src" / "dataset" / "contract.py"
    spec = importlib.util.spec_from_file_location("dataset_contract_under_test", path)
    dataset = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dataset)
    c = contract.load_contract(contract.REPO, robot)
    assert contract.contract_topics(c) == dataset.topics(c)
    acts = [a["topic"] for a in contract.channels(c, "actions")]
    assert acts and any(t.endswith("/joint_trajectory") for t in acts) and any(t.endswith("/cmd_vel") for t in acts)
