"""plugins/moveit/robot_io.py on fake ROS (tests/fake_ros.py): the stream that makes the recorded action (DATAGEN-v2.md 5.2):
cmd_vel, arm and hand published continuously from the start of an episode to its end, moves that follow a reference, a dead
stream that the expert notices, a stream that ends cleanly, and the no-stream mode the automoma generator uses."""
import time
from types import SimpleNamespace as NS

import numpy as np
import pytest

import fake_ros
from datagen.plugins.moveit import motion, stream
from datagen.plugins.moveit.robot_io import EpisodeOver, RobotIO

CASE = {"arm_controller": "arm_ctl", "hand_controller": "hand_ctl", "arm_joints": ["j1", "j2"], "hand_joint": "f"}
ARM, HAND, CMD = "/arm_ctl/joint_trajectory", "/hand_ctl/joint_trajectory", "/omni_wheel_drive_controller/cmd_vel"
Q0 = [0.3, -0.2]


@pytest.fixture
def io(monkeypatch):
    fake_ros.install(monkeypatch)
    client = fake_ros.FakeClient()
    r = RobotIO(client, "robot", "world", CASE, ("model", "joint"))
    r._on_joints(NS(name=["j1", "j2", "f"], position=[*Q0, 0.04]))
    yield r
    r.end_episode()


def published(io, topic):
    return [m for _, m in io.client.node.published.get(topic, [])]


def test_the_stream_publishes_all_three_topics_from_the_start_and_holds_the_arm_and_hand(io):
    io.begin_episode()
    time.sleep(0.6)
    io.end_episode()
    for topic in (ARM, HAND, CMD):
        assert len(published(io, topic)) >= 20, topic          # 50 Hz, with room for a slow host
    assert all(m.joint_names == ["j1", "j2"] and m.points[0].positions == Q0 for m in published(io, ARM))
    assert all(m.joint_names == ["f"] and m.points[0].positions == [0.04] for m in published(io, HAND))
    assert all(m.twist.linear.x == m.twist.linear.y == m.twist.angular.z == 0.0 for m in published(io, CMD))
    assert published(io, ARM)[0].points[0].time_from_start.nanosec == int(stream.LEAD_S * 1e9)


def test_a_move_streams_a_smooth_reference_to_the_goal_and_then_holds_it(io):
    io.begin_episode()
    io.move_arm([0.5, 0.1], 0.4)
    io.end_episode()
    q = np.array([m.points[0].positions for m in published(io, ARM)])
    assert q[-1] == pytest.approx([0.5, 0.1], abs=1e-6)
    # The stream ticks on its own grid and publishes the reference LEAD_S ahead, so the first point of a move is already
    # a lead plus up to a tick into the path. That is the largest step the stream can take, so the bound comes from the
    # path and the constants, not a round number (a real jump, straight to the goal, is 0.3: 5x this).
    step_s = stream.LEAD_S + 1.0 / motion.RATE_HZ + 0.01                 # the tick, the loop's 2 ms sleep, a slow host
    path = stream.min_jerk(Q0, [0.5, 0.1], 0.4)
    bound = float(np.abs(path.at(step_s) - path.at(0.0)).max())
    assert np.all(np.diff(q[:, 0]) >= -1e-9) and np.abs(np.diff(q, axis=0)).max() <= bound     # toward it, no jumps


def test_twist_is_streamed_and_the_last_twist_of_an_ended_stream_is_zero(io):
    io.begin_episode()
    io.twist((0.2, 0.0, 0.1))
    time.sleep(0.2)
    io.end_episode()
    msgs = published(io, CMD)
    assert any(m.twist.linear.x == 0.2 for m in msgs) and msgs[-1].twist.linear.x == 0.0 and msgs[-1].twist.angular.z == 0.0
    n = len(msgs)
    time.sleep(0.1)
    assert len(published(io, CMD)) == n                         # nothing after the stream ended


def test_a_dead_stream_is_noticed_by_check_but_a_stopped_one_is_not(io):
    io.begin_episode()
    io.check()
    io.client.node.pubs[ARM].fail = RuntimeError("publisher gone")
    time.sleep(0.2)
    with pytest.raises(RuntimeError, match="action stream stopped: RuntimeError: publisher gone"):
        io.check()
    io.end_episode()
    io.check()                                                  # ended on purpose: fine


def test_the_episode_over_still_wins_over_a_dead_stream(io):
    io.begin_episode()
    io.client.results.add(1)
    with pytest.raises(EpisodeOver):
        io.check()


def test_follow_starts_from_the_held_reference_not_the_measured_start(io, monkeypatch):
    io.begin_episode()
    planned = NS(joint_names=["j2", "j1"], points=[
        NS(time_from_start=NS(sec=0, nanosec=0), positions=[-0.19, 0.31], velocities=[]),       # planned from the measured q
        NS(time_from_start=NS(sec=2, nanosec=0), positions=[0.5, 0.9], velocities=[])])
    got = []
    monkeypatch.setattr(io, "play", lambda channel, path: got.append((channel, path)))
    io.follow(planned)
    (channel, path), = got
    assert channel == "arm" and path.at(0.0).tolist() == pytest.approx(Q0)                     # the held reference
    assert path.at(2.0).tolist() == pytest.approx([0.9, 0.5])                                  # the plan's end, in joint order


def test_without_a_stream_twist_publishes_at_once_and_ending_publishes_nothing(io):
    io.begin_episode(stream=False)
    io.twist((0.1, 0.0, 0.0))
    io.twist((0.0, 0.0, 0.0))
    assert [m.twist.linear.x for m in published(io, CMD)] == [0.1, 0.0]
    io.check()
    io.end_episode()
    time.sleep(0.1)
    assert len(published(io, CMD)) == 2 and published(io, ARM) == []                           # the caller streams the arm


def test_the_stream_rate_is_the_base_rate():
    assert motion.RATE_HZ >= 30.0                                # DATAGEN-v2.md 5.2: 30 Hz or faster


def test_the_stream_says_when_its_first_command_was_out(io):
    before = io.client.now()
    io.begin_episode()
    assert io.wait_for(lambda: io.commanded_t is not None, 2.0)
    first = io.commanded_t
    assert all(published(io, t) for t in (ARM, HAND, CMD)) and before <= first <= io.client.now()
    time.sleep(0.1)
    assert io.commanded_t == first                             # of the first one
    io.begin_episode(stream=False)
    assert io.commanded_t is None
