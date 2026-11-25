"""plugins/moveit/stream.py: a planned trajectory or a point-to-point move as a joint-space reference over time, sampled at
the stream rate (DATAGEN-v2.md 5.2: time-sample the planned trajectory, stream the samples)."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from datagen.plugins.moveit import stream


def wp(t, q, v=()):
    sec = int(t)
    return NS(time_from_start=NS(sec=sec, nanosec=int(round((t - sec) * 1e9))), positions=list(q), velocities=list(v))


def test_a_planned_trajectory_is_interpolated_between_its_waypoints_and_clamped_at_its_ends():
    path = stream.from_points([wp(0.0, [0.0, 10.0]), wp(1.0, [1.0, 8.0]), wp(3.0, [3.0, 4.0])], ["a", "b"], ["a", "b"])
    assert path.duration == 3.0
    assert path.at(0.5).tolist() == pytest.approx([0.5, 9.0])
    assert path.at(2.0).tolist() == pytest.approx([2.0, 6.0])
    assert path.at(-1.0).tolist() == [0.0, 10.0] and path.at(99.0).tolist() == [3.0, 4.0]


def test_the_joints_are_reordered_to_the_controllers_order():
    path = stream.from_points([wp(0.0, [1.0, 2.0, 3.0]), wp(1.0, [4.0, 5.0, 6.0])], ["j3", "j1", "j2"], ["j1", "j2", "j3"])
    assert path.at(0.0).tolist() == [2.0, 3.0, 1.0] and path.at(1.0).tolist() == [5.0, 6.0, 4.0]


def test_with_velocities_the_interpolation_is_cubic_and_hits_the_waypoints_with_their_velocities():
    # q(t) = t^2 on [0, 2] from two waypoints with the exact velocities: the Hermite spline reproduces it
    path = stream.from_points([wp(0.0, [0.0], [0.0]), wp(2.0, [4.0], [4.0])], ["a"], ["a"])
    for t in (0.0, 0.5, 1.0, 1.7, 2.0):
        assert path.at(t)[0] == pytest.approx(t * t)


def test_a_path_needs_waypoints_and_times_that_do_not_go_back():
    with pytest.raises(ValueError):
        stream.Path([], np.zeros((0, 1)))
    with pytest.raises(ValueError):
        stream.Path([0.0, 1.0, 0.5], np.zeros((3, 1)))
    assert stream.Path([0.0], [[1.0]]).at(5.0).tolist() == [1.0]


def test_min_jerk_goes_rest_to_rest_smoothly():
    q0, q1 = np.array([0.0, 1.0]), np.array([1.0, -1.0])
    path = stream.min_jerk(q0, q1, 3.0)
    ts = np.arange(0.0, 3.0001, 1 / 30)
    q = np.array([path.at(t) for t in ts])
    assert path.duration == pytest.approx(3.0) and path.at(0.0).tolist() == q0.tolist() and path.at(3.0).tolist() == q1.tolist()
    assert np.all(np.diff(q[:, 0]) >= -1e-12) and np.all(np.diff(q[:, 1]) <= 1e-12)       # monotone toward the goal
    assert path.at(1.5).tolist() == pytest.approx([0.5, 0.0], abs=1e-3)                    # the midpoint at the middle
    assert abs(q[1, 0] - q[0, 0]) < 1e-3 and abs(q[-1, 0] - q[-2, 0]) < 1e-3               # slow at both ends
    assert np.abs(np.diff(q, axis=0)).max() < 0.1                                           # no jump between 30 Hz samples


def test_min_jerk_of_a_zero_move_or_a_zero_duration_is_valid():
    assert stream.min_jerk([0.5], [0.5], 1.0).at(0.4).tolist() == [0.5]
    assert stream.min_jerk([0.0], [1.0], 0.0).at(0.0).tolist() in ([0.0], [1.0])


def test_a_planned_path_can_start_from_another_reference_and_closes_the_gap_over_the_blend():
    path = stream.from_points([wp(0.0, [0.0]), wp(2.0, [1.0])], ["a"], ["a"]).starting_from([0.1], blend_s=0.5)
    assert path.at(0.0).tolist() == pytest.approx([0.1])                              # no step at the start
    assert path.at(0.25).tolist() == pytest.approx([0.5 * 0.25 + 0.05])               # halfway through the blend: half the gap
    assert path.at(0.5).tolist() == pytest.approx([0.25]) and path.at(1.0).tolist() == pytest.approx([0.5])    # the plan's own
    assert path.at(2.0).tolist() == pytest.approx([1.0])
    short = stream.from_points([wp(0.0, [0.0]), wp(0.2, [1.0])], ["a"], ["a"]).starting_from([0.1])
    assert short.at(0.2).tolist() == pytest.approx([1.0])                             # the blend is cut to the path's length
