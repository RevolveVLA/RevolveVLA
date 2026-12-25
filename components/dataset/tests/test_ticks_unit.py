"""dataset.ticks, the parts that need no bag: where Rosetta's porter lays its ticks (start + i x step, from the bag's
starting_time), how many emitted frames of an action stream are zero-filled because its first message comes late, the
frames of a clip, and of_episodes turning a bag rosbag2 cannot read into an `inputs:` problem before anything is ported."""
import sys
from types import ModuleType, SimpleNamespace

import pytest

from dataset import ticks

STEP_30 = int(1e9 / 30)          # Rosetta's step_ns(30) (rosetta/frames/resample.py)


@pytest.mark.parametrize("start, step, warmup, first, want", [
    (0, 10, 2, 20, 0),            # the first message exactly at the first emitted tick (20)
    (0, 10, 2, 21, 1),
    (0, 10, 2, 45, 3),            # ticks 20, 30, 40
    (0, 10, 2, 30, 1),            # a message at a tick counts for that tick: only tick 20 is late
    (0, 10, 2, 5, 0),             # before the first emitted tick: never negative
    (0, 10, 2, -50, 0),           # before the bag's start
    (0, 10, 0, 1, 1),             # no warmup: tick 0 itself is late
    (1_000, 33, 3, 1_100, 1),     # a non-zero start, emitted from tick 3 (1099 < 1100)
])
def test_late_action_frames(start, step, warmup, first, want):
    # emitted frames (ticks i >= warmup) whose time start + i x step is strictly before the stream's first message
    got = ticks.late_action_frames(start, step, warmup, first)
    assert got == want and type(got) is int


def test_late_action_frames_on_the_porter_grid():
    # a gripper stream whose first message lands 110 ms after the first emitted frame at 30 fps: 4 zero-filled frames
    start, warmup = 1_000_000_000, 2
    first_emitted = start + warmup * STEP_30
    assert ticks.late_action_frames(start, STEP_30, warmup, first_emitted + 110_000_000) == 4
    assert ticks.late_action_frames(start, STEP_30, warmup, first_emitted) == 0
    assert ticks.late_action_frames(start, STEP_30, warmup, first_emitted + 1) == 1


def test_frames_are_the_ticks_after_warmup():
    assert ticks.Ticks(603, 2).frames == 601
    assert ticks.Ticks(5, 5).frames == 0                    # every tick before the last observation stream starts
    assert ticks.Ticks(603, 2).action_late == {}


def test_of_episodes_unreadable_bag_is_an_input_problem(monkeypatch):
    # every bag is read before the port: one rosbag2 cannot open is an `inputs:` problem naming its manifest entry and
    # bag, and the readable ones keep their Ticks in order
    good = ticks.Ticks(601, 1, {"/cmd": 0})
    calls = []

    def of_bag(bag, obs, fps, actions, span_ns):
        calls.append((bag, obs, fps, actions))
        if bag == "bad_bag":
            raise RuntimeError("Failed to open bag")
        return good

    monkeypatch.setattr(ticks, "topics", lambda path: (["/cam"], ["/cmd"]))
    monkeypatch.setattr(ticks, "of_bag", of_bag)
    eps = [SimpleNamespace(bag="good_bag", where="m.json entry 0", segment=None),
           SimpleNamespace(bag="bad_bag", where="m.json entry 1", segment=None)]
    got, problems = ticks.of_episodes(eps, "contract.yaml", 30)
    assert got == [good]
    assert calls == [("good_bag", ["/cam"], 30, ["/cmd"]), ("bad_bag", ["/cam"], 30, ["/cmd"])]
    (p,) = problems
    assert p.startswith("inputs: m.json entry 1:") and "bad_bag" in p and "RuntimeError" in p, p


# ------------------------------------------------------------------ clips (rosbag2 and Rosetta faked)

SEC = 1_000_000_000
BAG_START = SEC * 205 // 100      # the bag starts 50 ms after its episode (sim_time_start 2.0)
BAG_S = 10


@pytest.fixture
def bag(monkeypatch):
    """bag(first={topic: ns}) -> a 10 s bag from BAG_START whose topics have their first message there."""
    def module(name, **attrs):
        m = ModuleType(name)
        m.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, m)

    def make(cam=BAG_START, cmd=BAG_START):
        class Reader:
            def __init__(self):
                self.left = sorted([("/cam", cam), ("/cmd", cmd)], key=lambda x: x[1])

            open = set_filter = close = lambda self, *a: None

            def get_metadata(self):
                return SimpleNamespace(starting_time=SimpleNamespace(nanoseconds=BAG_START),
                                       duration=SimpleNamespace(nanoseconds=BAG_S * SEC))

            def has_next(self):
                return bool(self.left)

            def read_next(self):
                topic, t = self.left.pop(0)
                return topic, b"", t

        module("rosbag2_py", SequentialReader=Reader, StorageOptions=lambda **k: k, ConverterOptions=lambda **k: k,
               StorageFilter=lambda **k: k)
        for name in ("rosetta", "rosetta.frames", "rosetta_ros"):
            module(name)
        module("rosetta.frames.resample", step_ns=lambda fps: int(1e9 / fps))
        module("rosetta_ros.bag_metadata", BAG_METADATA_KEY="info", read_bag_metadata=lambda b: {})
    monkeypatch.setattr(ticks, "topics", lambda path: (["/cam"], ["/cmd"]))
    return make


def clip(segment, start_s=2.0):
    e = SimpleNamespace(bag="b", where="sel train[0]", segment=segment, start_s=start_s)
    (got,), problems = ticks.of_episodes([e], "contract.yaml", 30)
    return got, problems


def tick(i):
    return BAG_START + i * STEP_30


def test_a_clips_times_count_from_the_episodes_start_not_the_bags(bag):
    bag()
    t, problems = clip((1.0, 2.0))       # 3.0 .. 4.0 s on the bag's clock
    assert problems == [] and (t.warmup, t.ticks, t.first, t.whole) == (29, 59, 29, 301)
    assert tick(t.warmup - 1) < 3 * SEC <= tick(t.warmup) and tick(t.ticks - 1) <= 4 * SEC < tick(t.ticks)
    assert t.frames == 30


def test_a_clips_ends_are_inclusive(bag):
    bag()
    on_a_tick = lambda i: (tick(i) - 2 * SEC) / SEC
    t, _ = clip((on_a_tick(30), on_a_tick(60)))
    assert (t.warmup, t.ticks, t.frames) == (30, 61, 31)


def test_a_clip_starts_after_the_warmup_and_ends_with_the_bag(bag):
    bag(cam=BAG_START + 2 * STEP_30)
    t, problems = clip((0.0, 60.0))
    assert problems == [] and (t.warmup, t.ticks, t.first, t.whole) == (2, 301, 0, 299)


def test_a_command_sent_before_the_clip_is_in_force_one_sent_inside_it_is_late(bag):
    bag(cmd=tick(20))                       # after the whole bag's first frames, before the clip's
    assert clip((1.0, 2.0))[0].action_late == {"/cmd": 0}
    bag(cmd=tick(32))
    assert clip((1.0, 2.0))[0].action_late == {"/cmd": 3}      # its frames 29, 30, 31


@pytest.mark.parametrize("segment", [(20.0, 21.0), (1.0, 1.001)])
def test_a_clip_without_a_frame_is_a_problem(bag, segment):
    bag()
    t, problems = clip(segment)
    assert t.frames == 0 and len(problems) == 1 and "holds no frame" in problems[0] and "sel train[0]" in problems[0]
