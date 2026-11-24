"""The sim under a slow, then a dead rosbag2 recorder (check_bag_fault.py in the sim container; one sim, the tests in
this order). Slow: after one normal episode, the recorder frozen for D s wall at /evaluator/start (its record call);
the episode's clock starts at the record reply, the bag is fine. Dead: the recorder frozen 1 s into an episode and
left frozen; the episode's result file has no bag and a bag_error, its unclosed bag dir is removed, the state carries a
bag_fault, later starts are refused, SimClient raises SimFault."""
import re
from pathlib import Path

import robot_cases
from conftest import result

ROBOTS = ["mobile_panda"]
TASK = robot_cases.TASKS["mobile_panda"]["task"]
SIM_ARGS = ["--task", TASK, "--no-autostart"]
D = 3.0                                     # s wall the recorder stays frozen at the slow start


def check(sim, mode):
    r = result(sim, "check_bag_fault.py", f"--mode {mode} --delay {D}", 300,
               sim["logs"] / f"check_bag_fault_{mode}.log")
    assert "error" not in r, r["error"]
    return r


def test_slow_record(sim):
    # a slow record call delays the start; the episode's clock starts after the record reply; the bag is fine
    r = check(sim, "slow")
    assert r["ready"], r["state_before"]
    wu = r["warmup"]
    assert wu["done"] and wu["success"] and wu["file"] and wu["bag"] and wu["bag_error"] is None, wu
    assert wu["ready_after_reset"], wu
    assert r["recorder_pids"], "no `ros2 bag record --start-paused` process found"
    st = r["start"]
    assert st["done"] and st["success"], st
    assert re.fullmatch(r"episode \d+", st["message"]), st["message"]
    assert st["t_ask"] is not None and st["t_reply"] is not None, st
    # the stall is wall time (the freeze), not sim time: a sim below real time would shrink it in sim seconds
    assert st["wall_s"] >= 0.8 * D, f"no stall on the frozen recorder ({st['wall_s']} s wall): the test proves nothing"
    k = st["episode"]
    assert r["reset"]["done"] and r["reset"]["success"], r["reset"]
    res, f = r["topic_result"], r["file_result"]
    assert res is not None and res["episode"] == k and res["reason"] == "reset", res
    assert f is not None, r["file_error"]
    assert f["episode"] == k, f
    t0 = f["sim_time_start"]
    assert st["t_reply"] - 0.5 <= t0 <= st["t_reply"] + 0.05, \
        f"sim_time_start {t0} vs t_ask {st['t_ask']}, t_reply {st['t_reply']}: not started at the record reply"
    assert f["bag"] is not None, f
    assert Path(f["bag"]) == Path(r["bag_expected"]), (f["bag"], r["bag_expected"])
    assert r["bag_open_error"] is None, r["bag_open_error"]
    assert "bag_error" in f and f["bag_error"] is None, f
    assert r["ready_after_reset"], r["state_after"]
    assert "fault" in r["state_after"] and r["state_after"]["fault"] is None, r["state_after"]


def test_recorder_dies_mid_episode(sim):
    # the recorder frozen 1 s into an episode (left frozen), the episode ended by a reset
    r = check(sim, "dead_mid")
    assert r["ready"], r["state_before"]
    assert (r["state_before"] or {}).get("fault") is None, r["state_before"]
    st = r["start"]
    assert st["done"] and st["success"] and re.fullmatch(r"episode \d+", st["message"]), st
    k = st["episode"]
    assert r["recorder_pids"], "no `ros2 bag record --start-paused` process found"
    assert r["reset"]["done"] and r["reset"]["success"], r["reset"]
    # the result file appears (30 s wall), with no bag and the reason
    f = r["file_result"]
    assert f is not None, r["file_error"]
    assert r["file_wall_s"] <= 30.0, r["file_wall_s"]
    assert f["episode"] == k, f
    assert f["bag"] is None, f
    assert isinstance(f["bag_error"], str) and f["bag_error"].strip(), f
    # the file is the final word; the topic copy came before the bag was closed
    res = r["topic_result"]
    assert res is not None and res["episode"] == k, res
    assert res["bag"] is not None and res.get("bag_error") is None, res
    # the episode's bag dir (if any) is named by no result file
    named = r["named_bags"]
    assert f"episode_{k}.json" in named, named
    assert not any(b is not None and Path(b) == Path(r["bag_dir"]) for b in named.values()), (r["bag_dir"], named)
    assert not r["bag_dir_exists"], f"the unclosed bag {r['bag_dir']} is left on disk"
    # the state carries the fault from then on
    fault = (r["state_after"] or {}).get("fault")
    assert isinstance(fault, dict) and fault.get("kind") == "bag_fault", r["state_after"]
    assert "detail" in fault, fault
    # a new start is refused with bag_fault
    again = r["start_again"]
    assert again["done"] and not again["success"], again
    assert "bag_fault" in again["message"], again["message"]
    # a SimClient on this sim raises SimFault bag_fault
    assert r["client_state"], "the SimClient got no /evaluator/state"
    cs = r["client_start"]
    assert cs.get("raised") == "SimFault" and cs["kind"] == "bag_fault", cs
    assert cs["exit_code"] == 81 and cs["from_exit"] == "bag_fault", cs
