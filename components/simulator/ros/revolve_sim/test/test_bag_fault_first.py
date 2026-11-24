"""The sim with a rosbag2 recorder dead before the first episode (check_bag_fault.py in the sim container, its own
sim): /evaluator/start refuses with the bag_fault once the recorder calls give up (20 s together), no episode starts,
the state carries the fault, and a SimClient's start_episode raises SimFault at once."""
import robot_cases
from conftest import result

ROBOTS = ["mobile_panda"]
TASK = robot_cases.TASKS["mobile_panda"]["task"]
SIM_ARGS = ["--task", TASK, "--no-autostart"]


def test_recorder_dead_before_first_episode(sim):
    # the recorder frozen before the first /evaluator/start
    r = result(sim, "check_bag_fault.py", "--mode dead_first", 300, sim["logs"] / "check_bag_fault_dead_first.log")
    assert "error" not in r, r["error"]
    assert r["ready"], r["state_before"]
    assert r["recorder_pids"], "no `ros2 bag record --start-paused` process found"
    assert r["client_state"], "the SimClient got no /evaluator/state"
    assert (r["state_before"] or {}).get("fault") is None, r["state_before"]
    # the start is refused with the fault once the recorder calls give up, and starts no episode
    st = r["start"]
    assert st["done"] and not st["success"], st
    assert st["message"].startswith("sim fault bag_fault: "), st["message"]
    assert st["wall_s"] <= 25.0, st
    s = r["state_fault"]
    assert s["fault"]["kind"] == "bag_fault" and s["episode"] is None, s
    # a SimClient's start_episode raises the fault from the refusal, without waiting
    cs = r["client_start"]
    assert cs.get("raised") == "SimFault" and cs["kind"] == "bag_fault", cs
    assert cs["exit_code"] == 81 and cs["from_exit"] == "bag_fault", cs
    assert cs["wall_s"] < 3.0, cs
