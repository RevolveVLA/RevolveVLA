"""T3 evaluator, base pushed into the scene (see conftest.py and check_evaluator.py), per robot of
robot_cases.TASKS: driving the base forward (ramped TwistStamped; mobile_panda from robot_start into the fridge,
mobile_so101_xl into the kitchen counter after a drive to face it) fails the active phase `approach` on a timed
sanity check: robot_contacts (a robot link touches the scene) or penetration."""
import json

import robot_cases
from conftest import problem_lines, result

ROBOTS = list(robot_cases.TASKS)
SIM_ARGS = {r: ["--task", c["task"], "--no-autostart"] for r, c in robot_cases.TASKS.items()}
# The evaluator's health on a push episode (1.1 s on mobile_so101_xl, 3.3 s on mobile_panda). A 95 Hz floor on rate_hz
# leaves about 6 ticks on the short one, and one 80 ms host hiccup broke it (93.15 Hz, 7.5 ticks short, at a normal
# 0.71 ms per tick). In 36 earlier runs no episode was more than 3.2 ticks short or above 0.9 ms per tick on average.
MISSED_TICKS = 10           # of the 100 Hz timer over the episode: a sustained 90 Hz on the short episode still fails
TICK_MS_MEAN = 2.0          # the evaluator's own cost per tick


def test_push_into_scene(sim):
    case = robot_cases.TASKS[sim["robot"]]
    push = case["push"]
    to = f" --to {','.join(str(v) for v in push['to'])}" if push["to"] else ""
    r = result(sim, "check_evaluator.py", f"--task {case['task']} --mode push --speed {push['speed']} --after 3{to}",
               240, sim["logs"] / "check_push.log")
    (sim["logs"] / "evaluator_push.json").write_text(json.dumps(r, indent=1))
    assert r["ready"] and r["start"][0], r["start"]
    res = r["result"]
    assert res and not res["passed"] and res["failed_phase"] == "approach" and res["reason"] == "sanity", res
    assert res["check"] in ("sanity.robot_contacts", "sanity.penetration"), res
    # well before the approach timeout
    assert push["t_fail"][0] <= res["t_fail"] <= push["t_fail"][1], res
    missed = 100.0 * res["duration_s"] - res["rate_hz"] * res["duration_s"]
    assert missed <= MISSED_TICKS, (res["rate_hz"], res["duration_s"], res["tick_ms"])
    assert res["tick_ms"]["mean"] <= TICK_MS_MEAN, res["tick_ms"]
    assert not problem_lines(sim["launch_log"]), problem_lines(sim["launch_log"])[:5]
