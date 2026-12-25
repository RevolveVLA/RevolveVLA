"""T3 evaluator, the parameter `rules` (see conftest.py and check_evaluator.py): the next episode, and only it, runs under them and
says so in its result; rules that do not fit the task are refused."""
import json

from conftest import result

SIM_ARGS = ["--task", "open_fridge_door", "--no-autostart"]
RULES = {"phases": {"approach": {"timeout_s": 3}}}


def idle(sim, name, rules=None):
    args = "--task open_fridge_door --mode idle" + (f" --rules '{json.dumps(rules)}'" if rules else "")
    return result(sim, "check_evaluator.py", args, 240, sim["logs"] / f"{name}.log")


def test_rules_are_for_one_episode_and_recorded_in_its_result(sim):
    refused = idle(sim, "refused", {"phases": {"fly": {"timeout_s": 1}}})
    assert not refused["rules_set"][0] and "unknown phase" in refused["rules_set"][1], refused["rules_set"]
    assert abs(refused["result"]["t_fail"] - 20.0) <= 0.05 and "rules" not in refused["result"], refused["result"]
    under = idle(sim, "under", RULES)
    assert under["rules_set"][0] and abs(under["result"]["t_fail"] - 3.0) <= 0.05, under["result"]
    assert under["result"]["rules"] == RULES and under["result"]["reason"] == "timeout_s"
    after = idle(sim, "after")
    assert abs(after["result"]["t_fail"] - 20.0) <= 0.05 and "rules" not in after["result"], after["result"]
