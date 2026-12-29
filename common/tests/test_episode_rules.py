"""revolve_common.episode_rules: what a supervised episode may be allowed, and nothing else about the task."""
import pytest

from conftest import SPECS
from revolve_common import specs
from revolve_common.episode_rules import apply, parse
from revolve_common.specs import SpecError

RULES = {"budget_s": 90, "phases": {"grasp": {"timeout_s": 30}, "open": {"timeout_s": 60, "while": {"for_s": 40}}},
         "sanity": {"robot_contacts": {"for_s": 8}}}


@pytest.fixture(scope="module")
def resolved():
    return specs.resolve(SPECS, "open_fridge_door", assets=False)


def test_the_rules_change_how_long_and_nothing_else(resolved):
    task, sanity = apply(parse(RULES), resolved.task, resolved.sanity)
    approach, grasp, opening = task.phases
    assert (task.budget_s, approach.timeout_s, grasp.timeout_s, opening.timeout_s) == (90, 20.0, 30, 60)
    assert [c.for_s for c in opening.while_] == [40, 40] and sanity["robot_contacts"].for_s == 8
    assert (task.name, task.prompt, task.targets) == (resolved.task.name, resolved.task.prompt, resolved.task.targets)
    assert [p.done for p in task.phases] == [p.done for p in resolved.task.phases]
    assert sanity["penetration"] == resolved.sanity["penetration"]
    assert [c.for_s for c in resolved.task.phases[2].while_] == [None, None] and resolved.task.budget_s == 45.0    # untouched


@pytest.mark.parametrize("raw, match", [
    ({"budget": 1}, "budget"), ({"phases": {"grasp": {"done": []}}}, "phases.grasp.done"),
    ({"phases": {"open": {"while": {"le": 1}}}}, "phases.open.while.le"), ({"sanity": {"penetration": {"lt": 1}}}, "penetration.lt"),
    ({"budget_s": 0}, "budget_s"), ({"phases": {"fly": {"timeout_s": 1}}}, "unknown phase"),
    ({"phases": {"grasp": {"while": {"for_s": 1}}}}, "no `while`"), ({"sanity": {"nope": {"for_s": 1}}}, "unknown check")])
def test_anything_else_is_an_error(resolved, raw, match):
    with pytest.raises(SpecError, match=match):
        apply(parse(raw), resolved.task, resolved.sanity)
