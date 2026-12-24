"""The `stop:` evaluator (revolve_common.stop): metrics from the held-out evaluation, each op, plateau, for_turns, any/all, missing values."""
import pytest

from revolve_common import specs
from revolve_common import stop as S

H = "heldout.success_rate"


def rule(mode="any", **c):
    return specs.Stop.model_validate({mode: [c]})


def cond(**c):
    return specs.StopCondition.model_validate(c)


def turns(*vals):
    return [{} if v is None else {H: v} for v in vals]


def test_turn_metrics():
    assert S.turn_metrics(dict(first_try_passed=3, passed_with_retries=4, rollouts=4)) == {H: 0.75,
                                                                                         "heldout.success_rate_with_retries": 1.0}
    assert S.turn_metrics(dict(first_try_passed=1, rollouts=2)) == {H: 0.5}
    assert S.turn_metrics(dict(first_try_passed=0, rollouts=0)) == {} and S.turn_metrics({}) == {}


@pytest.mark.parametrize("op, x, hit", [("ge", 0.5, [0.5, 0.6]), ("gt", 0.5, [0.6]), ("le", 0.5, [0.4, 0.5]), ("lt", 0.5, [0.4])])
def test_each_op(op, x, hit):
    for v in (0.4, 0.5, 0.6):
        assert S.met(cond(metric=H, **{op: x}), [v]) == (v in hit), (op, v)


def test_missing_value_never_holds():
    c = cond(metric=H, le=1.0)
    assert not S.met(c, [None]) and not S.met(c, [0.5, None]) and S.met(c, [None, 0.5])
    assert S.check(rule(metric=H, ge=0.0), turns(None)) is None


def test_for_turns():
    c = cond(metric=H, ge=0.8, for_turns=2)
    assert not S.met(c, [0.9])                                   # fewer turns than for_turns
    assert not S.met(c, [0.9, 0.7]) and not S.met(c, [0.7, 0.9]) and not S.met(c, [0.9, None])
    assert S.met(c, [0.9, 0.85]) and S.met(c, [0.1, 0.9, 0.8])


def test_plateau():
    c = cond(metric=H, plateau={"patience": 2, "min_delta": 0.05})
    assert not S.met(c, [0.5]) and not S.met(c, [0.5, 0.5])
    assert S.met(c, [0.5, 0.5, 0.55])                            # +0.05 is not more than min_delta
    assert not S.met(c, [0.5, 0.5, 0.6])                         # a real gain resets the count
    assert not S.met(c, [0.5, 0.6, 0.6]) and S.met(c, [0.5, 0.6, 0.6, 0.4])
    assert not S.met(c, [0.1, 0.2, 0.3])                         # steady gains of 0.1
    assert S.met(c, [0.5, None, 0.5, 0.5]) and not S.met(c, [0.5, 0.5, 0.5, None])   # missing turns skipped
    assert S.met(cond(metric=H, plateau={"patience": 1}), [0.3, 0.3])                # min_delta 0: no rise at all
    assert not S.met(cond(metric=H, plateau={"patience": 1}), [0.3, 0.35])
    two = cond(metric=H, plateau={"patience": 1}, for_turns=2)
    assert not S.met(two, [0.5, 0.5]) and S.met(two, [0.5, 0.5, 0.5])


def test_any_all_and_text():
    conds = [{"metric": H, "ge": 0.8}, {"metric": "heldout.success_rate_with_retries", "ge": 0.5}]
    t = [{H: 0.9, "heldout.success_rate_with_retries": 0.25}]
    assert S.check(specs.Stop.model_validate({"any": conds}), t) == "heldout.success_rate ge 0.8 (now 0.900)"
    assert S.check(specs.Stop.model_validate({"all": conds}), t) is None
    t[0]["heldout.success_rate_with_retries"] = 0.5
    assert S.check(specs.Stop.model_validate({"all": conds}), t) == \
        "heldout.success_rate ge 0.8 (now 0.900); heldout.success_rate_with_retries ge 0.5 (now 0.500)"
    assert S.text(cond(metric=H, plateau={"patience": 2, "min_delta": 0.05}, for_turns=3)) == \
        "heldout.success_rate plateau (patience 2, min_delta 0.05) for 3 turns"
    assert S.check(rule(metric=H, lt=0.5), turns(0.6, 0.6)) is None
