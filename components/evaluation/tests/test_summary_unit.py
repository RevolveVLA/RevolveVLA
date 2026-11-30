"""summary.json: Results.summary(policy, names) on committed entries, and the file the CLI writes (CPU, fake plugins)."""
import json

import pytest

from evaluation.core import results
from evaluation.core.interfaces import Rollout
from evaluation.core.registry import REGISTRY

import test_cli_unit as T

plugins = T.plugins          # the fake plugins and the train spec fixture, as in test_cli_unit
SHA = "ab12cd34ef56" + "0" * 52


def rec(passed, phase=None, error=None, bag=None):
    phases = {"approach": "passed", "grasp": "failed" if phase else "passed"}
    return {"passed": passed, "phases": phases, "failed_phase": phase, "reason": "timeout_s", "bag": bag, "error": error}


def attempt(passed, termination, phase=None, error=None, bag=None):
    return {"dir": "/x/try", "passed": passed, "detail": {}, "termination": termination, "record": rec(passed, phase, error, bag)}


def entry(seed, *tries):
    return {"seed": seed, "passed": tries[-1]["passed"], "tries": list(tries)}


def make(tmp_path, **sets):
    r = results.Results.open(tmp_path / "results.json", "h")
    for name, entries in sets.items():
        r.set(name)
        for key, e in entries.items():
            r.commit(name, key, e)
    return r


def rows(summary, name="held"):
    return {row["rollout"]: row for row in summary["sets"][name]["seeds"]}


def test_all_passed(tmp_path):
    ok = attempt(True, "success")
    s = make(tmp_path, held={"1_r0": entry(1, ok), "2_r0": entry(2, ok)}).summary("p", {"held": 4})
    h = s["sets"]["held"]
    assert (h["rollouts"], h["passed_with_retries"], h["pass_rate_with_retries"], h["first_try_pass_rate"], h["stack_errors"]) == (2, 2, 1.0, 1.0, 0)
    assert s["all"]["pass_rate_with_retries"] == 1.0 and "seeds" not in s["all"]
    assert (s["spec_hash"], s["policy"]) == ("h", "p")


def test_mixed_pass_fail_error_and_a_retry_that_passes(tmp_path):
    held = {
        "1_r0": entry(1, attempt(True, "success")),
        "2_r0": entry(2, attempt(False, "timeout_s", "grasp", bag="/x/bag"), attempt(True, "success")),
        "3_r0": entry(3, attempt(False, "timeout_s", "grasp")),
        "4_r0": entry(4, attempt(False, "stack_error", error="docker died")),
    }
    s = make(tmp_path, held=held).summary("p", {"held": 4})
    h = s["sets"]["held"]
    assert (h["rollouts"], h["passed_with_retries"], h["pass_rate_with_retries"], h["first_try_pass_rate"], h["stack_errors"]) == (4, 2, 0.5, 0.25, 1)
    assert h["first_try_pass_rate"] < h["pass_rate_with_retries"]
    retried = rows(s)["2_r0"]
    assert (retried["outcome"], retried["failed_phase"], retried["reason"], retried["tries"]) == ("pass", None, "success", 2)
    assert (retried["seed"], retried["error"], retried["bag"]) == (2, None, None)
    assert rows(s)["3_r0"]["outcome"] == "fail" and rows(s)["3_r0"]["tries"] == 1


def test_a_failure_shows_the_last_tries_phase_and_reason(tmp_path):
    e = entry(7, attempt(False, "timeout_s", "approach"), attempt(False, "budget_s", "grasp", bag="/x/last"))
    row = rows(make(tmp_path, held={"7_r0": e}).summary("p", {"held": 4}))["7_r0"]
    assert (row["outcome"], row["failed_phase"], row["reason"], row["tries"], row["bag"]) == ("fail", "grasp", "budget_s", 2, "/x/last")


def test_a_failure_without_a_phase_is_no_phase(tmp_path):
    row = rows(make(tmp_path, held={"7_r0": entry(7, attempt(False, "sanity"))}).summary("p", {"held": 4}))["7_r0"]
    assert (row["outcome"], row["failed_phase"], row["reason"]) == ("fail", "no_phase", "sanity")


def test_a_stack_error_row(tmp_path):
    row = rows(make(tmp_path, held={"9_r0": entry(9, attempt(False, "stack_error", error="docker died"))}).summary("p", {"held": 4}))["9_r0"]
    assert (row["outcome"], row["failed_phase"], row["reason"], row["error"]) == ("error", "stack_error", "stack_error", "docker died")


def test_an_empty_set_has_null_rates_and_no_rows(tmp_path):
    s = make(tmp_path, held={}).summary("p", {"held": 4})
    h = s["sets"]["held"]
    assert (h["rollouts"], h["passed_with_retries"], h["pass_rate_with_retries"], h["first_try_pass_rate"], h["stack_errors"], h["seeds"]) == (0, 0, None, None, 0, [])
    assert s["all"]["rollouts"] == 0 and s["all"]["pass_rate_with_retries"] is None


def test_all_pools_the_named_sets(tmp_path):
    ok, bad = attempt(True, "success"), attempt(False, "timeout_s", "grasp")
    s = make(tmp_path, a={"1_r0": entry(1, ok), "2_r0": entry(2, ok)}, b={"3_r0": entry(3, bad), "4_r0": entry(4, bad)}).summary("p", {"a": 2, "b": 2})
    assert (s["sets"]["a"]["pass_rate_with_retries"], s["sets"]["b"]["pass_rate_with_retries"]) == (1.0, 0.0)
    assert (s["all"]["rollouts"], s["all"]["passed_with_retries"], s["all"]["pass_rate_with_retries"], s["all"]["first_try_pass_rate"]) == (4, 2, 0.5, 0.5)


def test_checkpoint_is_null_without_one(tmp_path):
    assert make(tmp_path).summary("p", {})["checkpoint"] is None


@pytest.mark.parametrize("origin, want", [({"model_sha256": SHA}, SHA[:12]), ("fake v1", "ck_dir"), ({"config_sha256": "c"}, "ck_dir")])
def test_checkpoint_id(tmp_path, origin, want):
    r = make(tmp_path)
    r.keep_ckpt({"path": "/some/where/ck_dir", "origin": origin})
    assert r.summary("p", {})["checkpoint"] == {"id": want, "path": "/some/where/ck_dir", "origin": origin}


def summary_file(tmp_path):
    return json.loads((tmp_path / "run" / "summary.json").read_text())


def test_a_rollout_only_run_writes_summary_json(tmp_path):
    assert T.evaluate(tmp_path, "rollout") == 0
    s = summary_file(tmp_path)
    assert s["policy"] == "fake_eval" and s["checkpoint"]["id"] == "ckpt" and s["checkpoint"]["origin"] == "fake v1"
    assert set(s["sets"]) == {"heldout", "train"} and s["sets"]["heldout"]["rollouts"] == 6
    assert s["all"]["rollouts"] == 10 and s["sets"]["heldout"]["seeds"][0]["outcome"] in ("pass", "fail")
    assert s["spec_hash"] == json.loads((tmp_path / "run" / "results.json").read_text())["spec_hash"]


def test_all_leaves_summary_json_matching_results_json(tmp_path):
    assert T.evaluate(tmp_path) == 0
    s, r = summary_file(tmp_path), json.loads((tmp_path / "run" / "results.json").read_text())
    for name, block in r["sets"].items():
        got = {row["rollout"]: row for row in s["sets"][name]["seeds"]}
        assert sorted(got) == sorted(block["rollouts"])
        for key, e in block["rollouts"].items():
            assert (got[key]["outcome"] == "pass") == e["passed"] and got[key]["tries"] == len(e["tries"])
        assert s["sets"][name]["passed_with_retries"] == sum(e["passed"] for e in block["rollouts"].values())


def test_a_set_short_of_its_expected_rollouts_is_not_complete(tmp_path):
    ok = attempt(True, "success")
    r = make(tmp_path, held={"1_r0": entry(1, ok), "2_r0": entry(2, ok)}, other={"3_r0": entry(3, ok)})
    s = r.summary("p", {"held": 4, "other": 1})
    assert (s["sets"]["held"]["expected"], s["sets"]["held"]["complete"]) == (4, False)
    assert s["sets"]["other"]["complete"] is True and s["complete"] is False
    assert s["all"]["expected"] == 5 and s["all"]["rollouts"] == 3
    assert r.summary("p", {"held": 2, "other": 1})["complete"] is True


def test_a_row_says_whether_the_first_try_passed(tmp_path):
    r = make(tmp_path, held={"1_r0": entry(1, attempt(False, "timeout_s", "grasp"), attempt(True, "success")),
                             "2_r0": entry(2, attempt(True, "success"))})
    got = rows(r.summary("p", {"held": 2}))
    assert (got["1_r0"]["first_try_passed"], got["1_r0"]["outcome"]) == (False, "pass")
    assert (got["2_r0"]["first_try_passed"], got["2_r0"]["outcome"]) == (True, "pass")


def test_a_run_of_one_set_keeps_the_other_sets_in_the_summary(tmp_path):
    assert T.evaluate(tmp_path) == 0
    before = summary_file(tmp_path)
    assert before["complete"] is True and before["sets"]["heldout"]["expected"] == 6
    assert T.evaluate(tmp_path, "rollout", "--set", "train") == 0
    after = summary_file(tmp_path)
    assert set(after["sets"]) == {"heldout", "train"} and after["sets"] == before["sets"] and after["complete"] is True


def test_a_run_that_did_only_one_set_lists_the_other_as_empty(tmp_path):
    assert T.evaluate(tmp_path, "rollout", "--set", "train") == 0
    s = summary_file(tmp_path)
    assert s["sets"]["train"]["complete"] is True
    assert (s["sets"]["heldout"]["rollouts"], s["sets"]["heldout"]["expected"], s["sets"]["heldout"]["complete"]) == (0, 6, False)
    assert s["complete"] is False


# ------------------------------------------------------------------ the served latency in the rows
LAT1 = {"chunks": 3, "inference": {"n": 3, "mean_s": 0.5, "max_s": 0.75, "hz": 2.0}}
LAT2 = {"chunks": 8, "inference": {"n": 8, "mean_s": 0.25, "max_s": 0.5, "hz": 4.0}}


def served(a, **lat):
    return a | {"record": a["record"] | lat}


def test_a_row_shows_the_last_tries_chunks_and_inference_or_none(tmp_path):                  # C2: seed_rows from the last try
    held = {"1_r0": entry(1, served(attempt(False, "timeout_s", "grasp"), **LAT1), served(attempt(True, "success"), **LAT2)),
            "2_r0": entry(2, attempt(True, "success"))}                                     # no chunks / inference in its record
    r = rows(make(tmp_path, held=held).summary("p", {"held": 2}))
    assert (r["1_r0"]["chunks"], r["1_r0"]["inference"]) == (8, LAT2["inference"])
    assert "chunks" in r["2_r0"] and "inference" in r["2_r0"] and (r["2_r0"]["chunks"], r["2_r0"]["inference"]) == (None, None)
    by_key = {row["rollout"]: row for row in results.seed_rows(held)}
    assert (by_key["1_r0"]["chunks"], by_key["2_r0"]["inference"]) == (8, None)


@REGISTRY.register("rollout", "latency")
class Latency(Rollout):
    LAT = {100: LAT1, 102: LAT2}                                                           # seed 101's record has neither

    def __init__(self, spec, params):
        pass

    def run(self, item, out, *, seed, runner, policy, ckpt, gui=False):
        out.mkdir(parents=True, exist_ok=True)
        return {"passed": True, "dir": str(out), **self.LAT.get(seed, {})}


def test_the_pipeline_keeps_each_tries_chunks_and_inference_into_results_and_summary(tmp_path):   # C2: results.json tries + summary rows
    sp = T.SPEC | {"rollout": {"plugin": "latency"}, "sets": {"heldout": T.SPEC["sets"]["heldout"]}, "rollouts": 1}
    assert T.evaluate(tmp_path, "rollout", spec=sp) == 0
    block = json.loads((tmp_path / "run" / "results.json").read_text())["sets"]["heldout"]["rollouts"]
    got = {int(k.split("_")[0]): e["tries"][-1]["record"] for k, e in block.items()}
    assert sorted(got) == [100, 101, 102]
    assert [got[x].get("chunks") for x in (100, 101, 102)] == [3, None, 8] and got[102]["inference"] == LAT2["inference"]
    seeds = {int(r["rollout"].split("_")[0]): r for r in summary_file(tmp_path)["sets"]["heldout"]["seeds"]}
    assert [(seeds[x]["chunks"], seeds[x]["inference"]) for x in (100, 101, 102)] == [
        (3, LAT1["inference"]), (None, None), (8, LAT2["inference"])]
