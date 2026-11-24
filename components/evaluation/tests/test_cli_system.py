"""System test: `./revolve evaluate` as a subprocess on the host venv (CPU, no docker, no GPU, no network).

The plugins are the real ones where they run on CPU: the `heldout` / `train` sets (fake randomiser: no instance files;
the real scene_instance in the last test), the `local` / `hf` checkpoint sources, the `smolvla` policy, the `fake`
rollout (as `fake_eval_log`: + a call log) and the judge c0. `hf` runs against a stub huggingface_hub (fake_hf/): no
download. Each test gets a repo-like root dir (a copy of `revolve`, so it is the CLI's root, beside links to the repo's
code and .venv; `specs/` copied in, the training spec, a checkpoint under runs/), so the repo's runs/ is never written."""
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml
from datagen.core.state import State as Manifest

from evaluation.core import spec as S

TESTS = Path(__file__).resolve().parent
REPO = TESTS.parents[2]
REVOLVE = REPO / "revolve"
TRAIN = {
    "task": "open_fridge_door", "robot": "mobile_panda", "generator": {"plugin": "fake_datagen"},
    "randomisers": {"fake_datagen": {"x": [-0.5, 0.5], "y": [1, 2]}},
    "splits": {"train": {"target": 3, "pool": {"initial": [0, 9]},
                         "sampler": {"strategy": "stratified", "bins": {"fake_datagen.x": 3}}},
               "heldout": {"target": 2, "pool": {"initial": [20, 24]}, "record": False}},
}
HELDOUT = {"count": 3, "pool": {"initial": [100, 109], "replacement": [110, 119]}, "sampler": {"strategy": "sobol"},
           "min_distance": {"value": 0.1}}
SPEC = {
    "ckpt": {"source": "local", "path": "runs/ckpts/c"}, "policy": {"plugin": "smolvla"},
    "rollout": {"plugin": "fake_eval_log", "fail_seeds": [101]},
    "judge": {"criterion": "c0"}, "rollouts": 1, "retries": 1,
    "sets": {"heldout": HELDOUT, "train": {"from": "train", "count": 2}},
}
# the final verdict of each config: 101: a phase fails, the retry (a new episode from the start) passes
EXPECTED = {100: 1, 101: 1, 102: 1, 0: 1, 1: 1}


@pytest.fixture
def root(tmp_path):
    """A repo-like root: its own `revolve` (the CLI's root is the dir of the script) with the code and .venv linked,
    specs/ (task + robot contract), the training spec + manifest, a checkpoint."""
    shutil.copy(REVOLVE, tmp_path / "revolve")
    for d in ("common", "components", ".venv"):
        (tmp_path / d).symlink_to(REPO / d)
    shutil.copytree(REPO / "specs", tmp_path / "specs")
    (tmp_path / "train.yaml").write_text(yaml.safe_dump(TRAIN | {"out": str(tmp_path / "train_run")}))
    ck = tmp_path / "runs" / "ckpts" / "c"
    ck.mkdir(parents=True)
    cams = {f"observation.images.camera{i}": {"type": "VISUAL", "shape": [3, 256, 256]} for i in (1, 2, 3)}
    (ck / "config.json").write_text(json.dumps({"input_features": cams}))
    (ck / "train_config.json").write_text(json.dumps({"rename_map": {
        f"observation.images.{n}": f"observation.images.camera{i}" for i, n in enumerate(("wrist", "overhead_left", "overhead_right"), 1)}}))
    (ck / "model.safetensors").write_bytes(b"\0" * 16)
    return tmp_path


def spec_of(root, **edits) -> dict:
    return {"train": str(root / "train.yaml"), "out": str(root / "runs" / "eval" / "sys")} | SPEC | edits


def training_manifest(root, entries=((0, -0.3), (1, 0.0), (2, 0.3)), touched=(), spec=None):
    """<train out>/state.json: the used training configs (seed, x) with their scene instances; `touched` = extra seeds;
    `spec`: the eval spec whose training spec made the run (default spec_of)."""
    train = S.parse(spec or spec_of(root), "eval.yaml", root).train
    m = Manifest.open(root / "train_run" / "state.json", train)
    rec = m.split("train")
    for seed, x in entries:
        scene = root / "train_run" / "train" / f"scene_{seed}" / "scene.yaml"
        scene.parent.mkdir(parents=True)
        scene.write_text("name: fake\n")
        rec["sampled"].append({"split": "train", "seed": seed, "cell": [min(int((x + 0.5) * 3), 2)],
                               "values": {"fake_datagen.x": x, "fake_datagen.y": 1.5}})
        rec["used"].append({"config": rec["sampled"][-1], "generate": {"ok": True, "realised": {"fake_datagen.x": x},
                                                                       "paths": {"scene": f"train/scene_{seed}/scene.yaml"}}})
    rec["sampled"] += [{"split": "train", "seed": s, "cell": [0], "values": {}} for s in touched]
    m.save()


def evaluate(root, *args, spec=None, env=None, name="spec.yaml", cwd=None):
    p = root / name
    p.write_text(yaml.safe_dump(spec or spec_of(root), sort_keys=False))
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"} | {
        "EVAL_PLUGIN_PATH": str(TESTS), "DATAGEN_PLUGIN_PATH": str(REPO / "components" / "datagen" / "tests"),
        "FAKE_EVAL_LOG": str(root / "calls.log")} | (env or {})
    r = subprocess.run([sys.executable, str(root / "revolve"), "evaluate", str(p), *args], capture_output=True, text=True,
                       cwd=cwd or root, env=env)
    return r.returncode, r.stdout, r.stderr


def results(root, out="sys"):
    return json.loads((root / "runs" / "eval" / out / "results.json").read_text())


def calls(root):
    p = root / "calls.log"
    return p.read_text().splitlines() if p.exists() else []


def verdicts(r):
    return {e["seed"]: int(e["passed"]) for s in r["sets"].values() for e in s["rollouts"].values()}


# ------------------------------------------------------------------ the pipeline end to end
def test_all_stages(root):
    training_manifest(root)
    rc, out, err = evaluate(root, "all")
    assert rc == 0, err
    assert "sample heldout: 3 configs" in out and "check heldout seeds_disjoint: PASS" in out and "check train" not in out
    r = results(root)
    assert verdicts(r) == EXPECTED
    held = r["sets"]["heldout"]["rollouts"]
    assert sorted(held) == ["100_r0", "101_r0", "102_r0"] and sorted(r["sets"]["train"]["rollouts"]) == ["0_r0", "1_r0"]
    tries = held["101_r0"]["tries"]                                           # a retry: a new episode from the start
    assert [t["passed"] for t in tries] == [False, True] and "restored_at" not in tries[1]
    assert tries[1]["detail"] == {"criterion": "c0"} and tries[1]["dir"].endswith("101_r0/retry_1")
    assert tries[0]["record"]["failed_phase"] == "open" and tries[0]["termination"] == "timeout_s"
    report = (root / "runs" / "eval" / "sys" / "report.md").read_text()
    assert "| 100 |" in report and "## " in report and "heldout" in report and "train" in report


def test_stages_one_by_one_and_set_filter(root):
    training_manifest(root)
    assert evaluate(root, "report")[0] == 0 and (root / "runs/eval/sys/report.md").is_file() and calls(root) == []
    rc, out, _ = evaluate(root, "sample", "--set", "train")
    assert rc == 0 and "sample train: 2 configs" in out and not (root / "runs/eval/sys/heldout").exists() and calls(root) == []
    assert evaluate(root, "sample")[0] == 0 and (root / "runs/eval/sys/heldout/state.json").is_file()
    rc, out, _ = evaluate(root, "check")
    assert rc == 0 and "check heldout in_range: PASS" in out and calls(root) == []
    assert evaluate(root, "rollout", "--set", "train")[0] == 0
    r = results(root)
    assert sorted(r["sets"]) == ["heldout", "train"] and not r["sets"]["heldout"].get("rollouts")
    assert len(r["sets"]["train"]["rollouts"]) == 2 and len(calls(root)) == 2
    assert evaluate(root, "rollout")[0] == 0 and len(calls(root)) == 2 + 3 + 1            # + 3 held-out first tries + 101's retry
    n = len(calls(root))
    assert evaluate(root, "all")[0] == 0 and len(calls(root)) == n                      # resume: nothing re-run


def test_a_set_filter_runs_only_that_set(root):
    training_manifest(root)
    rc, out, err = evaluate(root, "all", "--set", "train")
    assert rc == 0, err
    r = results(root)
    assert list(r["sets"]) == ["train"] and not (root / "runs/eval/sys/heldout").exists()
    assert sorted(verdicts(r)) == [0, 1]


def test_every_try_records_why_it_ended_and_the_limits_that_applied(root):
    training_manifest(root)
    ends = {100: "while", 101: "budget_s", 102: "wall_limit"}                 # train seeds 0, 1: success (the fake's default)
    rollout = SPEC["rollout"] | {"end_reasons": ends, "wall_s": 90}
    rc, out, err = evaluate(root, "all", spec=spec_of(root, rollout=rollout))
    assert rc == 0, err
    r = results(root)
    held, train = r["sets"]["heldout"], r["sets"]["train"]
    assert [t["termination"] for t in held["rollouts"]["101_r0"]["tries"]] == ["budget_s", "budget_s"]
    assert [len(e["tries"]) for e in held["rollouts"].values()] == [2, 2, 1]
    assert held["rollouts"]["102_r0"]["tries"][0]["termination"] == "wall_limit" and held["metrics"]["errors"] == 1
    assert held["metrics"]["terminations"] == {"while": 2, "budget_s": 2, "wall_limit": 1}
    assert train["metrics"]["terminations"] == {"success": 2}
    task = yaml.safe_load((REPO / "specs/tasks/open_fridge_door/task.yaml").read_text())
    want = {"budget_s": task["budget_s"], "phase_timeouts_s": {p["name"]: p["timeout_s"] for p in task["phases"]},
            "wall_s": 90, "ready_s": 180.0}
    assert held["rollout_policy"] == train["rollout_policy"] == want
    report = (root / "runs" / "eval" / "sys" / "report.md").read_text()
    assert "| termination | tries |\n|---|---|\n| budget_s | 2 |\n| while | 2 |\n| wall_limit | 1 |" in report
    assert "| success | 2 |" in report
    assert f"Rollout limits: budget_s {task['budget_s']}, phase_timeouts_s" in report and "wall_s 90" in report


def test_dry_run_prints_the_plan_and_touches_nothing(root):
    rc, out, _ = evaluate(root, "all", "--dry-run", spec=spec_of(root, ckpt={"source": "hf", "repo": "org/name"}))
    assert rc == 0 and "[dry-run] set heldout (heldout): 3 held-out configs, sobol sampler, pool [100, 109] + [110, 119]" in out
    assert "ckpt: hf {'repo': 'org/name'} (nothing resolved)" in out and "judge c0" in out and "workers: by free GPU memory" in out
    assert "rollout limits: budget_s 45.0, phase_timeouts_s {'approach': 20.0, 'grasp': 5.0, 'open': 15.0}, wall_s 600.0, ready_s 180.0" in out
    _, out, _ = evaluate(root, "all", "--dry-run", spec=spec_of(root, rollout={"plugin": "fake_eval_log", "wall_s": 90}))
    assert "wall_s 90, ready_s 180.0" in out
    assert not (root / "runs" / "eval").exists() and not (root / "runs" / "ckpt_cache").exists() and calls(root) == []


# ------------------------------------------------------------------ relative paths follow the CLI's root, from any directory
def relative_spec(root, **edits) -> dict:
    """spec_of with a repo spec's relative paths: `train:` and the training spec's `out` relative to the root (as the
    checkpoint path already is); `out` stays absolute."""
    (root / "train.yaml").write_text(yaml.safe_dump(TRAIN | {"out": "train_run"}))
    return spec_of(root, train="train.yaml", **edits)


@pytest.fixture
def elsewhere(tmp_path):
    d = tmp_path / "elsewhere"
    d.mkdir()
    return d


def test_relative_paths_follow_the_root_from_another_directory(root, elsewhere):
    spec = relative_spec(root)
    training_manifest(root, spec=spec)
    rc, out, err = evaluate(root, "check", "--set", "heldout", spec=spec, cwd=elsewhere)
    assert rc == 0 and "check heldout seeds_disjoint: PASS" in out and "training_configs" not in out, err  # the state is found
    rc, out, err = evaluate(root, "sample", "--set", "train", spec=spec, cwd=elsewhere)
    assert rc == 0 and "sample train: 2 configs" in out, err
    rc, out, _ = evaluate(root, "all", "--dry-run", spec=spec, cwd=elsewhere)                  # the task is found
    assert rc == 0 and "rollout limits: budget_s 45.0, phase_timeouts_s {'approach': 20.0, 'grasp': 5.0, 'open': 15.0}" in out
    rc, _, err = evaluate(root, "rollout", "--set", "train", spec=spec, cwd=elsewhere)
    assert rc == 0, err
    assert results(root)["ckpt"]["path"] == str(root / "runs" / "ckpts" / "c") and not any(elsewhere.iterdir())


def test_a_run_from_another_directory_gives_the_results_of_a_run_from_the_root(root, elsewhere):
    training_manifest(root, spec=relative_spec(root))
    got = {}
    for name, cwd in (("from_elsewhere", elsewhere), ("from_root", root)):
        rc, out, err = evaluate(root, "all", spec=relative_spec(root, out=str(root / "runs" / "eval" / name)), cwd=cwd)
        assert rc == 0, err
        got[name] = verdicts(results(root, name)), [line for line in out.splitlines() if line.startswith(("sample ", "check "))]
    assert got["from_elsewhere"] == got["from_root"] and got["from_root"][0] == EXPECTED


# ------------------------------------------------------------------ the results do not depend on the worker count
def test_workers_1_and_3_give_identical_results(root, tmp_path_factory):
    training_manifest(root)
    spec = spec_of(root, rollouts=2, rollout=SPEC["rollout"] | {"delay_s": 0.2})
    texts = []
    for w in (1, 3):
        (root / "runs" / "eval" / "sys").parent.mkdir(parents=True, exist_ok=True)
        rc, out, err = evaluate(root, "all", "--workers", str(w), spec=spec)
        assert rc == 0, err
        texts.append((root / "runs/eval/sys/results.json").read_text())
        texts.append((root / "runs/eval/sys/report.md").read_text())
        shutil.rmtree(root / "runs" / "eval" / "sys")
        (root / "calls.log").unlink()
    assert texts[0] == texts[2] and texts[1] == texts[3]
    assert len(json.loads(texts[0])["sets"]["heldout"]["rollouts"]) == 6


def test_workers_flag_runs_rollouts_in_parallel(root):
    training_manifest(root)
    spec = spec_of(root, rollouts=2, retries=0, rollout=SPEC["rollout"] | {"delay_s": 0.6, "fail_seeds": []},
                   sets={"heldout": HELDOUT})
    t0 = time.time()
    assert evaluate(root, "rollout", "--workers", "6", spec=spec)[0] == 0
    assert time.time() - t0 < 6 * 0.6 + 1                                              # 6 rollouts of 0.6 s: well under serial + startup


# ------------------------------------------------------------------ interrupt and resume
def test_sigint_exits_130_and_the_rerun_completes_the_rest(root):
    training_manifest(root)
    spec = spec_of(root, rollouts=3, rollout=SPEC["rollout"] | {"delay_s": 0.7}, run={"workers": 1})
    (root / "spec.yaml").write_text(yaml.safe_dump(spec, sort_keys=False))
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"} | {
        "EVAL_PLUGIN_PATH": str(TESTS), "DATAGEN_PLUGIN_PATH": str(REPO / "components" / "datagen" / "tests"),
        "FAKE_EVAL_LOG": str(root / "calls.log")}
    p = subprocess.Popen([sys.executable, str(root / "revolve"), "evaluate", str(root / "spec.yaml"), "rollout"], stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True, cwd=root, env=env)
    for _ in range(300):
        if len(calls(root)) >= 3:
            break
        time.sleep(0.1)
    p.send_signal(signal.SIGINT)
    out, err = p.communicate(timeout=60)
    assert p.returncode == 130 and "Traceback" not in err
    done = set(calls(root))
    assert 3 <= len(done) < 15
    rc, _, err = evaluate(root, "rollout", spec=spec)
    assert rc == 0, err
    again = calls(root)[len(done):]
    assert not done & set(again)                                                      # what finished before the signal is kept
    assert len(verdicts(results(root))) == 5 and len(results(root)["sets"]["heldout"]["rollouts"]) == 9
    assert (root / "runs/eval/sys/results.json").is_file()


# ------------------------------------------------------------------ failures: exit codes
def test_a_check_that_fails_exits_1(root):
    training_manifest(root, touched=(105,))                                           # the training run touched a held-out pool seed
    rc, out, err = evaluate(root, "check")
    assert rc == 1 and "check heldout seeds_disjoint: FAIL (seeds also used by training [105])" in out and "Traceback" not in err
    assert not results(root)["sets"]["heldout"]["checks"]["seeds_disjoint"]["ok"]


def test_a_realised_distance_is_an_alias_and_needs_no_training_state(root):
    spec = spec_of(root, sets={"heldout": HELDOUT | {"min_distance": {"value": 0.1, "realised": True}}})
    rc, out, err = evaluate(root, "check", spec=spec)
    assert rc == 0, err
    assert "check heldout training_configs: PASS (sampled-only" in out and "realised_min_distance" not in out
    assert (root / "runs/eval/sys/heldout/state.json").is_file()


def test_a_bad_spec_exits_2_naming_the_key(root):
    rc, _, err = evaluate(root, "all", spec=spec_of(root, retrys=1))
    assert rc == 2 and "retrys: unknown key" in err and "Traceback" not in err
    assert evaluate(root, "all", spec=spec_of(root) | {"train": str(root / "missing.yaml")})[0] == 2
    rc, _, err = evaluate(root, "all", spec=spec_of(root, sets={"h": {"count": 1, "pool": {"initial": [1, 2]}}}))
    assert rc == 2 and "sets.h.pool" in err


INVALID = {     # a plugin the spec names that does not exist, or bad plugin params -> what the one stderr line names
    "rollout": ({"rollout": {"plugin": "nope_rollout"}}, "nope_rollout"),
    "policy": ({"policy": {"plugin": "nope_policy"}}, "nope_policy"),
    "judge": ({"judge": {"criterion": "nope_judge"}}, "nope_judge"),
    "ckpt": ({"ckpt": {"source": "nope_source"}}, "nope_source"),
    "training": ({"training": {"plugin": "nope_training"}}, "nope_training"),
    "sim params": ({"policy": {"plugin": "oracle"}, "rollout": {"plugin": "sim", "bogus": 1}}, "bogus"),
    "oracle params": ({"policy": {"plugin": "oracle", "bogus": 1}}, "bogus"),
    "local ckpt params": ({"ckpt": {"source": "local"}}, "path"),
}


@pytest.mark.parametrize("case", INVALID)
def test_an_unknown_plugin_or_bad_plugin_params_exits_2_in_one_line(root, case):
    training_manifest(root)
    edits, named = INVALID[case]
    rc, _, err = evaluate(root, "all", spec=spec_of(root, **edits))
    assert rc == 2 and err.startswith("evaluate: ") and err.count("\n") == 1 and named in err, err
    assert calls(root) == [] and not (root / "runs" / "eval" / "sys" / "results.json").exists()


def test_the_expert_refuses_a_training_spec_its_generator_does_not_support_as_a_spec_error(root):
    (root / "train.yaml").write_text(yaml.safe_dump(TRAIN | {"out": str(root / "train_run"), "generator": {"plugin": "fake_eval"}}))
    rc, _, err = evaluate(root, "rollout", spec=spec_of(root, policy={"plugin": "expert"}, sets={"heldout": HELDOUT}))
    assert rc == 2 and err.startswith("evaluate: generator fake_eval: no expert for task") and "Traceback" not in err
    assert calls(root) == []


def test_a_changed_spec_refuses_the_existing_out_and_run_does_not_matter(root):
    training_manifest(root)
    assert evaluate(root, "all")[0] == 0
    rc, _, err = evaluate(root, "all", spec=spec_of(root, rollouts=2))
    assert rc == 1 and "another spec" in err
    assert evaluate(root, "all", spec=spec_of(root, run={"workers": 2}))[0] == 0


def test_a_checkpoint_with_new_contents_at_the_same_path_refuses_the_out(root):
    training_manifest(root)
    assert evaluate(root, "rollout")[0] == 0
    origin, n, ck = results(root)["ckpt"]["origin"], len(calls(root)), root / "runs" / "ckpts" / "c"
    config = json.loads((ck / "config.json").read_text())
    for name, new in (("model.safetensors", b"\1" * 16),                       # retrained: same config.json, same size
                      ("config.json", json.dumps(config | {"chunk_size": 64}).encode())):
        old = (ck / name).read_bytes()
        (ck / name).write_bytes(new)
        rc, _, err = evaluate(root, "rollout")
        assert rc == 1 and "another origin" in err and "Traceback" not in err, (name, err)
        assert len(calls(root)) == n and results(root)["ckpt"]["origin"] == origin   # nothing ran, run 1's ckpt kept
        (ck / name).write_bytes(old)
    assert evaluate(root, "rollout")[0] == 0 and len(calls(root)) == n            # the same checkpoint resumes


def test_a_checkpoint_changed_before_any_rollout_is_not_refused(root):
    training_manifest(root)
    assert evaluate(root, "sample")[0] == 0
    (root / "runs" / "ckpts" / "c" / "model.safetensors").write_bytes(b"\1" * 16)
    assert evaluate(root, "rollout")[0] == 0 and calls(root)


def test_a_served_checkpoint_is_blocked_on_the_sim_rollout(root):
    training_manifest(root)
    rc, _, err = evaluate(root, "rollout", spec=spec_of(root, rollout={"plugin": "sim"}))      # policy smolvla
    assert rc == 2 and "policy 'smolvla' is not available on the new simulator" in err and "Traceback" not in err
    assert not (root / "runs" / "eval" / "sys" / "results.json").exists()
    rc, out, err = evaluate(root, "all", "--dry-run", spec=spec_of(root, rollout={"plugin": "sim"}))
    assert rc == 2 and "not available on the new simulator" in err and not out                   # the dry run refuses it too
    rc, out, _ = evaluate(root, "check", "--dry-run", spec=spec_of(root, rollout={"plugin": "sim"}))
    assert rc == 0 and "rollout sim" in out                                                       # sample / check still work


@pytest.mark.parametrize("stage", ["all", "rollout"])
def test_the_dry_run_refuses_a_policy_the_sim_cannot_run_and_takes_one_it_can(root, stage):
    training_manifest(root)
    rc, out, err = evaluate(root, stage, "--dry-run", spec=spec_of(root, rollout={"plugin": "sim"}))      # policy smolvla
    assert rc == 2 and err.startswith("evaluate: ") and "not available on the new simulator" in err and not out
    oracle = {k: v for k, v in spec_of(root, policy={"plugin": "oracle"}, rollout={"plugin": "sim"}).items() if k != "ckpt"}
    rc, out, err = evaluate(root, stage, "--dry-run", "--set", "train", spec=oracle)
    assert rc == 0 and "policy oracle, rollout sim" in out and "Traceback" not in err, err
    assert not (root / "runs" / "eval" / "sys").exists()


def oracle_spec(root):
    """The oracle over a recorded training run (manifest.json: a passed episode with a bag per seed), sets train then
    heldout: the train configs replay their bags, the held-out ones have none."""
    training_manifest(root)
    (root / "train_run" / "manifest.json").write_text(json.dumps({"episodes": [
        {"seed": s, "passed": True, "bag": f"train/scene_{s}/bag"} for s in (0, 1, 2)]}))
    spec = spec_of(root, policy={"plugin": "oracle"}, sets={"train": SPEC["sets"]["train"], "heldout": HELDOUT})
    return {k: v for k, v in spec.items() if k != "ckpt"}


@pytest.mark.parametrize("stage", ["rollout", "all"])
def test_the_oracle_refuses_a_set_it_cannot_replay_before_the_first_rollout(root, stage):
    rc, _, err = evaluate(root, stage, spec=oracle_spec(root))
    assert rc == 1 and err.startswith("evaluate: policy oracle: no passed datagen episode") and "Traceback" not in err
    assert calls(root) == []                                                      # not one train rollout ran before it
    done = root / "runs" / "eval" / "sys" / "results.json"
    assert not done.exists() or not any(s.get("rollouts") for s in results(root)["sets"].values())


def test_the_oracle_rolls_out_the_set_it_can_replay(root):
    rc, _, err = evaluate(root, "rollout", "--set", "train", spec=oracle_spec(root))
    assert rc == 0, err
    assert len(calls(root)) == 2 and {int(c.split()[1]) for c in calls(root)} <= {0, 1, 2}
    assert not (root / "runs" / "eval" / "sys" / "heldout").exists()


def test_a_missing_ckpt_is_exit_1_and_an_unknown_plugin_exit_2(root):
    training_manifest(root)
    rc, _, err = evaluate(root, "rollout", spec=spec_of(root, ckpt={"source": "local", "path": "runs/ckpts/nope"}))
    assert rc == 1 and "ckpt runs/ckpts/nope: no config.json" in err and "Traceback" not in err
    rc, _, err = evaluate(root, "rollout", spec=spec_of(root, rollout={"plugin": "no_such_rollout"}))
    assert rc == 2 and "no rollout plugin 'no_such_rollout'" in err and "Traceback" not in err


# ------------------------------------------------------------------ the Hugging Face checkpoint, without a download
def test_hf_checkpoint_with_a_stubbed_download(root):
    training_manifest(root)
    hf = {"source": "hf", "repo": "org/name", "revision": "main", "subfolder": "checkpoints/last/pretrained_model"}
    log = root / "hf.log"
    env = {"EVAL_PLUGIN_PATH": os.pathsep.join([str(TESTS / "fake_hf"), str(TESTS)]), "FAKE_HF_LOG": str(log)}
    spec = spec_of(root, ckpt=hf, sets={"heldout": HELDOUT}, judge={"criterion": "c0"})
    rc, out, err = evaluate(root, "all", spec=spec, env=env)
    assert rc == 0, err
    sha = "0123456789abcdef0123456789abcdef01234567"
    ckpt = results(root)["ckpt"]
    assert ckpt["origin"]["source"] == "hf" and ckpt["origin"]["commit"] == sha and ckpt["origin"]["repo"] == "org/name"
    cache = root / "runs" / "ckpt_cache" / "hf" / "org__name" / sha / "checkpoints" / "last" / "pretrained_model"
    assert (cache / "config.json").is_file() and ckpt["path"] == str(cache)
    assert log.read_text().splitlines() == ["model_info org/name main",
                                            f"snapshot_download org/name {sha} ['checkpoints/last/pretrained_model/*']"]
    shutil.rmtree(root / "runs" / "eval")
    assert evaluate(root, "all", spec=spec, env=env)[0] == 0
    assert log.read_text().count("snapshot_download") == 1 and log.read_text().count("model_info") == 2   # cached: no second download


# ------------------------------------------------------------------ the repo's specs: valid, a dry run needs no run or checkpoint
@pytest.mark.parametrize("name, stage, rc, says", [
    ("fridge_panda_v2", "all", 2, "not available on the new simulator"),     # smolvla: blocked on the sim rollout
    ("fridge_panda_v2", "sample", 0, ""),
    ("drawer_so101xl_v2", "all", 0, ""),
    ("smoke_v2", "all", 0, ""),
])
def test_the_repo_specs_dry_run(name, stage, rc, says):
    r = subprocess.run([sys.executable, str(REVOLVE), "evaluate", f"specs/eval/{name}.yaml", stage, "--dry-run"],
                       capture_output=True, text=True, cwd=REPO)
    assert r.returncode == rc and says in r.stderr, r.stderr


@pytest.mark.skipif(not (REPO / "assets/generated_partnet/fridge/model.sdf").is_file(), reason="needs the kitchen assets")
def test_the_smoke_spec_writes_collision_free_instances_without_any_training_run(tmp_path):
    """Real plugins: the held-out instance of specs/eval/smoke_v2.yaml (scene_instance + collision_free on the fridge scene)."""
    raw = yaml.safe_load((REPO / "specs/eval/smoke_v2.yaml").read_text()) | {"out": str(tmp_path / "ev")}
    spec = tmp_path / "smoke.yaml"
    spec.write_text(yaml.safe_dump(raw))
    rc = subprocess.run([sys.executable, str(REVOLVE), "evaluate", str(spec), "check", "--set", "heldout"],
                        capture_output=True, text=True, cwd=REPO)
    assert rc.returncode == 0, rc.stderr
    scene = yaml.safe_load((tmp_path / "ev/heldout/scene_500/scene.yaml").read_text())
    config = json.loads((tmp_path / "ev/heldout/state.json").read_text())["splits"]["heldout"]["used"][0]["config"]
    assert scene["robot_start"]["base"][0] == pytest.approx(config["values"]["robot_start.x_m"], abs=1e-5)
    assert "check heldout min_distance: PASS" in rc.stdout
