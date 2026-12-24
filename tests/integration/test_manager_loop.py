"""The manager loop against a stub ./revolve (stub_revolve.py, $REVOLVE_CLI): the manager process, the step processes, their commands, the
wrapper's status files, stall kill, retry, kill + resume are real; the components' work is scripted. No docker, GPU or simulator. ~1 min."""
import json
import os
import signal
import sys
import time
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "components" / "manager" / "src")]
from manager import cli, loop  # noqa: E402

ROOT = REPO / "runs" / "manager_tests"
EXAMPLE = REPO / "specs" / "experiments" / "fridge_panda_v2.yaml"


def experiment(name, max_turns, script, monkeypatch, stall=6, stop=None):
    """specs/experiments/<name>.yaml like the example (its component specs), local training, the stop rule given."""
    d = yaml.safe_load(EXAMPLE.read_text())
    d.update(name=name, max_turns=max_turns, stall_timeout_s=stall)
    d["training"].update(backend="local", steps=20, batch_size=2)
    d["training"].pop("settings")
    d.pop("stop") if stop is None else d.update(stop=stop)
    spec = ROOT / "specs" / "experiments" / f"{name}.yaml"
    spec.parent.mkdir(parents=True, exist_ok=True)
    spec.write_text(yaml.safe_dump(d, sort_keys=False))
    if (REPO / "runs" / name).exists():
        cli.stop(name)
        import shutil
        shutil.rmtree(REPO / "runs" / name)
    stub = ROOT / f"{name}.stub.json"
    stub.write_text(json.dumps(script))
    monkeypatch.setenv("REVOLVE_CLI", str(REPO / "tests" / "integration" / "stub_revolve.py"))      # the steps' commands
    monkeypatch.setenv("REVOLVE_STUB", str(stub))
    monkeypatch.setenv("REVOLVE_GPU_PREFLIGHT", "0")
    monkeypatch.setenv("REVOLVE_POLL_S", "0.3")
    return spec


def state(name):
    return json.loads((REPO / "runs" / name / "state.json").read_text())


def wait(pred, name, timeout=120):
    t0 = time.time()
    while time.time() - t0 < timeout:
        f = REPO / "runs" / name / "state.json"
        if f.is_file():
            try:
                st = state(name)
            except json.JSONDecodeError:
                st = None
            if st and pred(st):
                return st
        time.sleep(0.3)
    log = REPO / "runs" / name / "manager.log"
    raise AssertionError(f"timeout; manager.log tail:\n{log.read_text()[-3000:] if log.is_file() else '-'}")


def finished(st):
    return st["status"] in ("done", "failed")


def calls(name):
    return [json.loads(x) for x in (REPO / "runs" / name / "stub_calls.jsonl").read_text().splitlines()]


def log_of(name):
    return (REPO / "runs" / name / "manager.log").read_text()


def processes(name):
    """The live processes of this experiment (the manager, its wrappers and steps): their command lines name its run dir."""
    return [pid for pid in loop.all_pids() if pid != os.getpid() and any(f"runs/{name}/" in a for a in loop.argv_of(pid))]


@pytest.fixture
def cleanup():
    names = []
    yield names
    for n in names:
        cli.stop(n)


def test_three_turns_recovery_kill_resume_stop_condition(monkeypatch, capsys, cleanup):
    name = "mt_loop"
    cleanup.append(name)
    spec = experiment(name, 4, dict(durations={"t1/train": 6}, passed={"0": 2, "1": 5, "2": 10}), monkeypatch)
    assert cli.start(str(spec), resume=False) == 0
    with pytest.raises(SystemExit):
        cli.start(str(spec), resume=False)              # one manager per experiment

    def t1_training(st):
        a = st["turns"][1]["steps"]["train"]["attempts"] if len(st["turns"]) > 1 else []
        return bool(a) and "step" in (a[-1].get("progress") or {})
    st = wait(t1_training, name)
    att = st["turns"][1]["steps"]["train"]["attempts"][0]
    pid = att["pid"]
    capsys.readouterr()
    cli.status(name)
    out = capsys.readouterr().out
    assert "live train" in out and "'loss'" in out and "heldout: first try 2/10" in out, out

    os.kill(cli.manager_pid(loop.P.Paths(REPO / "runs" / name)), signal.SIGKILL)   # the manager dies mid-job; the step keeps running
    time.sleep(1)
    assert loop.is_wrapper(pid, att["job_dir"]) and cli.manager_pid(loop.P.Paths(REPO / "runs" / name)) is None
    assert cli.start(name, resume=True) == 0
    st = wait(finished, name)
    log = log_of(name)
    assert st["status"] == "done" and st["stop_reason"] == "condition", log[-3000:]
    assert st["stop_condition"] == "heldout.success_rate ge 1.0 (now 1.000)" and f"re-attaching to {name}-t1-train-a0 (pid {pid})" in log
    assert len(st["turns"]) == 3
    ran = [(c["turn"], c["step"], c["part"]) for c in calls(name)]
    assert len(ran) == len(set(ran)), ran               # nothing redone, the re-attached training included
    assert len(st["turns"][1]["steps"]["train"]["attempts"]) == 1
    t0, t1, t2 = (t["steps"] for t in st["turns"])
    assert [s["state"] for s in t0.values()] == ["done"] * 4
    assert [s["state"] for s in t1.values()] == ["done"] * 7
    assert t2["eval_mined"]["state"] == "skipped"       # the stop rule is met: nothing follows
    assert t1["recover"]["outputs"]["episodes"] == 2 and t1["recipe"]["outputs"]["items"] == {"train": 1, "val": 1}
    assert yaml.safe_load((REPO / "runs" / name).joinpath("turn_1/specs/recipe.yaml").read_text())["out"] == f"runs/{name}/turn_1/recipe"
    # a turn trains on its own dataset (turn 0: datagen's) from the previous checkpoint
    run = REPO / "runs" / name
    for k in range(3):
        t = json.loads((run / f"turn_{k}" / "ckpt" / "train.json").read_text())
        assert t["prev"] == (None if k == 0 else str(run / f"turn_{k - 1}" / "ckpt"))
        assert t["dataset"] == str(run / ("datagen/datasets/train" if k == 0 else f"turn_{k}/dataset"))
        assert t["val_dataset"] == (None if k == 0 else str(run / f"turn_{k}" / "dataset_val"))
    s = json.loads((run / "summary.json").read_text())
    assert s["status"] == "done" and [t["heldout"]["heldout.success_rate"] for t in s["turns"]] == [0.2, 0.5, 1.0]
    capsys.readouterr()
    cli.status(name)
    assert "stop: condition (heldout.success_rate ge 1.0" in capsys.readouterr().out
    time.sleep(1)
    assert not processes(name)


def test_stall_kill_retry_and_max_turns(monkeypatch, cleanup):
    name = "mt_stall"
    cleanup.append(name)
    spec = experiment(name, 2, dict(hang={"t0/train": 1}, fail={"t1/recipe": 1}), monkeypatch, stall=4)
    assert cli.start(str(spec), resume=False) == 0
    st = wait(finished, name)
    assert st["status"] == "done" and st["stop_reason"] == "max_turns", log_of(name)[-3000:]
    tr = st["turns"][0]["steps"]["train"]["attempts"]
    assert [a["state"] for a in tr] == ["stalled", "succeeded"]
    assert not loop.is_wrapper(tr[0]["pid"], tr[0]["job_dir"])            # the stalled step was cancelled
    rc = st["turns"][1]["steps"]["recipe"]["attempts"]
    assert [a["state"] for a in rc] == ["failed", "succeeded"] and rc[0]["error"] == "exit 1"
    assert st["turns"][1]["steps"]["eval_mined"]["state"] == "skipped" and len(st["turns"]) == 2     # the last turn


def test_failed_twice_stops_with_error_and_a_resume_tries_again(monkeypatch, cleanup):
    name = "mt_fail"
    cleanup.append(name)
    spec = experiment(name, 1, dict(fail={"t0/train": 2}), monkeypatch)
    assert cli.start(str(spec), resume=False) == 0
    st = wait(finished, name)
    assert st["status"] == "failed" and st["stop_reason"] == "failed"
    assert [a["state"] for a in st["turns"][0]["steps"]["train"]["attempts"]] == ["failed", "failed"]
    s = json.loads((REPO / "runs" / name / "summary.json").read_text())
    assert "turn 0 train: failed twice" in s["error"]
    assert st["turns"][0]["steps"]["eval_heldout"]["state"] == "pending"
    assert [c["step"] for c in calls(name)].count("train") == 2
    (ROOT / f"{name}.stub.json").write_text("{}")                        # the cause is gone: a resume tries the step again
    assert cli.start(name, resume=True) == 0
    st = wait(lambda s: finished(s) and s["status"] == "done", name)
    assert st["stop_reason"] == "max_turns" and st["error"] is None and st["turns"][0]["steps"]["train"]["state"] == "done"
    assert [a["state"] for a in st["turns"][0]["steps"]["train"]["attempts"]] == ["failed", "failed", "succeeded"]


def test_heldout_never_trains(monkeypatch, cleanup):
    name = "mt_leak"
    cleanup.append(name)
    spec = experiment(name, 3, dict(leak={"1": True}), monkeypatch)
    assert cli.start(str(spec), resume=False) == 0
    st = wait(finished, name)
    assert st["status"] == "failed" and st["stop_reason"] == "heldout_leak", log_of(name)[-2000:]
    assert "under a held-out set" in st["error"]
    assert st["turns"][1]["steps"]["dataset"]["state"] == "pending"
    assert not [c for c in calls(name) if c["turn"] == 1 and c["step"] in ("dataset", "train")]


def test_stop_by_a_plateau_rule(monkeypatch, cleanup):
    name = "mt_plateau"
    cleanup.append(name)
    stop = {"any": [{"metric": "heldout.success_rate", "plateau": {"patience": 1, "min_delta": 0.05}}]}
    spec = experiment(name, 5, dict(passed={"0": 3, "1": 6, "2": 6}), monkeypatch, stop=stop)
    assert cli.start(str(spec), resume=False) == 0
    st = wait(finished, name)
    assert st["status"] == "done" and st["stop_reason"] == "condition" and len(st["turns"]) == 3, log_of(name)[-2000:]
    assert st["stop_condition"].startswith("heldout.success_rate plateau (patience 1, min_delta 0.05)")


def test_stop_cancels_the_running_step(monkeypatch, cleanup):
    name = "mt_stop"
    cleanup.append(name)
    spec = experiment(name, 2, dict(durations={"t0/datagen": 60}), monkeypatch)
    assert cli.start(str(spec), resume=False) == 0
    st = wait(lambda s: s["turns"][0]["steps"]["datagen"]["attempts"] and s["turns"][0]["steps"]["datagen"]["attempts"][0]["pid"], name)
    att = st["turns"][0]["steps"]["datagen"]["attempts"][0]
    assert cli.stop(name) == 0
    assert not loop.is_wrapper(att["pid"], att["job_dir"]) and not processes(name)
    st = state(name)
    assert st["status"] == "stopped" and st["turns"][0]["steps"]["datagen"]["state"] == "pending"
    assert st["turns"][0]["steps"]["datagen"]["attempts"][0]["state"] == "stopped"
