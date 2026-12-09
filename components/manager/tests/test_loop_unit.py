"""Unit tests of loop.py's step processes: a step's wrapper that is gone (or never ran) is an attempt that did not succeed; a stalled
or cancelled one is killed; the GPU preflight (mocked) stops the experiment before a GPU step and while one runs, leaving the step
resumable; an edited spec is refused until --accept-spec-change. The processes are a real `python -c sleep` named like a wrapper."""
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "components" / "manager" / "src")]
from manager import cli  # noqa: E402
from manager import loop as L  # noqa: E402
from manager import plan as P  # noqa: E402

from revolve_common import job as J  # noqa: E402
from revolve_common import specs  # noqa: E402

SPEC = REPO / "specs" / "experiments" / "fridge_panda_v2.yaml"
SLEEP = "import time; time.sleep(60)"


@pytest.fixture
def procs():
    made = []

    def start(jd):
        p = subprocess.Popen([sys.executable, "-c", SLEEP, str(jd)], start_new_session=True)     # the job dir is in its command line
        made.append(p)
        while not L.alive(p.pid, str(jd)):                  # until it has exec'd
            time.sleep(0.01)
        return p
    yield start
    for p in made:
        p.kill()
        p.wait()


@pytest.fixture
def manager(tmp_path, monkeypatch):
    m = object.__new__(L.Manager)
    m.spec, m.e = SPEC, specs.load_experiment(SPEC)
    m.paths, m.poll_s, m.gpu_check_s, m.procs = P.Paths(tmp_path / "runs" / m.e.name), 0.05, 0.0, {}
    m.state = P.new_state(m.e, SPEC)
    monkeypatch.setattr(L.P, "step_params", lambda *a: {"commands": [], "watch": str(tmp_path)})
    monkeypatch.delenv("REVOLVE_STUB", raising=False)
    return m


def gpu_answers(monkeypatch, answers):
    """Mocked gpu.check: per call True (healthy) or an error text."""
    calls = []

    def check():
        calls.append(1)
        a = answers.pop(0)
        if a is not True:
            raise L.gpu.GpuError(f"GPU preflight failed: {a}")
        return "ok"
    monkeypatch.setattr(L.gpu, "check", check)
    return calls


def attempt(manager, jd, pid, k=0, step="datagen"):
    att = dict(n=0, job_dir=str(jd), pid=pid, state="running", started_at=time.time(), params={"watch": str(jd)})
    manager.state["turns"][k]["steps"][step].update(state="running", attempts=[att])
    return att


def test_alive_needs_the_job_dir_in_the_command_line(procs, tmp_path):
    p = procs(tmp_path / "job")
    assert L.alive(p.pid, str(tmp_path / "job")) and not L.alive(p.pid, str(tmp_path / "other")) and not L.alive(None, "x")
    p.kill()
    p.wait()
    assert not L.alive(p.pid, str(tmp_path / "job"))


def test_stop_step_cancels_the_wrapper_then_kills_it(procs, tmp_path):
    p = procs(tmp_path / "j")
    L.stop_step(dict(pid=p.pid, job_dir=str(tmp_path / "j")), grace_s=5)
    assert p.wait(timeout=5) == -15                          # SIGTERM was enough
    stubborn = subprocess.Popen([sys.executable, "-c", "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                                 "time.sleep(60)", str(tmp_path / "k")], start_new_session=True)
    time.sleep(0.5)
    L.stop_step(dict(pid=stubborn.pid, job_dir=str(tmp_path / "k")), grace_s=0.5)
    assert stubborn.wait(timeout=5) == -9


def test_newest_file_under_the_watched_dir(tmp_path):
    assert L.newest(tmp_path) == 0.0
    (tmp_path / "a" / "b").mkdir(parents=True)
    f = tmp_path / "a" / "b" / "x"
    f.write_text("1")
    assert L.newest(tmp_path) >= f.stat().st_mtime
    deep = tmp_path.joinpath(*"abcdefg")
    deep.mkdir(parents=True)
    (deep / "y").write_text("1")
    assert L.newest(tmp_path, depth=2) <= (tmp_path / "a" / "b").stat().st_mtime + 1


def test_a_gone_wrapper_without_a_result_is_lost_and_counts(manager, tmp_path):
    jd = tmp_path / "job"
    jd.mkdir()
    att = attempt(manager, jd, 2 ** 22 + 5)                  # no such process
    manager.watch(att, "datagen")
    assert att["state"] == "lost" and "no result.json" in att["error"]
    s = manager.state["turns"][0]["steps"]["datagen"]
    s["attempts"].append(dict(att, n=1))
    manager.run_step(0, "datagen")
    assert s["state"] == "failed" and "failed twice" in manager.state["error"]


def test_the_result_of_a_step_that_ended_is_read(manager, tmp_path):
    jd = tmp_path / "job"
    J.write_model(jd / J.RESULT, J.Result(job_id="j", state="failed", returncode=3, started_at=1.0, finished_at=2.0))
    att = attempt(manager, jd, 2 ** 22 + 5)
    manager.watch(att, "datagen")
    assert (att["state"], att["returncode"], att["error"]) == ("failed", 3, "exit 3")


def test_a_step_without_progress_is_stalled_and_cancelled(manager, procs, tmp_path):
    jd = tmp_path / "job"
    jd.mkdir()
    p = procs(jd)
    manager.procs[p.pid] = p
    manager.e = manager.e.model_copy(update={"stall_timeout_s": 0.3})
    att = attempt(manager, jd, p.pid)
    manager.watch(att, "datagen")
    assert att["state"] == "stalled" and "no progress" in att["error"]
    assert p.wait(timeout=5) == -15


def test_gpu_preflight_before_a_gpu_step(manager, monkeypatch):
    calls = gpu_answers(monkeypatch, ["nvidia-smi reports 'ERR!'"])
    manager.state["turns"][0]["steps"]["datagen"]["state"] = "running"
    monkeypatch.setattr(L.subprocess, "Popen", lambda *a, **k: pytest.fail("a step was started"))
    monkeypatch.setattr(manager, "save", lambda: None)
    assert manager.run() == 1
    st = manager.state
    assert st["status"] == "failed" and st["stop_reason"] == "gpu_unhealthy" and "ERR!" in st["error"]
    s = st["turns"][0]["steps"]["datagen"]
    assert s["state"] == "pending" and s["attempts"] == [] and len(calls) == 1          # resumable, nothing started


def test_no_preflight_for_cpu_steps_and_remote_training(manager, monkeypatch):
    assert manager.e.training.backend == "gpu_machine"
    assert not manager.needs_gpu("recipe") and not manager.needs_gpu("dataset") and not manager.needs_gpu("train")
    assert all(manager.needs_gpu(x) for x in P.GPU_STEPS)
    manager.e = manager.e.model_copy(update={"training": manager.e.training.model_copy(update={"backend": "local"})})
    assert manager.needs_gpu("train")
    monkeypatch.setenv("REVOLVE_STUB", "x.json")
    assert not manager.needs_gpu("datagen") and not manager.needs_gpu("train")


def test_gpu_dies_while_a_step_runs(manager, procs, monkeypatch, tmp_path):
    jd = tmp_path / "job"
    jd.mkdir()
    p = procs(jd)
    manager.procs[p.pid] = p
    gpu_answers(monkeypatch, ["nvidia-smi reports 'requires reset'"])
    att = attempt(manager, jd, p.pid)
    with pytest.raises(L.GpuUnhealthy, match="requires reset"):
        manager.watch(att, "eval_heldout")
    assert att["state"] == "gpu_unhealthy" and p.wait(timeout=5) == -15          # the step was cancelled


def test_a_changed_spec_is_refused_until_accepted(tmp_path, monkeypatch):
    """An edited yaml: the manager refuses it; resume --accept-spec-change records the new hash (the old one in spec_changes) and
    keeps the done steps."""
    name = "mt_accept_spec"
    spec = tmp_path / f"{name}.yaml"
    spec.write_text(SPEC.read_text().replace("name: fridge_panda_v2", f"name: {name}"))
    e = specs.load_experiment(spec)
    paths = P.Paths(REPO / "runs" / name)
    st = P.new_state(e, spec)
    st["turns"][0]["steps"]["datagen"]["state"] = "done"
    try:
        P.save(st, paths)
        spec.write_text(spec.read_text().replace("steps: 2000", "steps: 3000"))
        with pytest.raises(SystemExit, match="--accept-spec-change"):
            L.Manager(spec)
        started = []
        monkeypatch.setattr(cli.subprocess, "Popen", lambda *a, **k: started.append(a) or type("P", (), {"pid": 1})())
        assert cli.start(str(spec), resume=True, accept_spec_change=True) == 0 and len(started) == 1
        new = P.read(paths.exp / "state.json")
        assert new["spec_sha256"] == P.spec_hash(spec, specs.load_experiment(spec)) and new["spec_changes"][0]["old"] == st["spec_sha256"]
        assert new["turns"][0]["steps"]["datagen"]["state"] == "done"
        L.Manager(spec)                                  # accepted: no refusal now
    finally:
        shutil.rmtree(paths.exp, ignore_errors=True)
