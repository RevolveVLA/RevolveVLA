"""Unit tests of loop.py's step processes: a step's wrapper that is gone (or never ran) is an attempt that did not succeed; a stalled
or cancelled one is killed; the GPU preflight (mocked) stops the experiment before a GPU step and while one runs, leaving the step
resumable; an edited spec is refused until --accept-spec-change. The processes are real step wrappers with a sleeping command."""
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


def sleeping_job(jd, seconds=60, command=None):
    """job.json of a step whose command sleeps (`command`: another one)."""
    command = command or [sys.executable, "-c", f"import time; time.sleep({seconds})"]
    J.write_model(Path(jd) / J.JOB, J.Job(id="j", component="test", command=[sys.executable, "-m", "manager.steps", str(jd)],
                                          params={"commands": [command]}))


def until(what, wait_s=20.0):
    end = time.time() + wait_s
    while not what():
        assert time.time() < end, "timed out"
        time.sleep(0.05)


@pytest.fixture
def procs():
    """Real step wrappers (spawn) with a sleeping command."""
    made = []

    def start(jd, seconds=60):
        sleeping_job(jd, seconds)
        p = L.spawn(jd)
        made.append((p, jd))
        until(lambda: (J.read_status(jd) or J.Status(job_id="j")).pid and L.is_wrapper(p.pid, jd))
        return p
    yield start
    for p, jd in made:
        L.stop_step(dict(pid=p.pid, job_dir=str(jd)), grace_s=5)
        p.kill()
        p.wait()


@pytest.fixture
def manager(tmp_path, monkeypatch):
    m = object.__new__(L.Manager)
    m.spec, m.e = SPEC, specs.load_experiment(SPEC)
    m.paths, m.poll_s, m.gpu_check_s, m.procs = P.Paths(tmp_path / "runs" / m.e.name), 0.05, 0.0, {}
    m.state = P.new_state(m.e, SPEC)
    monkeypatch.setattr(L.P, "step_params", lambda *a: {"commands": [], "watch": str(tmp_path)})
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


def test_only_the_wrapper_and_the_steps_own_process_are_the_steps(procs, tmp_path):
    jd = tmp_path / "j"
    p = procs(jd)
    step = J.read_status(jd).pid
    until(lambda: L.is_step(step, jd))
    assert L.is_wrapper(p.pid, jd) and L.wrapper_of(str(jd)) == p.pid and L.step_groups(str(jd)) == {p.pid, step}
    assert not L.is_wrapper(p.pid, tmp_path / "other") and not L.is_step(None, jd) and L.wrapper_of(str(tmp_path / "other")) is None
    assert L.alive(p.pid, "--no-http") and not L.alive(p.pid, "no-http")             # a whole argument, not a part of one


def bystander(tmp_path, *args):
    """A process of the user's that names the step's files, in a group of its own: e.g. `tail -f <job dir>/stdout.log`."""
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", *map(str, args)], start_new_session=True)
    until(lambda: L.alive(p.pid, str(args[0])))
    return p


def test_a_stop_leaves_other_processes_that_name_the_job_dir_alone(procs, tmp_path):
    jd = tmp_path / "j"
    others = [bystander(tmp_path, jd), bystander(tmp_path, jd / "stdout.log"),
              bystander(tmp_path, "-m", "revolve_common.wrapper", "--job-dir", jd),      # the same words, not the wrapper's argv
              bystander(tmp_path, "-m", "manager.steps", jd)]
    try:
        p = procs(jd)
        L.stop_step(dict(pid=p.pid, job_dir=str(jd)), grace_s=10)
        assert p.wait(timeout=5) is not None
        time.sleep(0.2)
        assert [o.poll() for o in others] == [None] * 4
        L.stop_step(dict(pid=others[0].pid, job_dir=str(jd)), grace_s=1)             # a reused pid: not signalled either
        assert others[0].poll() is None
    finally:
        for o in others:
            o.kill()
            o.wait()


def test_a_process_that_may_not_be_killed_does_not_abort_the_stop(procs, monkeypatch, tmp_path):
    jd = tmp_path / "j"
    p = procs(jd)

    def refused(*a):
        raise PermissionError(1, "Operation not permitted")
    with monkeypatch.context() as m:
        m.setattr(L.os, "killpg", refused)
        m.setattr(L.os, "kill", refused)
        L.stop_step(dict(pid=p.pid, job_dir=str(jd)), grace_s=0.3)
    assert p.poll() is None


STUBBORN = """
import subprocess, signal, sys, time
signal.signal(signal.SIGTERM, signal.SIG_IGN)      # a command that only SIGKILL ends, and the grandchild it starts
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(300)"], preexec_fn=lambda: signal.signal(signal.SIGTERM, signal.SIG_IGN))
open(sys.argv[1], "w").write(str(child.pid))
time.sleep(300)
"""
LEAVES_ONE = """
import subprocess, signal, sys, time
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(300)"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         preexec_fn=lambda: signal.signal(signal.SIGTERM, signal.SIG_IGN))
time.sleep(0.5)
open(sys.argv[1], "w").write(str(child.pid))
time.sleep(300)
"""


def gone(pid, wait_s=5.0):
    """The process is no more (a zombie waiting for its parent is none either)."""
    end = time.time() + wait_s
    while time.time() < end:
        try:
            if Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z":
                return True
        except OSError:
            return True
        time.sleep(0.05)
    return False


def stubborn_step(tmp_path, grace_s=None, script_text=STUBBORN):
    """A step whose command starts a grandchild and, with STUBBORN, both ignore SIGTERM -> (the wrapper, the grandchild's pid, the
    job dir)."""
    jd = tmp_path / "job"
    script, pidfile = tmp_path / "stubborn.py", tmp_path / "grandchild.pid"
    script.write_text(script_text)
    sleeping_job(jd, command=[sys.executable, str(script), str(pidfile)])
    wrapper = L.spawn(jd, grace_s)
    until(lambda: pidfile.is_file() and pidfile.read_text())
    return wrapper, int(pidfile.read_text()), jd


def test_a_cancelled_step_leaves_nothing_behind_after_the_grace(tmp_path):
    wrapper, grandchild, jd = stubborn_step(tmp_path, grace_s=1)
    L.stop_step(dict(pid=wrapper.pid, job_dir=str(jd)), grace_s=20)
    assert wrapper.wait(timeout=5) is not None and gone(grandchild)


def test_the_manager_kills_the_steps_own_group_when_the_wrapper_is_slower(tmp_path):
    wrapper, grandchild, jd = stubborn_step(tmp_path, grace_s=300)          # the wrapper would wait five minutes
    L.stop_step(dict(pid=wrapper.pid, job_dir=str(jd)), grace_s=1)
    assert wrapper.wait(timeout=5) is not None and gone(grandchild) and not L.step_groups(str(jd))


def test_a_grandchild_that_outlives_the_steps_leader_is_killed(tmp_path):
    """The command ends on the SIGTERM, so manager.steps and the wrapper end too; what stays in the step's group still gets SIGKILL."""
    wrapper, grandchild, jd = stubborn_step(tmp_path, script_text=LEAVES_ONE)
    L.stop_step(dict(pid=wrapper.pid, job_dir=str(jd)), grace_s=20)
    assert wrapper.wait(timeout=5) is not None and gone(grandchild)


def test_a_stalled_step_is_killed_with_its_children(manager, monkeypatch, tmp_path):
    monkeypatch.setattr(L, "GRACE_S", 1.0)
    wrapper, grandchild, jd = stubborn_step(tmp_path)
    manager.procs[wrapper.pid] = wrapper
    manager.e = manager.e.model_copy(update={"stall_timeout_s": 0.5})
    att = attempt(manager, jd, wrapper.pid)
    manager.watch(att, "datagen")
    assert att["state"] == "stalled" and gone(grandchild) and not L.step_groups(str(jd))


def test_the_wrapper_gets_a_grace_longer_than_the_slowest_teardown(procs, tmp_path):
    assert L.GRACE_S > 20 + 20                                          # training stops its container with a 20 s timeout
    w = procs(tmp_path / "job")
    args = L.argv_of(w.pid)
    assert float(args[args.index("--grace-s") + 1]) == L.GRACE_S and "--no-http" in args


def test_a_wrapper_whose_pid_was_never_saved_is_re_attached(manager, procs, tmp_path):
    """The manager died between starting the wrapper and saving its pid: the resume finds it by its job dir, not a lost step run twice."""
    jd = tmp_path / "job"
    wrapper = procs(jd, 1.5)
    att = attempt(manager, jd, None)
    manager.watch(att, "datagen")
    assert att["state"] == "succeeded" and att["pid"] == wrapper.pid
    wrapper.wait(timeout=5)


def test_a_stop_cancels_a_wrapper_whose_pid_was_never_saved(procs, tmp_path):
    jd = tmp_path / "job"
    wrapper = procs(jd)
    L.stop_step(dict(pid=None, job_dir=str(jd)), grace_s=20)
    assert wrapper.wait(timeout=5) is not None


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


CLEANS_UP = """
import signal, sys, time
from pathlib import Path
def stop(*_):
    Path(sys.argv[1] + ".cleaned").write_text("")
    sys.exit(143)
signal.signal(signal.SIGTERM, stop)
Path(sys.argv[1]).write_text("0")
time.sleep(300)
"""


def test_a_step_whose_wrapper_died_alone_is_cancelled_before_it_counts_as_lost(manager, tmp_path):
    """Else the next attempt would run next to it. The command gets the SIGTERM, to stop the containers it started."""
    wrapper, _, jd = stubborn_step(tmp_path, script_text=CLEANS_UP)
    manager.procs[wrapper.pid] = wrapper
    wrapper.kill()
    wrapper.wait()
    assert L.step_groups(str(jd))                            # the step outlives its wrapper
    att = attempt(manager, jd, wrapper.pid)
    manager.watch(att, "datagen")
    assert att["state"] == "lost" and not L.step_groups(str(jd))
    assert (tmp_path / "grandchild.pid.cleaned").is_file()


def test_the_result_of_a_step_that_ended_is_read(manager, tmp_path):
    jd = tmp_path / "job"
    J.write_model(jd / J.RESULT, J.Result(job_id="j", state="failed", returncode=3, started_at=1.0, finished_at=2.0))
    att = attempt(manager, jd, 2 ** 22 + 5)
    manager.watch(att, "datagen")
    assert (att["state"], att["returncode"], att["error"]) == ("failed", 3, "exit 3")


def test_a_step_without_progress_is_stalled_and_cancelled(manager, procs, tmp_path):
    jd = tmp_path / "job"
    p = procs(jd)
    manager.procs[p.pid] = p
    manager.e = manager.e.model_copy(update={"stall_timeout_s": 0.3})
    att = attempt(manager, jd, p.pid)
    manager.watch(att, "datagen")
    assert att["state"] == "stalled" and "no progress" in att["error"]
    assert p.wait(timeout=5) == 128 + 15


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


def test_gpu_dies_while_a_step_runs(manager, procs, monkeypatch, tmp_path):
    jd = tmp_path / "job"
    p = procs(jd)
    manager.procs[p.pid] = p
    gpu_answers(monkeypatch, ["nvidia-smi reports 'requires reset'"])
    att = attempt(manager, jd, p.pid)
    with pytest.raises(L.GpuUnhealthy, match="requires reset"):
        manager.watch(att, "eval_heldout")
    assert att["state"] == "gpu_unhealthy" and p.wait(timeout=5) == 128 + 15     # the step was cancelled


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


def test_a_resume_gives_a_failed_step_two_new_attempts(manager, monkeypatch):
    s = manager.state["turns"][0]["steps"]["datagen"]
    s.update(state="failed", attempts=[dict(n=0, state="failed"), dict(n=1, state="failed")])
    launched = []

    def launch(k, step, n, params, s_):
        att = dict(n=n, state="failed", error="exit 1")
        s_["attempts"].append(att)
        launched.append(n)
        return att
    monkeypatch.setattr(manager, "launch", launch)
    monkeypatch.setattr(manager, "save", lambda: None)
    P.reopen(manager.state, manager.e)
    manager.run_step(0, "datagen")
    assert launched == [2, 3] and s["state"] == "failed" and "failed twice" in manager.state["error"]


def test_an_error_while_watching_says_which_step_still_runs(manager, procs, monkeypatch):
    jd = manager.paths.step_dir(0, "datagen", 0)
    p = procs(jd)
    manager.procs[p.pid] = p
    attempt(manager, jd, p.pid)
    monkeypatch.setattr(L.J, "read_status", lambda d: (_ for _ in ()).throw(ValueError("half-written")))
    monkeypatch.setattr(manager, "gpu_preflight", lambda *a: None)
    monkeypatch.setattr(manager, "needs_gpu", lambda step: False)
    assert manager.run() == 1
    st = manager.state
    assert st["status"] == "failed" and "half-written" in st["error"] and p.poll() is None              # not killed
    assert f"still running: turn 0 datagen (pid {p.pid})" in st["error"] and "./revolve stop" in st["error"]
    assert st["turns"][0]["steps"]["datagen"]["state"] == "running"                     # a resume re-attaches to it


def test_stop_cancels_the_step_a_failed_run_left(procs):
    name = "mt_stop_left"
    paths = P.Paths(REPO / "runs" / name)
    jd = paths.step_dir(0, "datagen", 0)
    st = P.new_state(specs.load_experiment(SPEC), SPEC)
    try:
        p = procs(jd)
        st.update(status="failed", stop_reason="error", error="ValueError: x; still running: turn 0 datagen")
        st["turns"][0]["steps"]["datagen"].update(state="running", attempts=[dict(n=0, job_dir=str(jd), pid=p.pid, state="running")])
        P.save(st, paths)
        assert cli.stop(name) == 0
        assert p.wait(timeout=10) is not None
        new = P.read(paths.exp / "state.json")
        assert (new["status"], new["stop_reason"], new["error"]) == ("stopped", None, None)
        assert new["turns"][0]["steps"]["datagen"]["state"] == "pending"
    finally:
        shutil.rmtree(paths.exp, ignore_errors=True)


def test_an_unexpected_error_fails_the_experiment_with_it(manager, monkeypatch):
    monkeypatch.setattr(manager, "save", lambda: None)
    manager.state.update(status="done", stop_reason="condition", stop_condition="heldout.success_rate ge 1.0")
    monkeypatch.setattr(L.P, "step_params", lambda *a: (_ for _ in ()).throw(KeyError("manifest")))
    assert manager.run() == 1
    st = manager.state
    assert st["status"] == "failed" and st["stop_reason"] == "error" and "KeyError" in st["error"] and "manifest" in st["error"]
    assert "stop_condition" not in st                                  # the earlier run's verdict is not carried over
    assert "still running" not in st["error"]


def test_a_resume_forgets_the_earlier_stop(manager, monkeypatch):
    monkeypatch.setattr(manager, "save", lambda: None)
    manager.state.update(status="done", stop_reason="max_turns", stop_condition="x")
    seen = []
    monkeypatch.setattr(L.P, "next_action", lambda st, e: seen.append((st["stop_reason"], "stop_condition" in st)) or ("stop", "failed"))
    manager.run()
    assert seen == [(None, False)]


def test_a_resume_between_two_rounds_launches_the_next_one_only(manager, monkeypatch):
    """The manager died after a round was saved: that round is not run again, and its failure does not count against the next."""
    manager.e = manager.e.model_copy(update={"recovery": manager.e.recovery.model_copy(update={"fill": specs.Fill(max_rounds=3)})})
    manager.state["turns"].append(P.new_turn(1))
    s = manager.state["turns"][1]["steps"]["dagger"]
    s.update(state="running", rounds=[dict(episodes=4, errors={}, got={"grasp": 4})],
             attempts=[dict(n=0, state="failed", params={}), dict(n=1, state="succeeded", params={})])
    launched = []

    def launch(k, step, n, params, st):
        launched.append((n, params["round"]))
        st["attempts"].append(dict(n=n, state="running" if not launched[:-1] else "succeeded", params=params))
        return st["attempts"][-1]
    monkeypatch.setattr(L.P, "step_params",
                        lambda state, *a: dict(source="dagger", asked={"grasp": 10}, round=len(s["rounds"]) + 1))
    monkeypatch.setattr(manager, "launch", launch)
    monkeypatch.setattr(manager, "needs_gpu", lambda step: False)
    monkeypatch.setattr(manager, "watch", lambda att, step: att.update(state="failed" if len(launched) == 1 else "succeeded"))
    monkeypatch.setattr(L.P, "collect", lambda step, params: (dict(episodes=6, errors={}, got={"grasp": 6}), None))
    manager.run_step(1, "dagger")
    assert launched == [(2, 2), (3, 2)] and s["state"] == "done"                  # round 2 once failed, once good
    assert s["outputs"]["episodes"] == 10 and s["outputs"]["rounds"] == 2 and s["outputs"]["asked"][0]["got"] == 10
