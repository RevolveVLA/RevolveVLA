"""The manager: runs the experiment loop (plan.py) one step at a time, each step in its own process.

  python -m manager.loop <experiment.yaml> [entrypoint]     (on the host, in the repo's venv; ./revolve run / resume start it, detached;
                                                            entrypoint: what the steps run instead of ./revolve, for tests)

A step is `revolve_common.wrapper --job-dir <step dir>` running manager.steps (the component commands, `./revolve datagen ...`),
in a session of its own, so it outlives the manager; the commands start their own sims and containers. The manager reads the
step's status.json (progress and last line, as the wrapper's /status serves them) and result.json.

Monitoring: a step whose progress, last line and newest file under its output directory do not change for stall_timeout_s is
cancelled (SIGTERM to its wrapper, which cancels the commands, then SIGKILL): attempt "stalled".
Failure policy: a failed or stalled step is retried once (the components resume from their state), then the experiment stops with
status failed and the error in summary.json. A DAgger step that runs in rounds (`recovery.fill`) has that per round. Resume: state.json is written before a step's process starts; a restarted manager
re-attaches to a step process that is still running, or reads the result.json of one that finished meanwhile; a step that is
done is never run again.
GPU preflight: before a step that needs the GPU (plan.GPU_STEPS; train only on the local backend) and every REVOLVE_GPU_CHECK_S
(60) while it runs, nvidia-smi (revolve_common.gpu). A GPU in a broken state (ERR!, "requires reset") stops the experiment at
once with stop_reason gpu_unhealthy; the step is not counted as failed, so `./revolve resume` after a reboot carries on.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path

from revolve_common import gpu
from revolve_common import job as J
from revolve_common import specs

from . import plan as P

REPO = P.REPO
FAILED = ("failed", "stalled", "cancelled", "lost")
GRACE_S = 60.0          # a cancelled step's commands get this long to stop their containers (training waits 20 s for one) before SIGKILL


def say(msg):
    print(f"{time.strftime('%H:%M:%S')} manager: {msg}", flush=True)


def env():
    """The environment of the manager and its steps: the shell's, with revolve_common and manager importable from the repo (and not the
    host's PYTHONPATH, ROS: ./revolve drops it too)."""
    return {**os.environ, "PYTHONPATH": f"{REPO}/common{os.pathsep}{REPO}/components/manager/src"}


def step_name(exp, k, step, n):
    return f"{exp}-t{k}-{step}-a{n}"


def argv_of(pid) -> list[str]:
    """The command line of a live process; [] for one that is gone, a zombie or unreadable."""
    try:
        if Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z":
            return []
        return Path(f"/proc/{pid}/cmdline").read_bytes().decode(errors="replace").split("\0")[:-1]
    except (OSError, IndexError):
        return []


def alive(pid, arg):
    """A live process `pid` started with the argument `arg` (a pid may be reused)."""
    return arg in argv_of(pid)


def is_wrapper(pid, job_dir):
    """The step's wrapper, as spawn() starts it: exactly, so a `tail -f` of the job's files is not taken for it."""
    return argv_of(pid)[1:5] == ["-m", "revolve_common.wrapper", "--job-dir", str(job_dir)]


def is_step(pid, job_dir):
    """The step's own process, as the wrapper starts it (the job's command)."""
    return argv_of(pid)[1:] == ["-m", "manager.steps", str(job_dir)]


def all_pids():
    return map(int, filter(str.isdigit, os.listdir("/proc")))


def wrapper_of(job_dir):
    """The pid of the step's wrapper, found by its command line: the job dir names it even when the manager died before saving the pid."""
    return next((pid for pid in all_pids() if is_wrapper(pid, job_dir)), None)


def step_groups(job_dir) -> set[int]:
    """The process groups of a step: its wrapper's and its own (the wrapper starts manager.steps in a session of its own). Only those
    two processes count, and only as the leader of their group: nothing else that names the job dir is touched."""
    found = set()
    for pid in all_pids():
        if is_wrapper(pid, job_dir) or is_step(pid, job_dir):
            try:
                if os.getpgid(pid) == pid:
                    found.add(pid)
            except OSError:
                pass
    return found


def spawn(job_dir, grace_s=None):
    """The step's wrapper, in a session of its own (it outlives the manager), without an HTTP server. Its commands get `grace_s`
    (default GRACE_S) to stop after a cancel."""
    grace_s = grace_s or GRACE_S
    with open(Path(job_dir) / "wrapper.log", "ab") as log:
        return subprocess.Popen([sys.executable, "-m", "revolve_common.wrapper", "--job-dir", str(job_dir), "--no-http",
                                 "--grace-s", str(grace_s)], cwd=REPO, env=env(), stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)


def stop_step(att, grace_s=None):
    """Cancel a step: SIGTERM to its wrapper, which cancels the commands and kills them after its grace (to the step's own group when
    the wrapper is gone); the manager waits a little longer (`grace_s`, default GRACE_S + 15), then whatever is left in the step's two
    process groups gets SIGKILL."""
    grace_s = grace_s or GRACE_S + 15
    jd = att["job_dir"]
    groups = step_groups(jd)                    # before the SIGTERM: a leader may end and leave members of its group behind
    pid = att.get("pid")
    if not is_wrapper(pid, jd):
        pid = wrapper_of(jd)
    for target in [pid] if pid else [-pgid for pgid in groups]:       # a negative pid: the whole group
        try:
            os.kill(target, signal.SIGTERM)
        except OSError:
            pass
    end = time.time() + grace_s
    while (is_wrapper(pid, jd) if pid else step_groups(jd)) and time.time() < end:
        time.sleep(0.2)
    for pgid in groups | step_groups(jd):
        try:
            os.killpg(pgid, signal.SIGKILL)
        except OSError:                         # the group is empty, or (another user's) not ours to kill
            pass


def newest(watch, depth=4):
    """The newest mtime of a file or directory under `watch`, `depth` levels down."""
    top, best = Path(watch), 0.0
    for root, dirs, files in os.walk(top):
        if len(Path(root).relative_to(top).parts) >= depth:
            dirs.clear()
        for n in (*dirs, *files):
            try:
                best = max(best, os.stat(os.path.join(root, n)).st_mtime)
            except OSError:
                pass
    return best


class GpuUnhealthy(Exception):
    pass


class Manager:
    def __init__(self, spec_path, entrypoint=REPO / "revolve"):
        self.spec = Path(spec_path).resolve()
        self.e = specs.load_experiment(self.spec)
        self.paths = P.Paths(REPO / "runs" / self.e.name, entrypoint)
        self.poll_s = float(os.environ.get("REVOLVE_POLL_S", "5"))
        self.gpu_check_s = float(os.environ.get("REVOLVE_GPU_CHECK_S", "60"))
        self.procs = {}                                   # pid -> Popen, so a step that ended is reaped
        self.state = P.read(self.paths.exp / "state.json") or P.new_state(self.e, self.spec)
        if self.state["spec_sha256"] != P.spec_hash(self.spec, self.e):
            raise SystemExit(f"{self.spec} or a component spec it names changed since this experiment started (state.json "
                             f"spec_sha256); restore it, `./revolve resume {self.e.name} --accept-spec-change` to carry on with it, "
                             f"or start a new experiment under another name")

    def save(self):
        P.save(self.state, self.paths)

    def run(self):
        st = self.state
        st["status"], st["stop_reason"], st["error"] = "running", None, None
        st.pop("stop_condition", None)
        P.reopen(st, self.e)
        self.save()
        t = self.e.training
        say(f"experiment {self.e.name}: max_turns {self.e.max_turns}, training {t.mode} on {t.backend}")
        try:
            while True:
                act = P.next_action(st, self.e)
                if act[0] == "stop":
                    st["status"] = "failed" if act[1] == "failed" else "done"
                    st["stop_reason"] = act[1]
                    if len(act) > 2:
                        st["stop_condition"] = act[2]
                    say(f"stop: {act[1]}" + (f" ({act[2]})" if len(act) > 2 else "") + (f" ({st['error']})" if st["error"] else ""))
                    break
                if act[0] == "turn":
                    st["turns"].append(P.new_turn(act[1]))
                    say(f"turn {act[1]}")
                elif act[0] == "skip":
                    st["turns"][act[1]]["steps"][act[2]].update(state="skipped", reason=act[3])
                    say(f"turn {act[1]} {act[2]}: skipped ({act[3]})")
                else:
                    self.run_step(act[1], act[2])
                self.save()
        except P.HeldoutLeak as e:
            st.update(status="failed", stop_reason="heldout_leak", error=f"held-out data would reach training: {e}")
            say(st["error"])
        except GpuUnhealthy as e:
            st.update(status="failed", stop_reason="gpu_unhealthy", error=str(e))
            for s in st["turns"][-1]["steps"].values():
                if s["state"] == "running":
                    s["state"] = "pending"             # not a failure: resume relaunches it
            say(f"stop: gpu_unhealthy ({e}); ./revolve resume {self.e.name} once the GPU is healthy")
        except Exception as e:                         # a bug or an unreadable file: failed with the error, never left `running`
            traceback.print_exc()
            error = f"{type(e).__name__}: {e}"
            if left := self.left_running():            # not killed (hours of training): the error says so
                error += (f"; still running: {', '.join(left)} (`./revolve resume {self.e.name}` re-attaches, "
                          f"`./revolve stop {self.e.name}` cancels)")
            st.update(status="failed", stop_reason="error", error=error)
            say(f"stop: error ({st['error']})")
        self.save()
        return 0 if st["status"] == "done" else 1

    def left_running(self):
        """The steps whose process still runs -> ["turn K <step> (pid P)"]."""
        return [f"turn {t['turn']} {name} (pid {a['pid']})" for t in self.state["turns"] for name, s in t["steps"].items()
                for a in s["attempts"][-1:] if a["state"] == "running" and self.running(a)]

    def needs_gpu(self, step):
        return step in P.GPU_STEPS or (step == "train" and self.e.training.backend == "local")

    def gpu_preflight(self, k, step):
        try:
            gpu.check()
        except gpu.GpuError as e:
            raise GpuUnhealthy(f"turn {k} {step}: {e}") from None

    # -------------------------------------------------- one step (launch or re-attach, retry once, more rounds)
    def run_step(self, k, step):
        s = self.state["turns"][k]["steps"][step]
        while True:
            att = s["attempts"][-1] if s["attempts"] else None
            if att is None or att["state"] != "running":
                r = len(s.get("rounds", [])) + 1
                failed = [a for a in s["attempts"][s.get("since", 0):]
                          if a["state"] in FAILED and a.get("params", {}).get("round", 1) == r]
                if len(failed) >= 2:
                    s["state"] = "failed"
                    self.state["error"] = f"turn {k} {step}: failed twice (last: {failed[-1].get('error')})"
                    return
                params = P.step_params(self.state, k, step, self.e, self.paths)
                if self.needs_gpu(step):
                    self.gpu_preflight(k, step)
                att = self.launch(k, step, len(s["attempts"]), params, s)
            else:
                say(f"turn {k} {step}: re-attaching to {step_name(self.e.name, k, step, att['n'])} (pid {att.get('pid')})")
            if att["state"] == "running":
                self.watch(att, step)
            if att["state"] == "succeeded":
                outputs, err = P.collect(step, att["params"])
                if err is None:
                    outputs = P.finish(s, self.e, step, att["params"], outputs)
                    if outputs is None:
                        say(f"turn {k} {step}: round {len(s['rounds'])} got {s['rounds'][-1]['got']}, still short: another round")
                        self.save()                   # the finished round, before the next one exists
                        continue
                    s.update(state="done", outputs=outputs)
                    say(f"turn {k} {step}: done {json.dumps({x: y for x, y in outputs.items() if x not in ('sets', 'items')})}")
                    return
                att.update(state="failed", error=err)
            say(f"turn {k} {step} attempt {att['n']}: {att['state']} ({att.get('error')})")
            self.save()

    def launch(self, k, step, n, params, s):
        name = step_name(self.e.name, k, step, n)
        jd = self.paths.step_dir(k, step, n)
        jd.mkdir(parents=True, exist_ok=True)
        for f in (J.STATUS, J.RESULT, J.LOG):
            (jd / f).unlink(missing_ok=True)
        J.write_model(jd / J.JOB, J.Job(id=name, component="manager", command=[sys.executable, "-m", "manager.steps", str(jd)],
                                        params={**params, "exp": self.e.name, "step": step, "turn": k, "attempt": n}))
        att = dict(n=n, job_dir=str(jd), pid=None, state="running", started_at=time.time(), params=params)
        s["attempts"].append(att)
        s["state"] = "running"
        self.save()                                   # before the process exists: a resume finds it or relaunches
        proc = spawn(jd)
        self.procs[proc.pid] = proc
        att["pid"] = proc.pid
        self.save()
        say(f"turn {k} {step} attempt {n}: started {name} (pid {proc.pid})")
        return att

    def running(self, att):
        proc = self.procs.get(att["pid"])
        if proc:
            return proc.poll() is None
        att["pid"] = att["pid"] or wrapper_of(att["job_dir"])         # a crash between Popen and the pid's save
        return is_wrapper(att["pid"], att["job_dir"])

    def watch(self, att, step=None):
        jd, name = Path(att["job_dir"]), Path(att["job_dir"]).name
        stall = self.e.stall_timeout_s
        last, t_change = None, time.time()
        gpu_step, t_gpu = step is not None and self.needs_gpu(step), time.time()
        while True:
            res = J.read_result(jd)
            if res is None and not self.running(att):
                res = J.read_result(jd)               # written just before the process ended
                if res is None:
                    stop_step(att)                    # the wrapper may have died alone: no second copy next to its step
                    att.update(state="lost", error="step process gone, no result.json", finished_at=time.time(),
                               wall_s=round(time.time() - att["started_at"], 1))
                    return
            if res is not None:
                att.update(state=res.state, returncode=res.returncode, progress=res.progress,
                           error=res.error or (f"exit {res.returncode}" if res.returncode else None),
                           finished_at=time.time(), wall_s=round(time.time() - att["started_at"], 1))
                return
            if gpu_step and time.time() - t_gpu > self.gpu_check_s:
                t_gpu = time.time()
                try:
                    gpu.check()
                except gpu.GpuError as e:
                    say(f"{name}: {e}: cancelling")
                    stop_step(att)
                    att.update(state="gpu_unhealthy", error=str(e), finished_at=time.time(),
                               wall_s=round(time.time() - att["started_at"], 1))
                    raise GpuUnhealthy(f"{name}: {e}") from None
            st = J.read_status(jd)
            fp = json.dumps([st and st.progress, st and st.last_line, newest(att["params"].get("watch", jd))])
            if fp != last:
                last, t_change = fp, time.time()
                att["progress"] = (st.progress if st else None) or {}
                self.save()
            elif time.time() - t_change > stall:
                say(f"{name}: no progress for {stall:.0f} s: cancelling")
                stop_step(att)
                att.update(state="stalled", error=f"stalled: no progress for {stall:.0f} s", finished_at=time.time(),
                           wall_s=round(time.time() - att["started_at"], 1))
                return
            time.sleep(self.poll_s)


def main(argv=None):
    return Manager(*(argv or sys.argv[1:])).run()


if __name__ == "__main__":
    sys.exit(main())
