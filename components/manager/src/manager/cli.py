"""Host side of ./revolve run | resume | status | stop <experiment> (a name under specs/experiments/ or a yaml path).

  run      starts the manager (detached, python -m manager.loop) on a NEW experiment; its output goes to runs/<exp>/manager.log.
           --dry-run: prints the steps and commands of the first --turns turns (default 2), nothing written or started
           start(entrypoint=): what the steps run instead of ./revolve; only a Python caller (the tests) can give one
  resume   the same on an existing runs/<exp>/state.json (done steps are kept, running ones re-attached);
           accept_spec_change: the yaml (or a spec it names) was edited since the run started (the manager refuses that otherwise):
           its new hash goes into state.json, the old one into spec_changes; done steps are not redone
  status   per turn the steps, the held-out and mined success rates + the running step's live progress (training step / loss);
           with `recovery.quota: recipe`, per source and phase the episodes asked and recorded, and why they are short
  stop     kills the manager, cancels the running step; state "stopped"
"""
from __future__ import annotations

import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

from revolve_common import specs
from revolve_common import stop as S

from . import check
from . import loop as L
from . import plan as P

REPO = L.REPO


def spec_of(arg):
    p = Path(arg)
    if p.suffix in (".yaml", ".yml") and p.is_file():
        return p.resolve()
    st = P.read(REPO / "runs" / arg / "state.json")
    if st is not None:                   # an experiment that ran: its spec (tests keep theirs outside specs/)
        return Path(st["spec"])
    p = REPO / "specs" / "experiments" / f"{arg}.yaml"
    if not p.is_file():
        raise SystemExit(f"no experiment {arg!r} ({p})")
    return p


def pid_file(paths):
    return paths.exp / "manager.pid"


def manager_pid(paths):
    """The pid of the running manager of this experiment, else None."""
    f = pid_file(paths)
    pid = int(f.read_text()) if f.is_file() and f.read_text().strip().isdigit() else None
    return pid if pid and L.alive(pid, "manager.loop") else None


def load(arg):
    """The experiment of `arg`, its bound specs checked by the components' loaders (SystemExit with every problem); what it asks of
    its recovery specs beyond their quota is warned about."""
    spec = spec_of(arg)
    e = specs.load_experiment(spec)
    if errs := check.bound(e):
        raise SystemExit("\n".join([f"{spec}: a component refuses the specs of the loop", *(f"  {x}" for x in errs)]))
    for w in specs.quota_warnings(e, REPO):
        print(f"WARN {w}", file=sys.stderr)
    return spec, e


def start(arg, resume, accept_spec_change=False, entrypoint=None):
    spec, e = load(arg)
    paths = P.Paths(REPO / "runs" / e.name)
    have = (paths.exp / "state.json").is_file()
    if resume and not have:
        raise SystemExit(f"nothing to resume: no {paths.exp / 'state.json'} (use ./revolve run {arg})")
    if not resume and have:
        raise SystemExit(f"{paths.exp} exists: ./revolve resume {e.name} (or move it away for a fresh run)")
    if manager_pid(paths):
        raise SystemExit(f"the manager of {e.name} is already running (pid {manager_pid(paths)})")
    if resume and accept_spec_change:
        st = P.read(paths.exp / "state.json")
        new = P.spec_hash(spec, e)
        if st["spec_sha256"] != new:
            st.setdefault("spec_changes", []).append(dict(old=st["spec_sha256"], new=new,
                                                          at=time.strftime("%Y-%m-%dT%H:%M:%S%z")))
            st["spec_sha256"] = new
            P.save(st, paths)
    paths.exp.mkdir(parents=True, exist_ok=True)
    log = paths.exp / "manager.log"
    with open(log, "a") as f:
        f.write(f"\n==== {'resume' if resume else 'run'} {time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n")
        f.flush()
        argv = [sys.executable, "-m", "manager.loop", str(spec), *([str(entrypoint)] if entrypoint else [])]
        proc = subprocess.Popen(argv, cwd=REPO, env=L.env(), stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
    pid_file(paths).write_text(str(proc.pid))
    print(f"{'resumed' if resume else 'started'} {e.name}: pid {proc.pid}, log {log.relative_to(REPO)}; ./revolve status {e.name}")
    return 0


def exp_of(arg):
    p = Path(arg)
    return specs.load_experiment(p).name if p.suffix in (".yaml", ".yml") and p.is_file() else arg


def stop(arg):
    exp = exp_of(arg)
    paths = P.Paths(REPO / "runs" / exp)
    if pid := manager_pid(paths):
        os.kill(pid, signal.SIGTERM)
    st = P.read(paths.exp / "state.json")
    if st is not None:
        cancelled = False
        for t in st["turns"]:
            for s in t["steps"].values():
                for a in s["attempts"]:
                    if a["state"] == "running":
                        L.stop_step(a)
                        cancelled = True
                        a.update(state="stopped", error="./revolve stop")      # not a failure: resume relaunches it
                if s["state"] == "running":
                    s["state"] = "pending"
        if cancelled or st["status"] == "running":      # also a failed run that left its step running
            st.update(status="stopped", stop_reason=None, error=None)
        P.save(st, paths)
    print(f"stopped {exp}")
    return 0


def commands_of(params):
    return [shlex.join(["./revolve", *c[2:]]).replace(f"{REPO}/", "") for c in params["commands"]]


def dry_run(arg, turns):
    """The steps and commands of the first `turns` turns, as the loop would run them (outputs a step makes are assumed)."""
    spec, e = load(arg)
    paths = P.Paths(REPO / "runs" / e.name)
    st = P.new_state(e, spec)
    print(f"{e.name}: max_turns {e.max_turns}, stop {e.stop.mode} of " + "; ".join(S.text(c) for c in e.stop.conditions))
    for k in range(min(turns, e.max_turns)):
        if k:
            st["turns"].append(P.new_turn(k))
        print(f"turn {k}")
        for step in P.steps_of(k):
            if why := P.skip_reason(st, e, k, step):
                print(f"  {step}: skipped ({why})")
                continue
            p = P.step_params(st, k, step, e, paths)
            print(f"  {step}:", *commands_of(p), sep="\n    ")
            made = {"dataset": str(paths.dataset(k) if k else paths.datagen / "datasets" / "train"), "val_dataset": None}
            st["turns"][k]["steps"][step].update(state="done", outputs=made if step in ("datagen", "dataset") else {})
    return 0


def fmt_table(name, o):
    rate = lambda n: f"{n}/{o['rollouts']}"        # noqa: E731
    lines = [f"    {name}: first try {rate(o['first_try_passed'])}, with retries {rate(o['passed_with_retries'])}"]
    lines += [f"      {s}: {r['first_try_passed']}/{r['rollouts']} first try" for s, r in o["sets"].items() if len(o["sets"]) > 1]
    return lines


def status(arg):
    exp = exp_of(arg)
    paths = P.Paths(REPO / "runs" / exp)
    st = P.read(paths.exp / "state.json")
    if st is None:
        raise SystemExit(f"no experiment state at {paths.exp}")
    stop_rule = specs.load_experiment(st["spec"]).stop
    out = [f"{exp}: {st['status']}" + (f", stop: {st['stop_reason']}" if st["stop_reason"] else "") +
           (f" ({st['stop_condition']})" if st.get("stop_condition") else "") +
           f" (manager {'running' if manager_pid(paths) else 'not running'})" + (f"\n  error: {st['error']}" if st["error"] else ""),
           f"  stop when: {stop_rule.mode} of " + "; ".join(S.text(c) for c in stop_rule.conditions)]
    for t in st["turns"]:
        s = t["steps"]
        out.append(f"  turn {t['turn']}: " + ", ".join(
            f"{n} {x['state']}" + (f" x{len(x['attempts'])}" if len(x["attempts"]) > 1 else "") for n, x in s.items()))
        d, tr = s["dataset" if t["turn"] else "datagen"]["outputs"], s["train"]["outputs"]
        if d or tr:
            out.append(f"    data: {d.get('episodes', '-')} episodes; train: {tr.get('steps', '-')} steps, "
                       f"final loss {tr.get('final_loss', '-')}")
        for n in ("recover", "dagger"):
            if o := s.get(n, {}).get("outputs"):
                out.append(f"    {n}: {o['episodes']} episodes" + (f" in {o['rounds']} rounds" if o.get("rounds", 1) > 1 else "")
                           + (f", {len(o['errors'])} could not be run" if o.get("errors") else ""))
                out += [f"      {r['source']} {r['phase']}: {r['got']} of {r['asked']} asked"
                        + (f", short: {r['short']}" if r["short"] else "") for r in o.get("asked", [])]
                out += [f"      {job}: {why}" for job, why in o.get("errors", {}).items()]
        for n in ("eval_heldout", "eval_mined"):
            if s[n]["outputs"]:
                out += fmt_table(n.split("_", 1)[1], s[n]["outputs"])
        for n, x in s.items():
            if x["state"] == "running" and x["attempts"]:
                a = x["attempts"][-1]
                live = P.read(Path(a["job_dir"]) / "status.json") or {}
                prog = {k: v for k, v in (live.get("progress") or {}).items() if k not in ("losses", "running")}
                rounds = f"round {len(x['rounds']) + 1}, " if x.get("rounds") else ""
                out.append(f"    live {n} ({rounds}attempt {a['n']}, pid {a['pid']}, {time.time() - a['started_at']:.0f} s): {prog}")
                if live.get("last_line"):
                    out.append(f"      last line: {live['last_line'][-160:]}")
    print("\n".join(out))
    return 0
