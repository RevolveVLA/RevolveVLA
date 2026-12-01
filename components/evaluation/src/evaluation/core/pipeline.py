"""sample -> check -> rollout -> recover -> report, over injected plugins.

`sample` builds every eval set (configs + start dirs, resumable), `check` reports the sets' checks, `rollout` walks each
set's configs x `rollouts` (core/walk.py: parallel, retries, resume) and judges every try, `report` writes report.md.
`recover` (only with a coupled `recovery:`, a `Follow`): what follows the rollouts on the same worker slots (their failures'
recovery) is done during `rollout`; this stage takes what is left (committed rollouts not yet taken, unfinished tasks), then judges
it and appends its report. Stages that need a built set build it (idempotent), so each can run alone. Everything is kept in
`<out>/results.json` (core/results.py), saved after every rollout, so a killed run resumes; a changed spec hash refuses an
existing `out`, and so does a checkpoint whose resolved origin differs from the one its rollouts were made with (new contents
at the same path).
Layout: `<out>/<set>/<seed>_r<i>/` (+ `retry_<j>/`). `abort` stops what the sample and rollout stages started (docker jobs)
when the run is interrupted."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Mapping, Sequence

from .errors import EvalError
from .interfaces import Built, CkptSource, EvalSet, Follow, Judge, Policy, Rollout
from .results import Results
from .runner import check_chunk_size
from .spec import EvalSpec
from .task import load_task
from .termination import rollout_policy
from .walk import RetryPolicy, Walk

STAGES = ("sample", "check", "rollout", "recover", "report")


class PipelineError(EvalError):
    pass


@dataclass
class PluginSet:
    sets: Mapping[str, EvalSet] = field(default_factory=dict)      # by set name
    ckpt: CkptSource | None = None
    policy: Policy | None = None
    rollout: Rollout | None = None
    judge: Judge | None = None
    follow: Follow | None = None                                   # the coupled recovery


class Pipeline:
    def __init__(self, spec: EvalSpec, plugins: PluginSet, out: Path, dry_run: bool = False,
                 log: Callable[[str], None] = print, abort: Callable[[], None] | None = None):
        self.spec, self.plugins, self.out, self.dry_run, self.log, self.abort = spec, plugins, out, dry_run, log, abort
        self.gui = not spec.run.headless
        self.workers = (spec.run.workers or 1) if spec.run.headless else 1     # sample stage; a GUI run has one window
        self.results = Results.open(out / "results.json", spec.hash)
        self._built: dict[str, Built] = {}

    def rollout_workers(self) -> int:
        """Rollouts at a time: the GUI's one, `run.workers`, else the rollout plugin's default (free GPU memory)."""
        if self.gui:
            return 1
        return self.spec.run.workers or self.plugins.rollout.default_workers(self.plugins.policy)

    def run(self, stages: Sequence[str] = STAGES, sets: Sequence[str] | None = None) -> bool:
        """Run `stages` on `sets` (default all); False when a check failed."""
        if unknown := [n for n in sets or () if n not in self.spec.sets]:
            raise PipelineError(f"unknown set {unknown} (sets: {list(self.spec.sets)})")
        names = [n for n in self.spec.sets if sets is None or n in sets]
        if self.dry_run:
            self._plan(stages, names)
            return True
        self.out.mkdir(parents=True, exist_ok=True)
        self.results.data["training"] = {"plugin": self.spec.training.plugin, **self.spec.training.params}
        ok = True
        for stage in stages:
            ok &= getattr(self, f"_{stage}")(names) is not False
        return ok

    def _plan(self, stages, names):
        s, say = self.spec, lambda m: self.log(f"[dry-run] {m}")
        say(f"stages: {', '.join(stages)}; out {self.out}")
        say(f"ckpt: {s.ckpt.source} {dict(s.ckpt.params)} (nothing resolved)" if s.ckpt else "ckpt: none")
        say(f"policy {s.policy.plugin}, rollout {s.rollout.plugin}, judge {s.judge.plugin}, "
            f"runner {s.runner.describe()}")
        if s.runner.warning:
            say(f"warning: {s.runner.warning}")
        if s.coupled:
            say(f"recovery: {s.recovery.spec} on the same worker slots (stage recover)")
        runs = 0
        for n in names:
            t = s.sets[n]
            pool = " + ".join(f"[{lo}, {hi}]" for lo, hi in t.pool.ranges()) if t.pool else ""
            md = f", min_distance {t.min_distance.value}" if t.min_distance else ""
            what = (f"{t.count} configs from training split {t.source!r}" if t.kind == "train" else
                    f"{t.count} {'held-out' if t.kind == 'heldout' else t.kind} configs, {t.sampler.strategy} sampler, pool {pool}{md}")
            say(f"set {n} ({t.plugin}): {what}")
            runs += t.count * s.rollouts
        say(f"{s.rollouts} rollouts per config, retries {s.retries}: {runs} first tries, "
            f"up to {runs * (1 + s.retries)} runs")
        workers = self.workers if s.run.workers or self.gui else "by free GPU memory"
        say(f"workers: {workers}, {'headless' if s.run.headless else 'gui'}")
        say("rollout limits: " + ", ".join(f"{k} {v}" for k, v in rollout_policy(
            load_task(s.train.task, s.root), s.rollout.params).items()))

    # ---------------------------------------------------------------- stages
    def _build(self, name: str) -> Built:
        if name not in self._built:
            self._built[name] = self.plugins.sets[name].build(self.spec.sets[name], self.out, self.workers, self.abort)
            self.log(f"sample {name}: {len(self._built[name].items)} configs")
        return self._built[name]

    def _sample(self, names):
        for n in names:
            self._build(n)

    def _check(self, names) -> bool:
        ok = True
        for n in names:
            for check, r in self._build(n).checks.items():
                self.log(f"check {n} {check}: {'PASS' if r.ok else 'FAIL'}" + (f" ({r.reason})" if r.reason else ""))
                ok &= r.ok
            self.results.set(n)["checks"] = {c: r.to_dict() for c, r in self._build(n).checks.items()}
        self.results.save()
        return ok

    def _rollout(self, names):
        p, s = self.plugins, self.spec
        if p.policy.needs_ckpt and s.ckpt is None:
            raise PipelineError(f"policy {s.policy.plugin!r} needs a `ckpt:`")
        ckpt = p.ckpt.resolve() if p.ckpt and p.policy.needs_ckpt else None
        self.results.keep_ckpt(ckpt and {"path": ckpt.path, "origin": ckpt.origin})
        built = {n: self._build(n) for n in names}
        if s.runner.warning:
            self.log(f"warning: {s.runner.warning}")
        chunk_size = check_chunk_size(s.runner, ckpt)
        r = s.runner
        self.results.data["runner"] = {"n_action_steps": r.n_action_steps, "actions_per_chunk": r.actions_per_chunk,
                                       "chunk_size_threshold": r.chunk_size_threshold, "aggregate": r.aggregate,
                                       "ckpt_chunk_size": chunk_size, "text": r.describe()}
        task = load_task(s.train.task, s.root)
        policy = rollout_policy(task, s.rollout.params)
        walk = self._walk(ckpt, task)
        self.results.data["leakage"] = s.leakage()
        try:
            for item in (it for b in built.values() for it in b.items):     # refuse a config the policy cannot run up front
                p.policy.client_args(item, ckpt)                             # (a served policy starts its service here)
            for n in names:
                self.results.set(n)["rollout_policy"] = policy
                self.results.set(n)["configs"] = [dict(c.config.to_dict(), scene=str(c.scene)) for c in built[n].items]
                walk.run(n, built[n], s.rollouts, self.results.rollouts(n), lambda k, e, n=n: self.results.commit(n, k, e),
                         self.plugins.follow)
        finally:
            getattr(p.policy, "close", lambda: None)()
            self._summary()

    def _walk(self, ckpt, task) -> Walk:
        p, s = self.plugins, self.spec
        return Walk(p.rollout, p.policy, p.judge, RetryPolicy(s.retries), s.runner, ckpt, task, self.out,
                    self.rollout_workers(), self.gui, self.log, self.abort)

    def _recover(self, names) -> bool | None:
        """No rollout: what follows the committed ones on the slots (the coupled recovery's leftovers), then its verdict."""
        follow = self.plugins.follow
        if follow is None:
            return None
        walk = self._walk(None, load_task(self.spec.train.task, self.spec.root))
        for n in names:
            walk.run(n, self._build(n), self.spec.rollouts, self.results.rollouts(n), None, follow, pending=False)
        return follow.check()

    def _report(self, names):
        kinds = {n: "seen" if t.kind == "train" else "new" for n, t in self.spec.sets.items()}
        text = self.results.report(self.spec.judge.plugin, names, kinds)
        if self.plugins.follow and (extra := self.plugins.follow.report()):
            text += "\n" + extra
        (self.out / "report.md").write_text(text)
        self._summary()

    def _summary(self):
        """`<out>/summary.json`, the file a manager reads next to results.json (written after the rollout and report stages). It
        covers every set of the spec, whichever `--set` this run was given: one that has no rollout yet is there with 0 of its
        expected rollouts."""
        expected = {n: t.count * self.spec.rollouts for n, t in self.spec.sets.items()}
        (self.out / "summary.json").write_text(json.dumps(self.results.summary(self.spec.policy.plugin, expected), indent=1))
