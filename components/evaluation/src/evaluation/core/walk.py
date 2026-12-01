"""The rollout walk of one eval set: every config x `rollouts`, `workers` configs at a time (core/slots.py: configs run in
parallel on the worker slots, results are committed in order on the calling thread, so the results are the same for any worker
count). With a `Follow` (a recovery of the failures) the tasks it gives for a config's committed rollouts run on the same slots
once no config is pending. A config's rollouts run one after the other (the rollout plugin keeps one sim per config and resets it between
them, then `release`s it). Each rollout is a chain of tries in `<out>/<set>/<seed>_r<i>/` (retries in its `retry_<j>/`),
judged one by one.

`RetryPolicy` is the only second-attempt mechanism (the seam a later recovery component replaces): after a try the judge
fails, the policy runs again from scratch (the plugin resets the sim: a new episode, no state is restored). A try without
a verdict (a stack error, not the policy's failure) is run once more. A try whose dir already holds a verdict
(rollout.json) is kept, so a killed run resumes inside an item.

Before a config's first rollout that runs, the policy's host-side `plan` runs once (the expert's generator plan step, as
datagen's pipeline runs it before the runner); a failed plan makes every try of the config a stack error with its reason,
and no rollout of it runs."""
from __future__ import annotations

import functools
import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Sequence

from datagen.core import pool
from datagen.core.interfaces import Result
from datagen.core.interrupt import Interrupted

from .errors import EvalError
from .interfaces import Built, EvalItem, Follow, Judge, Policy, ResolvedCkpt, Rollout, Verdict, failed_record
from .slots import Slots
from .spec import RunnerSpec
from .termination import termination

STACK_ATTEMPTS = 2


class Stopped(EvalError):
    """A worker saw the run being aborted: it starts nothing more."""


@dataclass(frozen=True)
class RetryPolicy:
    retries: int

    def again(self, tries: int, record: Mapping, passed: bool) -> bool:
        """Run once more after `tries` tries, the last with `record`: a failed episode (not a stack error) while
        retries are left."""
        return not passed and not record.get("error") and tries <= self.retries


class Progress:
    """`PROGRESS {json}` lines of one set (the wrapper's default parser reads them): rollouts, rollouts_done, passed,
    first_try_passed, running."""
    def __init__(self, name: str, keys: Sequence[str], log: Callable[[str], None]):
        self.name, self.log, self.lock = name, log, threading.Lock()
        self.state, self.first = {k: "pending" for k in keys}, {}

    def update(self, key: str, state: str, first: bool | None = None):
        with self.lock:
            self.state[key] = state
            if first is not None:
                self.first[key] = first
            st = list(self.state.values())
            self.log("PROGRESS " + json.dumps(dict(
                set=self.name, rollouts=len(st), rollouts_done=sum(x in ("pass", "fail", "error") for x in st),
                passed=sum(x == "pass" for x in st), first_try_passed=sum(self.first.values()),
                running=[k for k, x in self.state.items() if x == "running"])))


def key(item: EvalItem, i: int) -> str:
    return f"{item.config.seed}_r{i}"


class Walk:
    def __init__(self, rollout: Rollout, policy: Policy, judge: Judge, retry: RetryPolicy, runner: RunnerSpec,
                 ckpt: ResolvedCkpt | None, task, out: Path, workers: int, gui: bool, log: Callable[[str], None],
                 abort: Callable[[], None] | None = None):
        self.rollout, self.policy, self.judge, self.retry, self.runner = rollout, policy, judge, retry, runner
        self.ckpt, self.task = ckpt, task
        self.out, self.workers, self.gui, self.log, self.hook = out, workers, gui, log, abort
        self.stopping = threading.Event()
        self.follow: Follow | None = None

    def run(self, name: str, built: Built, rollouts: int, done: Mapping[str, Mapping],
            commit: Callable[[str, dict], None], follow: Follow | None = None, pending: bool = True):
        """Every item of `built` x `rollouts` not in `done` (entries by key); `commit(key, entry)` in order. `follow`: what
        runs on the slots after the rollouts (the `done` ones too); `pending` False: no rollout, only the follow-up."""
        todo = [(it, [i for i in range(rollouts) if key(it, i) not in done]) for it in built.items]
        todo = [(it, idx) for it, idx in todo if idx and pending]
        self.follow = follow
        self.rollout.begin([it for it, _ in todo])
        progress = Progress(name, [key(it, i) for it in built.items for i in range(rollouts)], self.log)
        for k, e in done.items():
            progress.state[k], progress.first[k] = "pass" if e["passed"] else "fail", e["tries"][0]["passed"]

        def committed(x, es):
            entries = {key(x[0], i): e for i, e in zip(x[1], es)}
            for k, e in entries.items():
                commit(k, e)
            return follow.after(name, entries) if follow else ()
        try:
            Slots(self.workers, self.rollout.idle, self._abort).run(
                todo, lambda x: self._config(name, *x, progress), committed, follow.after(name, done) if follow else ())
        finally:
            if follow:
                follow.flush()

    def _abort(self):
        """Stop everything the run started: the rollout's sims, what the policy's plan step started, the recovery's tasks
        and the caller's own hook. Each is independent, so one that fails does not strand the containers of the rest."""
        self.stopping.set()                 # running workers start no retry / second attempt
        for stop in (self.rollout.stop, self.policy.stop, self.follow.stop if self.follow else None, self.hook):
            if stop is None:
                continue
            try:
                stop()
            except Exception as e:
                self.log(f"abort: {type(e).__name__}: {e}")

    def _config(self, name: str, item: EvalItem, indices: Sequence[int], progress: Progress) -> list[dict]:
        """The entries of the config's pending rollouts, in order."""
        plan = functools.cache(lambda: self._plan(item))       # once, before the config's first rollout that runs
        try:
            return [self._item(name, item, i, progress, plan) for i in indices]
        finally:
            self.rollout.release(item)

    def _item(self, name: str, item: EvalItem, i: int, progress: Progress, plan: Callable[[], Result]) -> dict:
        k, here, tries = key(item, i), self.out / name / key(item, i), []
        progress.update(k, "running")
        while True:
            record, verdict = self._try(item, here, plan)
            tries.append({"dir": str(here), "passed": verdict.passed, "detail": dict(verdict.detail),
                          "termination": termination(record), "record": record})
            if tries[0] is tries[-1]:
                progress.update(k, "running", first=verdict.passed)
            if not self.retry.again(len(tries), record, verdict.passed):
                break
            here = self.out / name / k / f"retry_{len(tries)}"
        state = "pass" if verdict.passed else "error" if record.get("error") else "fail"
        progress.update(k, state)
        self.log(f"{time.strftime('%H:%M:%S')} evaluate {name}: {k}: " + ", ".join(
            f"try {j}: " + ("PASS" if t["passed"] else f"FAIL {t['record'].get('failed_phase')}" if not t["record"].get("error")
                            else f"ERROR {t['record']['error']}") for j, t in enumerate(tries)))
        return {"seed": item.config.seed, "passed": verdict.passed, "tries": tries}

    def _plan(self, item: EvalItem) -> Result:
        """The policy's plan of the config. A plan step that raises (a datagen error, an unwritable log) is a failed plan of
        this config, not the end of the run; an interrupt, or an abort while it ran, stops the run."""
        try:
            made = self.policy.plan(item)
        except Interrupted:
            raise
        except Exception as e:
            made = Result.fail(f"{type(e).__name__}: {e}")
        if self.stopping.is_set():
            raise Stopped("aborted")
        return made

    def _no_plan(self, item: EvalItem, here: Path, reason: str) -> dict:
        """The record of a try that did not run: the policy has no plan for its config (a stack error)."""
        seed = item.config.seed
        return failed_record(seed, item, here, self.policy, self.ckpt,
                             f"policy {self.policy.name}: no plan for seed {seed}: {reason}")

    def _try(self, item: EvalItem, here: Path, plan: Callable[[], Result]) -> tuple[dict, Verdict]:
        record = self._kept(here)
        for attempt in range(1, STACK_ATTEMPTS + 1) if record is None else ():
            if self.stopping.is_set():
                raise Stopped("aborted")
            if not (made := plan()).ok:
                record = self._no_plan(item, here, made.reason)
                break
            record = self.rollout.run(item, here, seed=item.config.seed, runner=self.runner, policy=self.policy,
                                      ckpt=self.ckpt, gui=self.gui)
            if not record.get("error"):
                break
            self.log(f"{here.name}: stack error ({record['error']}), attempt {attempt} of {STACK_ATTEMPTS}")
        if record.get("error"):             # no verdict to judge
            return record, Verdict(False, {"error": record["error"]})
        return record, self.judge.score(record, here, self.task)

    @staticmethod
    def _kept(here: Path) -> dict | None:
        """The record of a finished try in `here` (one with a verdict), else None."""
        try:
            record = json.loads((here / "rollout.json").read_text())
        except (OSError, ValueError):
            return None
        return record if record.get("phases") is not None else None
