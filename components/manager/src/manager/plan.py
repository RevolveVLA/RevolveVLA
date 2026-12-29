"""The experiment loop as data: which step comes next, each step's commands, what it produced, summary.json. No process is
started here (unit-tested on its own); loop.py runs the steps.

  turn 0:  datagen (its converter makes the dataset) -> train -> eval_heldout -> eval_mined
  turn k:  recover (phase-wise, on turn k-1's evaluation) -> dagger (turn k-1's checkpoint under the recorder) -> recipe ->
           dataset (the selection's train / val items) -> train -> eval_heldout -> eval_mined
  stop:    should_stop: the experiment's `stop:` conditions are met after turn k's held-out evaluation (stop_reason condition, the
           met ones in state.json stop_condition; revolve_common.stop), or k + 1 == max_turns. eval_mined (the sets the recovery
           mines) is skipped when no turn follows, or when no recovery spec or recipe source reads it.
  A step with nothing configured (no recovery.phases / recovery.dagger) is skipped.
  `recovery.fill`: the dagger step runs in rounds while a phase has fewer passed episodes than the recipe takes, one attempt (and
  one `out`) per round, what each finished round got in the step's `rounds`.

A step is the component commands (`./revolve datagen|recover|recipe|dataset|train|evaluate ...`) on the specs of bind.py. state.json
(runs/<exp>/, atomic): {exp, spec, spec_sha256, status, stop_reason, stop_condition, error, turns: [{turn, steps: {name: {state,
attempts: [{n, job_dir, pid, state, ...}], outputs}}}]}. Step states: pending running done skipped failed.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

from revolve_common import job as J
from revolve_common import stop as S

from . import bind

REPO = bind.REPO
TURN0 = ("datagen", "train", "eval_heldout", "eval_mined")
TURNK = ("recover", "dagger", "recipe", "dataset", "train", "eval_heldout", "eval_mined")
FINISHED = ("done", "skipped")
GPU_STEPS = ("datagen", "recover", "dagger", "eval_heldout", "eval_mined")      # the steps that run simulators


class HeldoutLeak(AssertionError):
    pass


def steps_of(k):
    return TURN0 if k == 0 else TURNK


def read(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.is_file() else None


def spec_hash(spec_path, exp):
    """The experiment yaml and the component specs it names: a change in any of them is a changed experiment."""
    h = hashlib.sha256(Path(spec_path).read_bytes())
    for k, p in sorted(exp.refs.items()):
        h.update(k.encode() + (REPO / p).read_bytes())
    return h.hexdigest()


def new_state(exp, spec_path):
    return dict(exp=exp.name, spec=str(spec_path), spec_sha256=spec_hash(spec_path, exp), status="running", stop_reason=None,
                error=None, created_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"), turns=[new_turn(0)])


def new_turn(k):
    return dict(turn=k, steps={n: dict(state="pending", attempts=[], outputs={}) for n in steps_of(k)})


# ------------------------------------------------------------------ the next action
def reopen(state, exp):
    """A resume: a step that failed is tried again, counting only the attempts made from now on (`since`), and a step of the last turn
    that was skipped for a reason that no longer holds (max_turns raised: a turn follows and mines) is pending again, unless a later
    step of the turn is done or running: what the reopened step made would then go unused."""
    for t in state["turns"]:
        for s in t["steps"].values():
            if s["state"] == "failed":
                s.update(state="pending", since=len(s["attempts"]))
    k = state["turns"][-1]["turn"]
    for name, s in reversed(state["turns"][-1]["steps"].items()):       # from the end, up to the last step that is done or running
        if s["state"] in ("done", "running"):
            break
        if s["state"] == "skipped" and not skip_reason(state, exp, k, name):
            s["state"] = "pending"
            s.pop("reason", None)


def turn_metrics(t):
    return S.turn_metrics(t["steps"]["eval_heldout"]["outputs"])


def should_stop(state, exp):
    """After the last turn's held-out evaluation -> ("condition", the met conditions) | ("max_turns", None) | None (go on)."""
    t = state["turns"][-1]
    if met := S.check(exp.stop, [turn_metrics(x) for x in state["turns"]]):
        return ("condition", met)
    return ("max_turns", None) if t["turn"] + 1 >= exp.max_turns else None


def skip_reason(state, exp, k, step):
    """Why a step has nothing to do, or None."""
    if step == "recover" and not exp.recovery.phases or step == "dagger" and not exp.recovery.dagger:
        return f"no recovery.{'phases' if step == 'recover' else 'dagger'} in the experiment"
    if step == "eval_mined":
        if should_stop(state, exp):
            return "no turn follows: nothing to mine"
        if not (exp.recovery.phases or bind.reads_rollouts(exp)):
            return "neither the phase recovery nor the recipe reads it"
    return None


def next_action(state, exp):
    """-> ("run", k, step) | ("skip", k, step, reason) | ("turn", k) | ("stop", reason) | ("stop", "condition", met)."""
    t = state["turns"][-1]
    k = t["turn"]
    for name in steps_of(k):
        s = t["steps"][name]
        if s["state"] in FINISHED:
            continue
        if s["state"] == "failed":
            return ("stop", "failed")
        if why := skip_reason(state, exp, k, name):
            return ("skip", k, name, why)
        return ("run", k, name)
    why = should_stop(state, exp)
    if why:
        return ("stop", *why) if why[1] else ("stop", why[0])
    return ("turn", k + 1)


# ------------------------------------------------------------------ paths and inputs
class Paths:
    """Where an experiment's files are, and the `entrypoint` its steps run (./revolve; the integration tests pass a stub)."""

    def __init__(self, exp_dir, entrypoint=REPO / "revolve"):
        self.entrypoint = Path(entrypoint)
        self.exp = Path(exp_dir)
        self.specs = self.exp / "specs"
        self.datagen_spec = self.specs / "datagen.yaml"
        self.datagen = self.exp / "datagen"

    def turn(self, k):
        return self.exp / f"turn_{k}"

    def ckpt(self, k):
        return self.turn(k) / "ckpt"

    def eval(self, k):
        return self.turn(k) / "eval"

    def eval_spec(self, k):
        return self.turn(k) / "specs" / "eval.yaml"

    def phases(self, k):
        return self.turn(k) / "recovery_phases"

    def dagger(self, k, r=1):
        return self.turn(k) / ("recovery_dagger" if r == 1 else f"recovery_dagger_r{r}")

    def dagger_eval_spec(self, k, r):
        return self.turn(k) / "specs" / f"eval_dagger_r{r}.yaml"

    def recipe(self, k):
        return self.turn(k) / "recipe"

    def dataset(self, k, split="train"):
        return self.turn(k) / ("dataset" if split == "train" else f"dataset_{split}")

    def step_dir(self, k, step, n):
        return self.turn(k) / "steps" / f"{step}_a{n}"

    def cmd(self, *args):
        """A component command: ./revolve <args> in this interpreter (the repo's venv)."""
        return [sys.executable, str(self.entrypoint), *map(str, args)]


def check_selection(selection, heldout_dirs):
    """Held-out data never reaches training: no item whose files are under a held-out set's folder or whose scene is one of its
    scenes (the folders hold `scene_<seed>/`). The recipe's own `exclude` is the first guard, this one reads its result."""
    held = [Path(d).resolve() for d in heldout_dirs]
    seeds = {int(d.name[6:]) for h in held for d in h.glob("scene_*") if d.name[6:].isdigit()}
    for split, items in selection["splits"].items():
        for it in items:
            for key in ("episode_dir", "result", "bag", "scene"):
                if any(Path(it[key]).resolve().is_relative_to(h) for h in held):
                    raise HeldoutLeak(f"{split}: {it[key]} is under a held-out set")
            if it.get("config_seed") in seeds:
                raise HeldoutLeak(f"{split}: {it['episode_dir']} is from the held-out scene of seed {it['config_seed']}")


def dataset_of(state, k, key="dataset"):
    """The dataset (or val_dataset: None without) turn k trains on: its own `dataset` step's, turn 0's from datagen."""
    return state["turns"][k]["steps"]["dataset" if k else "datagen"]["outputs"].get(key)


def step_params(state, k, step, exp, paths):
    """The step's params (job.json): `commands` (argv lists, run in order), `specs` ({path: document} written first), `watch` (the
    directory whose new files show progress), `out`, and what collect() reads."""
    t = exp.training
    if step == "datagen":
        return dict(specs={str(paths.datagen_spec): bind.datagen(exp, paths)},
                    commands=[paths.cmd("datagen", paths.datagen_spec, "all")], out=str(paths.datagen), watch=str(paths.datagen))
    if step == "recover":
        spec = paths.turn(k) / "specs" / "recover_phases.yaml"
        return dict(specs={str(spec): bind.phases(exp, paths, k)},
                    commands=[paths.cmd("recover", spec, "collect"), paths.cmd("recover", spec, "run")],      # not `check`: the quota may exceed the failures
                    out=str(paths.phases(k)), watch=str(paths.phases(k)), **bind.asked(exp, "phases"))
    if step == "dagger":
        done = state["turns"][k]["steps"]["dagger"].get("rounds", [])
        r, asked = len(done) + 1, bind.asked(exp, "dagger")
        missing = {p: max(n - totals(done)[p], 0) for p, n in asked.get("asked", {}).items()} if done else None
        spec = paths.turn(k) / "specs" / ("recover_dagger.yaml" if r == 1 else f"recover_dagger_r{r}.yaml")
        docs = {str(spec): bind.dagger(exp, paths, k, r, missing)}
        if r > 1:
            docs[str(paths.dagger_eval_spec(k, r))] = bind.dagger_eval(exp, paths, k, r)
        return dict(specs=docs, commands=[paths.cmd("recover", spec, "live")], out=str(paths.dagger(k, r)),
                    watch=str(paths.dagger(k, r)), **asked, **({"round": r} if done else {}))
    if step == "recipe":
        spec = paths.turn(k) / "specs" / "recipe.yaml"
        rounds = len(state["turns"][k]["steps"]["dagger"].get("rounds", [])) or 1
        return dict(specs={str(spec): bind.recipe(exp, paths, k, rounds)}, commands=[paths.cmd("recipe", spec, "materialise")],
                    out=str(paths.recipe(k)), watch=str(paths.recipe(k)))
    if step == "dataset":
        selection = paths.recipe(k) / "selection.json"
        doc = read(selection) or {"splits": {}}
        check_selection(doc, [paths.eval(k - 1) / s for s in bind.heldout_sets(exp)])
        splits = [s for s in ("train", "val") if s == "train" or doc["splits"].get(s)]
        return dict(commands=[paths.cmd("dataset", "convert", "--selection", selection, "--split", s, "--turn", k, "--out",
                                  paths.dataset(k, s)) for s in splits],
                    datasets={s: str(paths.dataset(k, s)) for s in splits}, watch=str(paths.turn(k)))
    if step == "train":
        val = dataset_of(state, k, "val_dataset")
        mode = "finetune_last" if t.mode == "finetune_recovery_only" and not k else t.mode     # turn 0 has demonstrations only
        argv = ["--out", paths.ckpt(k), "--mode", mode, "--base", t.base, "--steps", t.steps, "--batch-size", t.batch_size,
                "--backend", t.backend, "--settings", json.dumps(t.settings),
                *(["--prev", paths.ckpt(k - 1)] if k else []), *(["--save-every", t.save_every] if t.save_every else []),
                *(["--val-dataset", val] if val else [])]
        return dict(commands=[paths.cmd("train", dataset_of(state, k), *argv)], out=str(paths.ckpt(k)), watch=str(paths.turn(k)))
    if step in ("eval_heldout", "eval_mined"):
        sets = exp.eval.heldout if step == "eval_heldout" else bind.mined_sets(exp)
        spec = paths.eval_spec(k)
        unseen = [s for s in bind.heldout_sets(exp) if s not in sets] if step == "eval_heldout" else []
        return dict(specs={str(spec): bind.evaluate(exp, paths, k)}, sets=sets, out=str(paths.eval(k)), watch=str(paths.eval(k)),
                    commands=[paths.cmd("evaluate", spec, "all", *[a for s in sets for a in ("--set", s)]),
                              *([paths.cmd("evaluate", spec, "sample", *[a for s in unseen for a in ("--set", s)])] if unseen else [])])
    raise ValueError(step)


# ------------------------------------------------------------------ what a finished step produced
def dataset_summary(d):
    return read(Path(d) / "meta" / "revolve_dataset.json")


def collect(step, params):
    """-> (outputs, error). error: the step exited 0 but its outputs are not usable."""
    if step == "dataset":
        got = {s: dataset_summary(d) for s, d in params["datasets"].items()}
        if not all(got.values()):
            return {}, "no dataset summary"
        return dict(dataset=params["datasets"]["train"], episodes=got["train"].get("episodes"), frames=got["train"].get("frames"),
                    val_dataset=params["datasets"].get("val")), None
    out = Path(params["out"])
    if step == "datagen":
        m = read(out / "manifest.json")
        d = out / "datasets"
        s = dataset_summary(d / "train")
        if not m or not s:
            return {}, "no manifest or no train dataset"
        return dict(passed=sum(e["passed"] is True for e in m["episodes"]), dataset=str(d / "train"), episodes=s.get("episodes"),
                    frames=s.get("frames"), val_dataset=str(d / "val") if (d / "val").is_dir() else None), None
    if step in ("recover", "dagger"):
        m = read(out / "manifest.json")
        if not m:
            return {}, "no recovery manifest"
        # errors: no reason to stop the loop (the one failure of a good policy may have no plan), but shown in status and summary.json
        got = {}
        if "asked" in params:                   # per phase, the episodes the recipe can take: passed and recorded
            got = dict(got=dict(Counter(e["recovery"]["phase"] for e in m["episodes"] if e["passed"] is True and e.get("bag"))))
        return dict(episodes=sum(e["passed"] is True for e in m["episodes"]), errors=m.get("errors") or {}, **got), None
    if step == "recipe":
        s = read(out / "selection.json")
        return (dict(items={k: len(v) for k, v in s["splits"].items()}, counts=s.get("counts")), None) if s \
            else ({}, "no selection.json")
    if step == "train":
        t = read(out / "train.json")
        if not t or not (out / "config.json").is_file():
            return {}, "no checkpoint"
        losses = t.get("losses") or []
        return dict(ckpt=str(out), steps=t.get("steps"), mode=t.get("mode"),
                    final_loss=losses[-1][1] if losses and isinstance(losses[-1], list) else t.get("final_loss")), None
    if step.startswith("eval_"):
        s = read(out / "summary.json")
        rows = {n: (s or {}).get("sets", {}).get(n) for n in params["sets"]}
        if not all(r and r["complete"] for r in rows.values()):
            return {}, f"incomplete evaluation of {[n for n, r in rows.items() if not (r and r['complete'])]}"
        count = lambda key: sum(r[key] for r in rows.values())               # noqa: E731
        return dict(rollouts=count("rollouts"), first_try_passed=count("first_try_passed"),
                    passed_with_retries=count("passed_with_retries"), stack_errors=count("stack_errors"),
                    sets={n: {k: r[k] for k in ("rollouts", "first_try_passed", "first_try_pass_rate")} for n, r in rows.items()},
                    checkpoint=(s.get("checkpoint") or {}).get("id")), None
    raise ValueError(step)


def totals(rounds) -> Counter:
    """Passed episodes per phase over `rounds` (collect's outputs)."""
    return sum((Counter(o["got"]) for o in rounds), Counter())


def finish(s, exp, step, params, outputs):
    """A good run of `step` (collect's `outputs`) -> the step's outputs, or None: a DAgger run still short of what the recipe
    takes runs once more (`recovery.fill`). Under `recovery.quota: recipe` the outputs say per phase what was asked, what came and
    why it is short (`asked`). `s`: the step's state; with fill, what each round got is kept in its `rounds`."""
    if "asked" not in params:                   # not asked for, or the run was started before the experiment asked for it
        return outputs
    asked, rounds, why = params["asked"], [outputs], "not filled"
    if fill := exp.recovery.fill if step == "dagger" else None:
        before = s.get("rounds", [])
        s["rounds"] = rounds = [*before, outputs]
        was, got = totals(before), totals(rounds)
        if any(got[p] < n for p, n in asked.items()):
            if not any(outputs["got"].get(p) for p, n in asked.items() if was[p] < n):     # short when the round started
                why = "nothing new in a round"
            elif len(rounds) >= fill.max_rounds:
                why = "max_rounds"
            else:
                return None
    got = totals(rounds)
    return dict(episodes=sum(o["episodes"] for o in rounds),
                errors={name if r == 1 else f"round {r}: {name}": e for r, o in enumerate(rounds, 1) for name, e in o["errors"].items()},
                asked=[dict(source=params["source"], phase=p, asked=n, got=got[p], short=why if got[p] < n else None)
                       for p, n in asked.items() if n],
                **({"rounds": len(rounds)} if fill else {}))


# ------------------------------------------------------------------ summary.json
def summary(state):
    turns = []
    for t in state["turns"]:
        st = t["steps"]
        row = dict(turn=t["turn"], steps={n: dict(state=s["state"], attempts=len(s["attempts"]),
                                                  wall_s=sum(a.get("wall_s") or 0 for a in s["attempts"]) or None,
                                                  error=(s["attempts"][-1].get("error") if s["attempts"] else None),
                                                  reason=s.get("reason"))
                                          for n, s in st.items()})
        for n in ("eval_heldout", "eval_mined"):
            if o := st[n]["outputs"]:
                row[n.split("_", 1)[1]] = {k: o[k] for k in ("rollouts", "first_try_passed", "passed_with_retries", "sets")}
        if m := turn_metrics(t):
            row["heldout"].update(m)
        if recovery := {n: st[n]["outputs"] for n in ("recover", "dagger") if st.get(n, {}).get("outputs")}:
            row["recovery"] = recovery
        ds = st["dataset" if t["turn"] else "datagen"]["outputs"]
        row["data"] = {k: ds.get(k) for k in ("dataset", "episodes", "frames")}
        row["train"] = {k: st["train"]["outputs"].get(k) for k in ("ckpt", "steps", "final_loss")}
        turns.append(row)
    return dict(exp=state["exp"], status=state["status"], stop_reason=state["stop_reason"],
                **({"stop_condition": state["stop_condition"]} if "stop_condition" in state else {}),
                error=state["error"], turns=turns, updated_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"))


def save(state, paths):
    state["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    J.write_json(paths.exp / "state.json", state)
    J.write_json(paths.exp / "summary.json", summary(state))
