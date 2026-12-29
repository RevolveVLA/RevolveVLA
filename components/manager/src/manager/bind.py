"""The component specs of a loop's turns: the specs the experiment names, with the loop's runs bound in (each run's `out`, the
checkpoint under evaluation, the runs a step reads). Pure documents: plan.step_params puts them in a step's params and steps.py
writes them as yaml before the step's commands run. Paths are repo-relative, as in a hand-written spec.

  datagen    out = <exp>/datagen
  evaluate   train = the datagen spec above, ckpt = turn k's checkpoint, out = turn_k/eval; no coupled `recovery:` (the loop's own steps)
  phases     from.eval = turn k-1's evaluation run, out = turn_k/recovery_phases
  dagger     from.eval = turn k-1's evaluation spec (its checkpoint is the policy rolled out), out = turn_k/recovery_dagger
  (both: `recovery.quota: recipe` puts the recipe's amounts in phases.quota / live.quota)
  dagger round r >= 2 (`recovery.fill`): from.eval = turn_k/specs/eval_dagger_r<r>.yaml (turn k-1's, its sampled sets on new
             scenes), out = turn_k/recovery_dagger_r<r>, live.quota = what is still missing
  recipe     each source's run (manifest) = the loop's, exclude = turn k-1's held-out sets (all of the evaluation's), out = turn_k/recipe
"""
from __future__ import annotations

import copy
from pathlib import Path

from revolve_common import specs

REPO = Path(__file__).resolve().parents[4]


def ref(p) -> str:
    p = Path(p)
    return str(p.relative_to(REPO)) if p.is_relative_to(REPO) else str(p)


def load(path) -> dict:
    return copy.deepcopy(specs.read_yaml(REPO / path))


def datagen(exp, paths) -> dict:
    return {**load(exp.datagen), "out": ref(paths.datagen)}


def evaluate(exp, paths, k) -> dict:
    d = {**load(exp.eval.spec), "train": ref(paths.datagen_spec), "ckpt": {"source": "local", "path": ref(paths.ckpt(k))},
         "out": ref(paths.eval(k))}
    d.pop("train_manifest", None)             # the default: the datagen run's state.json
    d.pop("recovery", None)
    return d


def with_quota(d, exp, key) -> dict:
    """The recovery spec `d`; under `recovery.quota: recipe` its quota is what the recipe takes of it."""
    if exp.recovery.quota == "recipe":
        quota = specs.amounts(exp, REPO, key).quota(specs.task_phases(REPO, d["task"]))
        if quota is not None:
            block = specs.RECOVERIES[key][1]
            d[block] = {**d[block], "quota": quota}
    return d


def phases(exp, paths, k) -> dict:
    d = load(exp.recovery.phases)
    return with_quota({**d, "from": {**d["from"], "eval": ref(paths.eval(k - 1))}, "out": ref(paths.phases(k))}, exp, "phases")


def asked(exp, key) -> dict:
    """Under `recovery.quota: recipe`, what the step of this recovery counts its episodes against: the recipe's `source` and the
    number it asks per phase ({} otherwise)."""
    if exp.recovery.quota != "recipe":
        return {}
    a = specs.amounts(exp, REPO, key)
    return dict(source="+".join(a.sources), asked=a.asked)


def dagger(exp, paths, k, r=1, missing=None) -> dict:
    """Round `r` of turn k's DAgger run; r >= 2 rolls out the sampled sets only. `missing` {phase: n}: the quota instead."""
    d = load(exp.recovery.dagger)
    origin = {**d["from"], "eval": ref(paths.eval_spec(k - 1) if r == 1 else paths.dagger_eval_spec(k, r))}
    if r > 1:
        origin["sets"] = specs.fill_sets(exp, REPO)
    d = with_quota({**d, "from": origin, "out": ref(paths.dagger(k, r))}, exp, "dagger")
    if missing is not None:
        d["live"] = {**d["live"], "quota": {p: missing.get(p, 0) for p in specs.task_phases(REPO, d["task"])}}
    return d


def dagger_eval(exp, paths, k, r) -> dict:
    """The evaluation spec round r >= 2 rolls out: turn k-1's, its sampled sets drawing from pools above every seed of the
    evaluation's sets and the training splits, one block per round, so no scene of them or of an earlier round comes back."""
    d = evaluate(exp, paths, k - 1)
    names = specs.fill_sets(exp, REPO)
    taken = [*d["sets"].values(), *load(exp.datagen)["splits"].values()]
    seed = 1 + max(hi for x in taken for _, hi in x.get("pool", {}).values())
    seed += (r - 2) * sum(hi - lo + 1 for n in names for lo, hi in d["sets"][n]["pool"].values())
    for n in names:
        pool = {}
        for key, (lo, hi) in d["sets"][n]["pool"].items():
            pool[key] = [seed, seed + hi - lo]
            seed += hi - lo + 1
        s = d["sets"][n] = {**d["sets"][n], "pool": pool}
        if s.get("sampler", {}).get("strategy") in ("sobol", "lhs"):   # their points follow a seed's position in the pool, so
            s["sampler"] = {**s["sampler"], "strategy": "random"}      # a new pool would draw the same scenes
    return d


def recipe(exp, paths, k, rounds=1) -> dict:
    d = load(exp.recipe)
    dagger_runs = [ref(paths.dagger(k, r)) for r in range(1, rounds + 1)]
    runs = {"phase": ref(paths.phases(k)), "dagger": dagger_runs if rounds > 1 else dagger_runs[0]}
    for src in d["sources"].values():
        if src["plugin"] == "datagen":
            src["manifest"] = ref(paths.datagen / "manifest.json")
        elif src["plugin"] == "rollouts":
            src["run"] = ref(paths.eval(k - 1))
        elif src["plugin"] == "recovery":
            src["run"] = runs[src["kind"]]
    return {**d, "exclude": [ref(paths.eval(k - 1) / s) for s in heldout_sets(exp)], "out": ref(paths.recipe(k))}


def reads_rollouts(exp) -> bool:
    """The recipe has a source of the previous evaluation's rollouts."""
    return any(s["plugin"] == "rollouts" for s in load(exp.recipe)["sources"].values())


def heldout_sets(exp) -> list[str]:
    """Every evaluation set that is kept unseen (kind heldout), the ones the success rate is not taken on included."""
    sets = load(exp.eval.spec)["sets"]
    return [n for n, d in sets.items() if "from" not in d and d.get("kind", "heldout") == "heldout"]


def mined_sets(exp) -> list[str]:
    """The evaluation's sets that may be trained on (a training split's, or kind sampled): what the recovery and the recipe's
    rollouts source read."""
    held = heldout_sets(exp)
    return [n for n in load(exp.eval.spec)["sets"] if n not in held]
