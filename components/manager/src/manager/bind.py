"""The component specs of a loop's turns: the specs the experiment names, with the loop's runs bound in (each run's `out`, the
checkpoint under evaluation, the runs a step reads). Pure documents: plan.step_params puts them in a step's params and steps.py
writes them as yaml before the step's commands run. Paths are repo-relative, as in a hand-written spec.

  datagen    out = <exp>/datagen
  evaluate   train = the datagen spec above, ckpt = turn k's checkpoint, out = turn_k/eval; no coupled `recovery:` (the loop's own steps)
  phases     from.eval = turn k-1's evaluation run, out = turn_k/recovery_phases
  dagger     from.eval = turn k-1's evaluation spec (its checkpoint is the policy rolled out), out = turn_k/recovery_dagger
  (both: `recovery.quota: recipe` puts the recipe's amounts in phases.quota / live.quota)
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


def dagger(exp, paths, k) -> dict:
    d = load(exp.recovery.dagger)
    return with_quota({**d, "from": {**d["from"], "eval": ref(paths.eval_spec(k - 1))}, "out": ref(paths.dagger(k))}, exp, "dagger")


def recipe(exp, paths, k) -> dict:
    d = load(exp.recipe)
    runs = {"phase": paths.phases(k), "dagger": paths.dagger(k)}
    for src in d["sources"].values():
        if src["plugin"] == "datagen":
            src["manifest"] = ref(paths.datagen / "manifest.json")
        elif src["plugin"] == "rollouts":
            src["run"] = ref(paths.eval(k - 1))
        elif src["plugin"] == "recovery":
            src["run"] = ref(runs[src["kind"]])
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
