"""An experiment's bound specs, loaded by the components' own spec loaders: what `revolve validate` and `revolve run` check before
any step runs, so a spec a component refuses (an eval set whose pool overlaps the training one, a recipe key that does not exist)
shows up at once and not hours into the loop."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import yaml

from revolve_common import specs

from . import bind
from . import plan as P

REPO = bind.REPO


def write(path, doc):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    return path


def bound(exp) -> list[str]:
    """The component specs of turns 0 and 1, loaded by datagen, evaluation, recovery and recipe -> error lines."""
    sources = [str(REPO / "components" / c / "src") for c in ("datagen", "evaluation", "recovery", "recipe")]
    sys.path[:0] = [p for p in sources if p not in sys.path]     # once, however many experiments are checked
    from datagen import job
    from datagen.core.errors import DatagenError
    from evaluation.core.spec import load as load_eval
    from recipe.core.spec import load as load_recipe
    from recovery.core import live
    from recovery.core.spec import load as load_recovery
    with tempfile.TemporaryDirectory() as tmp:
        paths = P.Paths(Path(tmp) / "run")
        t1 = paths.turn(1) / "specs"

        def dagger():                      # the live run's evaluation (turn 0's spec): its sets and the leakage guard
            write(paths.eval_spec(0), bind.evaluate(exp, paths, 0))
            if exp.recovery.fill:          # an extra round's too: a spec of its own, on other seeds
                write(paths.dagger_eval_spec(1, 2), bind.dagger_eval(exp, paths, 1, 2))
            for r in (1, 2) if exp.recovery.fill else (1,):
                spec = load_recovery(write(t1 / f"dagger_r{r}.yaml", bind.dagger(exp, paths, 1, r)))
                live.live_eval_spec(spec, live.load_eval(spec, REPO), Path(spec.out))
        checks = {"datagen": lambda: job.load(str(write(paths.datagen_spec, bind.datagen(exp, paths))), REPO),
                  "eval": lambda: load_eval(write(paths.eval_spec(1), bind.evaluate(exp, paths, 1)), REPO),
                  "recipe": lambda: load_recipe(write(t1 / "recipe.yaml", bind.recipe(exp, paths, 1)))}
        if exp.recovery.phases:
            checks["recovery.phases"] = lambda: load_recovery(write(t1 / "phases.yaml", bind.phases(exp, paths, 1)))
        if exp.recovery.dagger:
            checks["recovery.dagger"] = dagger
        errs = []
        for name, check in checks.items():
            try:
                check()
            except (specs.SpecError, DatagenError, OSError) as e:
                errs.append(f"{name}: {e}")
        return errs
