"""The component specs the loop binds (bind.py), written as steps.py writes them and loaded by the components' own loaders: what a
turn's steps run is valid for datagen, evaluation, recovery and recipe."""
import shutil
import sys
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "components" / "manager" / "src")] + [str(REPO / "components" / c / "src")
                                                                  for c in ("datagen", "evaluation", "recovery", "recipe")]
from manager import bind  # noqa: E402
from manager import plan as P  # noqa: E402

from revolve_common import specs  # noqa: E402

EXP = specs.load_experiment(REPO / "specs" / "experiments" / "fridge_panda_v2.yaml")


@pytest.fixture(scope="module")
def paths():
    p = P.Paths(REPO / "runs" / "manager_tests" / "bind")
    shutil.rmtree(p.exp, ignore_errors=True)
    yield p
    shutil.rmtree(p.exp, ignore_errors=True)


def write(path, doc):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    return path


def test_the_bound_specs_load_in_their_components(paths):
    from datagen import job
    from evaluation.core.spec import load as load_eval
    from recipe.core.spec import load as load_recipe
    from recovery.core.spec import load as load_recovery
    write(paths.datagen_spec, bind.datagen(EXP, paths))
    d, _ = job.load(str(paths.datagen_spec), REPO)
    assert d.out == f"runs/manager_tests/bind/datagen"
    for k in (0, 1):
        ev = load_eval(write(paths.eval_spec(k), bind.evaluate(EXP, paths, k)), REPO)
        assert ev.out == str(REPO / paths.eval(k).relative_to(REPO)) and ev.ckpt.params["path"] == f"runs/manager_tests/bind/turn_{k}/ckpt"
        assert ev.train.out == d.out and not ev.coupled and set(ev.sets) == {"heldout", "train"}
    ph = load_recovery(write(paths.turn(1) / "specs" / "phases.yaml", bind.phases(EXP, paths, 1)))
    assert ph.eval_run == "runs/manager_tests/bind/turn_0/eval" and ph.out.endswith("turn_1/recovery_phases") and ph.phases
    dg = load_recovery(write(paths.turn(1) / "specs" / "dagger.yaml", bind.dagger(EXP, paths, 1)))
    assert dg.eval_spec and dg.eval_run.endswith("turn_0/specs/eval.yaml") and dg.live and dg.out.endswith("turn_1/recovery_dagger")
    r = load_recipe(write(paths.turn(1) / "specs" / "recipe.yaml", bind.recipe(EXP, paths, 1)))
    runs = {n: dict(s.params) for n, s in r.sources.items()}
    assert runs["base"]["manifest"].endswith("bind/datagen/manifest.json") and runs["rollouts"]["run"].endswith("turn_0/eval")
    assert runs["recovery"]["run"].endswith("turn_1/recovery_phases") and runs["dagger"]["run"].endswith("turn_1/recovery_dagger")
    assert list(r.exclude) == ["runs/manager_tests/bind/turn_0/eval/heldout"] and r.out.endswith("turn_1/recipe")


def test_the_evaluation_is_the_loops_not_a_coupled_one(paths):
    d = bind.evaluate(EXP, paths, 2)
    assert "recovery" not in d and d["ckpt"] == {"source": "local", "path": "runs/manager_tests/bind/turn_2/ckpt"}
    assert bind.load(EXP.eval.spec)["ckpt"]["path"] != d["ckpt"]["path"]            # the template is not touched
    assert bind.mined_sets(EXP) == ["train"] and bind.reads_rollouts(EXP)


def test_quota_recipe_binds_the_recipes_amounts(paths):
    """The recipe takes 10 / 10 of the phase-wise recovery and 5 / 10 / 15 of DAgger (the specs' own: 10 / 10 / 0 and 10 / 10 / 10)."""
    from recovery.core.spec import load as load_recovery
    e = EXP.model_copy(update={"recovery": EXP.recovery.model_copy(update={"quota": "recipe"})})
    ph = load_recovery(write(paths.turn(1) / "specs" / "phases.yaml", bind.phases(e, paths, 1)))
    dg = load_recovery(write(paths.turn(1) / "specs" / "dagger.yaml", bind.dagger(e, paths, 1)))
    assert ph.phases.quota == {"approach": 10, "grasp": 10, "open": 0}
    assert dg.live.params["quota"] == {"approach": 5, "grasp": 10, "open": 15}
    assert bind.dagger(EXP, paths, 1)["live"]["quota"] == {"approach": 10, "grasp": 10, "open": 10}        # default: as written
