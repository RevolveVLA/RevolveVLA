"""check.bound: the components' own loaders on the specs the loop binds, so a spec a component refuses is found before any run."""
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "components" / "manager" / "src")]
from manager import bind, check  # noqa: E402

from revolve_common import specs  # noqa: E402

EXP = specs.load_experiment(REPO / "specs" / "experiments" / "fridge_panda_v2.yaml")


def edited(tmp_path, template, fn):
    d = yaml.safe_load((REPO / template).read_text())
    fn(d)
    p = tmp_path / Path(template).name
    p.write_text(yaml.safe_dump(d, sort_keys=False))
    return str(p)


def test_the_example_is_accepted():
    assert check.bound(EXP) == []


def test_checking_again_does_not_grow_the_import_path():
    check.bound(EXP)
    before = list(sys.path)
    assert check.bound(EXP) == [] and sys.path == before


def test_an_eval_set_that_overlaps_the_training_pool_is_refused(tmp_path):
    ev = edited(tmp_path, EXP.eval.spec, lambda d: d["sets"]["heldout"].update(pool={"initial": [0, 29]}))
    errs = check.bound(EXP.model_copy(update={"eval": specs.EvalRef(spec=ev, heldout=["heldout"])}))
    assert errs[0].startswith("eval: ") and "overlap" in errs[0]          # the dagger run loads the evaluation too


def test_a_recipe_key_the_recipe_does_not_know_is_refused(tmp_path):
    recipe = edited(tmp_path, EXP.recipe, lambda d: d.update(shuffle=True))
    errs = check.bound(EXP.model_copy(update={"recipe": recipe}))
    assert len(errs) == 1 and errs[0].startswith("recipe: ") and "shuffle" in errs[0]


def test_every_component_is_asked(tmp_path):
    recipe = edited(tmp_path, EXP.recipe, lambda d: d.update(shuffle=True))
    phases = edited(tmp_path, EXP.recovery.phases, lambda d: d.update(colour="red"))
    errs = check.bound(EXP.model_copy(update={"recipe": recipe, "recovery": specs.Recovery(phases=phases, dagger=EXP.recovery.dagger)}))
    assert sorted(e.split(":")[0] for e in errs) == ["recipe", "recovery.phases"]


def fill_experiment(tmp_path, **sampled):
    """The example with `recovery.fill`, its eval spec given a mined `kind: sampled` set."""
    ev = edited(tmp_path, EXP.eval.spec, lambda d: d["sets"].update(
        scenes={**dict(kind="sampled", count=5, sampler={"strategy": "sobol"},
                       pool={"initial": [700, 709], "replacement": [710, 729]}), **sampled}))
    rec = specs.Recovery(phases=EXP.recovery.phases, dagger=EXP.recovery.dagger, quota="recipe", fill=specs.Fill(max_rounds=3))
    return EXP.model_copy(update={"eval": specs.EvalRef(spec=ev, heldout=["heldout"]), "recovery": rec})


def test_the_specs_of_an_extra_round_are_checked_too(tmp_path, monkeypatch):
    e = fill_experiment(tmp_path)
    assert check.bound(e) == []
    monkeypatch.setattr(bind, "dagger_eval", lambda exp, paths, k, r: {**bind.evaluate(exp, paths, k - 1), "sets": {}})
    assert [x.split(":")[0] for x in check.bound(e)] == ["recovery.dagger"]
