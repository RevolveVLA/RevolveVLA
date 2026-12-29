"""The experiment spec (specs/experiments/<name>.yaml): the example loads, every problem is listed, the component specs it names are
checked for what the loop reads from them, and its `stop:` block is validated."""
import shutil

import pytest
import yaml

from conftest import REPO, SPECS
from revolve_common import specs

EXAMPLE = SPECS / "experiments" / "fridge_panda_v2.yaml"


def edit(path, fn):
    d = yaml.safe_load(path.read_text())
    fn(d)
    path.write_text(yaml.safe_dump(d, sort_keys=False))
    return path


@pytest.fixture
def exp(tmp_path):
    """A copy of the example in its own specs/ tree (the component specs are the repo's)."""
    p = tmp_path / "specs" / "experiments" / EXAMPLE.name
    p.parent.mkdir(parents=True)
    shutil.copy(EXAMPLE, p)
    return p


def load(p):
    return specs.load_experiment(p, REPO / "specs")


def test_example():
    e = specs.load(EXAMPLE, assets=False)
    assert e.name == "fridge_panda_v2" and e.max_turns == 3 and e.eval.heldout == ["heldout"]
    assert e.training.mode == "finetune_last" and e.training.backend == "gpu_machine" and e.training.save_every is None
    assert e.stop.mode == "any" and [(c.metric, c.op, c.threshold, c.for_turns) for c in e.stop.conditions] == [
        ("heldout.success_rate", "ge", 0.8, 2), ("heldout.success_rate", None, None, 1)]
    assert e.refs["recovery.dagger"] == "specs/recovery/fridge_smolvla_dagger.yaml"
    assert specs.all_specs(SPECS)[-1] == EXAMPLE


def test_stop_defaults_to_every_heldout_rollout_passing(exp):
    edit(exp, lambda d: d.pop("stop"))
    e = load(exp)
    assert [(c.metric, c.op, c.threshold) for c in e.stop.conditions] == [("heldout.success_rate", "ge", 1.0)]


def test_recovery_is_optional(exp):
    def drop(d):
        d.pop("recovery"), d.pop("stop")
        d["recipe"] = "specs/recipes/fridge_round1.yaml"
    edit(exp, drop)
    with pytest.raises(specs.SpecError, match="source 'recovery' needs"):          # the recipe reads recovery runs
        load(exp)


@pytest.mark.parametrize("fn, needle", [
    (lambda d: d.update(name="other"), "name 'other' != its file 'fridge_panda_v2'"),
    (lambda d: d.update(max_turns=0), "max_turns"),
    (lambda d: d.update(colour="red"), "colour"),
    (lambda d: d["training"].update(backend="cloud"), "training.backend"),
    (lambda d: d["training"].update(mode="scratch"), "training.mode"),
    (lambda d: d["training"].pop("steps"), "training.steps"),
    (lambda d: d["eval"].update(heldout=[]), "eval.heldout"),
    (lambda d: d.update(datagen="specs/datagen/none.yaml"), "datagen: no "),
    (lambda d: d["eval"].update(heldout=["train"]), "eval.heldout: 'train' is not a held-out set"),
    (lambda d: d["eval"].update(heldout=["nope"]), "eval.heldout: 'nope' is not a held-out set"),
    (lambda d: d["recovery"].update(phases="specs/recovery/fridge_smolvla_dagger.yaml"), "has no `phases:` block"),
    (lambda d: d["recovery"].update(dagger="specs/recovery/fridge_smolvla_phases.yaml"), "has no `live:` block"),
    (lambda d: d["recovery"].pop("dagger"), "source 'dagger' needs `kind: phase` or `dagger`"),
    (lambda d: d.update(datagen="specs/datagen/smoke_v2.yaml"), None),
])
def test_bad_experiment(exp, fn, needle):
    edit(exp, fn)
    if needle is None:
        load(exp)                                  # another datagen spec with a converter and a train split is fine
        return
    with pytest.raises(specs.SpecError) as e:
        load(exp)
    assert needle in str(e.value)


def test_every_problem_is_listed(exp):
    edit(exp, lambda d: (d["eval"].update(heldout=["nope"]), d["recovery"].pop("dagger")))
    with pytest.raises(specs.SpecError) as e:
        load(exp)
    assert "eval.heldout" in str(e.value) and "source 'dagger'" in str(e.value)


def test_a_dagger_source_may_be_cut_to_the_experts_spans(exp, tmp_path):
    d = yaml.safe_load((REPO / "specs" / "recipes" / "fridge_loop.yaml").read_text())
    d["sources"]["dagger"]["segment"] = "interventions"
    cut = tmp_path / "recipe.yaml"
    cut.write_text(yaml.safe_dump(d))
    edit(exp, lambda x: x.update(recipe=str(cut)))
    load(exp)


@pytest.mark.parametrize("source, segment", [("base", "interventions"), ("rollouts", "interventions"),
                                             ("recovery", "interventions"), ("dagger", "half")])
def test_any_other_cut_recipe_source_is_refused(exp, tmp_path, source, segment):
    d = yaml.safe_load((REPO / "specs" / "recipes" / "fridge_loop.yaml").read_text())
    d["sources"][source]["segment"] = segment
    bad = tmp_path / "recipe.yaml"
    bad.write_text(yaml.safe_dump(d))
    edit(exp, lambda x: x.update(recipe=str(bad)))
    with pytest.raises(specs.SpecError, match=f"source '{source}': segment '{segment}', but only a `kind: dagger`"):
        load(exp)


@pytest.mark.parametrize("source, passed", [("base", "any"), ("rollouts", False), ("recovery", "any")])
def test_a_recipe_source_of_episodes_that_did_not_pass_is_refused(exp, tmp_path, source, passed):
    d = yaml.safe_load((REPO / "specs" / "recipes" / "fridge_loop.yaml").read_text())
    d["sources"][source]["passed"] = passed
    bad = tmp_path / "recipe.yaml"
    bad.write_text(yaml.safe_dump(d))
    edit(exp, lambda x: x.update(recipe=str(bad)))
    with pytest.raises(specs.SpecError, match=f"source '{source}': passed {passed!r}, but the dataset converts passed episodes only"):
        load(exp)


def test_datagen_needs_a_converter_and_a_train_split(exp, tmp_path):
    bad = tmp_path / "datagen.yaml"
    d = yaml.safe_load((REPO / "specs" / "datagen" / "fridge_panda_v2.yaml").read_text())
    d.pop("converter")
    bad.write_text(yaml.safe_dump(d))
    edit(exp, lambda x: x.update(datagen=str(bad)))              # an absolute path stays as it is under the repo
    with pytest.raises(specs.SpecError, match="needs a `converter:` and a `train` split"):
        load(exp)


@pytest.mark.parametrize("stop, needle", [
    ({"any": [{"metric": "heldout.loss", "ge": 0.5}]}, "unknown metric 'heldout.loss'"),
    ({"any": [{"metric": "probe.success_rate", "ge": 0.5}]}, "unknown metric 'probe.success_rate'"),
    ({"any": [{"metric": "heldout.success_rate"}]}, "exactly one of"),
    ({"any": [{"metric": "heldout.success_rate", "ge": 0.5, "lt": 0.9}]}, "exactly one of"),
    ({"any": [{"metric": "heldout.success_rate", "ge": 0.5, "plateau": {"patience": 1}}]}, "exactly one of"),
    ({"any": [{"metric": "heldout.success_rate", "eq": 0.5}]}, "stop.any.0.eq"),
    ({"any": [{"metric": "heldout.success_rate", "ge": 1.5}]}, "stop.any.0.ge"),
    ({"any": [{"metric": "heldout.success_rate", "ge": 0.5, "for_turns": 0}]}, "stop.any.0.for_turns"),
    ({"any": [{"metric": "heldout.success_rate", "plateau": {"patience": 0}}]}, "stop.any.0.plateau.patience"),
    ({"any": []}, "stop.any"),
    ({}, "exactly one of any, all"),
    ({"any": [{"metric": "heldout.success_rate", "ge": 0.5}], "all": [{"metric": "heldout.success_rate", "ge": 0.5}]},
     "exactly one of any, all"),
    ({"first": [{"metric": "heldout.success_rate", "ge": 0.5}]}, "stop.first"),
])
def test_bad_stop(exp, stop, needle):
    edit(exp, lambda d: d.update(stop=stop))
    with pytest.raises(specs.SpecError) as e:
        load(exp)
    assert needle in str(e.value)


# ------------------------------------------------------------------ recovery.quota: the recipe's amounts or the recovery specs'
def recipe(exp, tmp_path, fn):
    """The experiment on a copy of the repo's loop recipe, changed by `fn`."""
    d = yaml.safe_load((REPO / "specs" / "recipes" / "fridge_loop.yaml").read_text())
    fn(d)
    p = tmp_path / "recipe.yaml"
    p.write_text(yaml.safe_dump(d, sort_keys=False))
    return edit(exp, lambda x: x.update(recipe=str(p)))


def from_recipe(exp):
    return edit(exp, lambda d: d["recovery"].update(quota="recipe"))


def quotas(e):
    phases = specs.task_phases(REPO, "open_fridge_door")
    return {k: specs.amounts(e, REPO, k).quota(phases) for k in e.recovery.named}


def test_quotas_are_the_recovery_specs_own_unless_asked_and_the_recipe_asking_for_more_is_warned_about(exp):
    e = load(exp)
    assert e.recovery.quota == "specs" and sorted(e.refs) == ["datagen", "eval.spec", "recipe", "recovery.dagger", "recovery.phases"]
    assert specs.quota_warnings(e, REPO) == [
        "recovery.dagger: the recipe takes 15 `open` episodes of dagger, specs/recovery/fridge_smolvla_dagger.yaml live.quota "
        "records at most 10"]


def test_the_recipes_amounts_as_quotas(exp):
    e = load(from_recipe(exp))
    assert quotas(e) == {"phases": {"approach": 10, "grasp": 10, "open": 0}, "dagger": {"approach": 5, "grasp": 10, "open": 15}}
    assert specs.quota_warnings(e, REPO) == []


@pytest.mark.parametrize("take, quota", [
    ("all", None), (20, None),                                                  # not per phase: the spec's own stays
    ({"grasp": "all", "open": 3}, {"approach": 0, "grasp": 10, "open": 3}),     # `all` of a phase: the spec's own of it
])
def test_an_amount_that_is_not_a_number_per_phase_keeps_the_specs_quota(exp, tmp_path, take, quota):
    e = load(from_recipe(recipe(exp, tmp_path, lambda d: d["take"].update(dagger=take))))
    assert quotas(e)["dagger"] == quota


def test_two_sources_of_a_kind_add_up(exp, tmp_path):
    def two(d):
        d["sources"]["more"] = dict(d["sources"]["dagger"])
        d["take"]["more"] = {"approach": 2}
    e = load(from_recipe(recipe(exp, tmp_path, two)))
    assert quotas(e)["dagger"] == {"approach": 7, "grasp": 10, "open": 15}


@pytest.mark.parametrize("fn, needle", [
    (lambda d: d.update(unit="frames"), "recipe: unit: frames"),
    (lambda d: (d["sources"].pop("dagger"), d["take"].pop("dagger")), "recipe: sources: no `recovery` source of `kind: dagger`"),
    (lambda d: d["take"]["dagger"].update(opne=1), "recipe: take.dagger.opne: not a phase of task open_fridge_door"),
])
def test_a_recipe_the_quota_cannot_come_from_is_refused(exp, tmp_path, fn, needle):
    recipe(exp, tmp_path, fn)
    load(exp)                                                       # fine while the recovery specs have their own quota
    from_recipe(exp)
    with pytest.raises(specs.SpecError) as e:
        load(exp)
    assert needle in str(e.value)


# ------------------------------------------------------------------ recovery.fill
def sampled_eval(exp, tmp_path):
    """The experiment on a copy of its eval spec with a mined `kind: sampled` set, `scenes`."""
    d = yaml.safe_load((REPO / "specs" / "eval" / "fridge_smolvla_v2.yaml").read_text())
    d["sets"]["scenes"] = dict(kind="sampled", count=5, sampler={"strategy": "sobol"}, pool={"initial": [700, 709]})
    p = tmp_path / "eval.yaml"
    p.write_text(yaml.safe_dump(d, sort_keys=False))
    return edit(exp, lambda x: x["eval"].update(spec=str(p)))


def fill(exp, **over):
    return edit(exp, lambda d: d["recovery"].update({"quota": "recipe", "fill": {"max_rounds": 3}, **over}))


def test_fill(exp, tmp_path):
    e = load(fill(sampled_eval(exp, tmp_path)))
    assert e.recovery.fill.max_rounds == 3 and specs.fill_sets(e, REPO) == ["scenes"]
    assert sorted(e.refs) == ["datagen", "eval.spec", "recipe", "recovery.dagger", "recovery.phases"]


@pytest.mark.parametrize("over, needle", [
    ({"quota": "specs"}, "recovery.fill: needs `recovery.quota: recipe`"),
    ({"dagger": None, "phases": None}, "recovery.fill: needs `recovery.quota: recipe` and a `recovery.dagger` spec"),
    ({"fill": {"max_rounds": 0}}, "recovery.fill.max_rounds"),
])
def test_bad_fill(exp, tmp_path, over, needle):
    fill(sampled_eval(exp, tmp_path), **over)
    with pytest.raises(specs.SpecError) as e:
        load(exp)
    assert needle in str(e.value)


def test_fill_needs_a_sampled_mined_set_and_a_number_per_phase(exp, tmp_path):
    fill(exp)                                                   # the repo's eval spec mines training starts only
    with pytest.raises(specs.SpecError, match="recovery.fill: .* has no `kind: sampled` set that .* mines"):
        load(exp)
    sampled_eval(exp, tmp_path)
    recipe(exp, tmp_path, lambda d: d["take"].update(dagger="all"))
    with pytest.raises(specs.SpecError, match="recovery.fill: the recipe takes no number per phase"):
        load(exp)
