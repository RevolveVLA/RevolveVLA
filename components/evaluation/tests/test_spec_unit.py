"""core/spec.py: loading, defaults, hash, validation errors naming the yaml path."""
import copy
import dataclasses
from pathlib import Path

import pytest
from datagen.core.spec import PluginRef, Range, SpecError

from evaluation.core import spec as S

REPO = Path(__file__).resolve().parents[3]
TRAIN = {
    "task": "t", "robot": "r", "out": "runs/train_run", "generator": {"plugin": "fake_datagen"},
    "randomisers": {"fake_datagen": {"x": [-0.5, 0.5], "y": [1, 2]}},
    "splits": {"train": {"target": 3, "pool": {"initial": [0, 9]}},
               "heldout": {"target": 2, "pool": {"initial": [20, 24]}, "record": False}},
}
RAW = {
    "train": "train.yaml", "out": "runs/eval_run", "ckpt": {"source": "local", "path": "runs/ckpts/x"},
    "sets": {"heldout": {"count": 4, "sampler": {"strategy": "sobol"}, "pool": {"initial": [100, 109]},
                         "min_distance": {"value": 0.1, "realised": True}},
             "train": {"from": "train", "count": 2}},
    "rollouts": 3, "retries": 1,
}


@pytest.fixture
def root(tmp_path):
    import yaml
    (tmp_path / "train.yaml").write_text(yaml.safe_dump(TRAIN))
    return tmp_path


def parse(root, **edits):
    raw = copy.deepcopy(RAW)
    for k, v in edits.items():
        raw[k] = v
    return S.parse(raw, "eval.yaml", root)


@pytest.mark.parametrize("name", ["fridge_panda_v2", "drawer_so101xl_v2", "smoke_v2"])
def test_the_repo_examples_load(name):
    spec = S.load(REPO / "specs" / "eval" / f"{name}.yaml", REPO)
    assert spec.train.out == f"runs/datagen/{name}" and spec.train_manifest == f"runs/datagen/{name}/state.json"
    assert spec.judge.plugin == "c0" and spec.rollout.plugin == "sim" and spec.training == PluginRef("datagen")
    assert all(s.pool.initial[0] >= 500 for s in spec.sets.values() if s.kind == "heldout")


@pytest.mark.parametrize("name", ["fridge_smolvla_phases", "fridge_smolvla_dagger"])
def test_the_smolvla_recovery_specs_sample_their_own_minable_scenes(name):
    spec = S.load(REPO / "specs" / "eval" / f"{name}.yaml", REPO)
    (s,) = spec.sets.values()
    taken = [r for p in spec.train.splits for r in p.pool.ranges()] + [(500, 599)]       # training, aside, the held-out set of fridge_smolvla_v2
    assert (s.kind, s.count) == ("sampled", 5) and not any(s.pool.ranges()[0][0] <= b and a <= s.pool.ranges()[0][1] for a, b in taken)


def test_values_and_defaults(root):
    spec = parse(root)
    assert spec.train.out == "runs/train_run" and spec.ckpt == S.CkptSpec("local", {"path": "runs/ckpts/x"})
    h, t = spec.sets["heldout"], spec.sets["train"]
    assert (h.kind, h.count, h.sampler.strategy, h.pool.ranges(), h.plugin) == ("heldout", 4, "sobol", [(100, 109)], "heldout")
    assert h.min_distance.source == "train" and h.min_distance.realised
    assert (t.kind, t.source, t.count, t.plugin) == ("train", "train", 2, "train")
    assert spec.runner == S.RunnerSpec(21, 0.0) and spec.run == S.RunSpec(None, True)
    bare = S.parse({"train": "train.yaml", "out": "o", "sets": {"h": {"count": 1, "pool": {"initial": [100, 100]}}}}, "e", root)
    assert (bare.rollouts, bare.retries, bare.ckpt, bare.judge.plugin, bare.policy.plugin) == (1, 0, None, "c0", "smolvla")
    assert bare.out == str(root / "o") and bare.root == root                       # `out` is resolved against the root
    assert S.parse({**RAW, "out": str(root / "abs")}, "e", root).out == str(root / "abs")


def test_judge_criterion_and_params(root):
    j = parse(root, judge={"criterion": "c0", "grip": 1}).judge
    assert (j.plugin, dict(j.params)) == ("c0", {"grip": 1})


def test_hash_ignores_out_and_run_but_not_settings(root):
    base = parse(root)
    assert parse(root, out="elsewhere", run={"workers": 4, "headless": False}).hash == base.hash
    assert parse(root, rollouts=4).hash != base.hash
    assert parse(root, runner={"actions_per_chunk": 30}).hash != base.hash
    other = dataclasses.replace(base, train=dataclasses.replace(base.train, seed=1))
    assert other.hash != base.hash


def test_runner_n_action_steps_and_actions_per_chunk(root):
    r = lambda **runner: parse(root, runner=runner).runner
    assert r() == S.RunnerSpec(21, 0.0, None) and r().n_action_steps == 20
    assert r(n_action_steps=10) == S.RunnerSpec(11, 0.0) and r(actions_per_chunk=31).n_action_steps == 30
    assert r(n_action_steps=10, actions_per_chunk=11) == S.RunnerSpec(11, 0.0)            # consistent: accepted
    assert parse(root, runner={"n_action_steps": 10}).hash == parse(root, runner={"actions_per_chunk": 11}).hash
    with pytest.raises(SpecError, match=r"runner: n_action_steps 10 and actions_per_chunk 30 disagree"):
        r(n_action_steps=10, actions_per_chunk=30)
    with pytest.raises(SpecError, match=r"runner.n_action_steps: must be >= 1"):
        r(n_action_steps=0)


def test_runner_temporal_ensembling(root):
    spec = parse(root, runner={"chunk_size_threshold": 0.5, "temporal_ensembling": {"aggregate": "latest_only"}})
    assert spec.runner == S.RunnerSpec(21, 0.5, "latest_only") and spec.runner.warning is None
    assert spec.hash != parse(root, runner={"chunk_size_threshold": 0.5}).hash
    for name in S.AGGREGATE_FNS:
        assert parse(root, runner={"temporal_ensembling": {"aggregate": name}}).runner.aggregate == name
    for bad, match in [({"aggregate": "median"}, r"runner.temporal_ensembling.aggregate: unknown aggregate 'median' \(known: \['weighted_average'"),
                       ({}, r"runner.temporal_ensembling: missing key 'aggregate'"),
                       ({"aggregate": "average", "x": 1}, r"runner.temporal_ensembling.x: unknown key")]:
        with pytest.raises(SpecError, match=match):
            parse(root, runner={"temporal_ensembling": bad})


def test_runner_aggregate_without_overlap_warns(root):
    r = parse(root, runner={"temporal_ensembling": {"aggregate": "average"}}).runner          # threshold 0: parses, warns
    assert "no effect with chunk_size_threshold 0" in r.warning and "'average'" in r.warning
    assert S.RunnerSpec().warning is None


def test_runner_params_and_text():
    assert S.RunnerSpec().params() == dict(actions_per_chunk=21, chunk_size_threshold=0.0)            # no aggregate override
    r = S.RunnerSpec(11, 0.5, "conservative")
    assert r.params() == dict(actions_per_chunk=11, chunk_size_threshold=0.5, aggregate_fn_name="conservative")
    assert S.RunnerSpec().describe() == "20 action steps (21 per chunk), chunk_size_threshold 0.0, aggregate none (no overlap)"
    assert "aggregate weighted_average (default)" in S.RunnerSpec(21, 0.5).describe()
    assert "10 action steps (11 per chunk)" in r.describe() and "aggregate conservative" in r.describe()


def test_the_default_hash_is_as_before_the_aggregate_field(root):
    """An out written before `aggregate` existed keeps its hash (the default runner block is hashed as it was)."""
    import hashlib, json
    spec = parse(root)
    d = dataclasses.asdict(spec) | {"train": spec.train.hash}
    d.pop("out"), d.pop("run"), d.pop("root"), d.pop("recovery")
    assert "aggregate" in d["runner"]
    del d["runner"]["aggregate"]
    assert spec.hash == hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:16]


def test_train_path_is_relative_to_root_or_absolute(root):
    assert parse(root).train.task == "t"
    assert parse(root, train=str(root / "train.yaml")).train.task == "t"
    with pytest.raises(SpecError, match="cannot read"):
        S.parse(RAW | {"train": "missing.yaml"}, "e", root)


@pytest.mark.parametrize("edits, match", [
    ({"nope": 1}, r"eval.yaml.nope: unknown key"),
    ({"rollouts": 0}, r"eval.yaml.rollouts: must be >= 1"),
    ({"retries": -1}, r"eval.yaml.retries: must be >= 0"),
    ({"runner": {"chunk_size_threshold": 1.5}}, r"runner.chunk_size_threshold: must be in \[0, 1\]"),
    ({"runner": {"actions_per_chunk": 0}}, r"runner.actions_per_chunk: must be >= 1"),
    ({"runner": {"chunks": 1}}, r"runner.chunks: unknown key"),
    ({"run": {"workers": 0}}, r"run.workers: must be >= 1"),
    ({"ckpt": {"path": "x"}}, r"ckpt: missing key 'source'"),
    ({"judge": {"plugin": "c2"}}, r"judge: missing key 'criterion'"),
    ({"sets": {}}, r"eval.yaml.sets: needs at least one set"),
    ({"sets": {"h": {"count": 1}}}, r"sets.h: missing key 'pool'"),
    ({"sets": {"h": {"count": 1, "pool": {"initial": [100, 101]}, "poool": 1}}}, r"sets.h.poool: unknown key"),
    ({"sets": {"h": {"count": 5, "pool": {"initial": [100, 102]}}}}, r"sets.h.pool: 3 seeds cannot reach count 5"),
    ({"sets": {"h": {"count": 1, "pool": {"initial": [8, 12]}}}}, r"sets.h.pool: seeds \[8, 12\] overlap \[0, 9\] of training split 'train'"),
    ({"sets": {"a": {"count": 1, "pool": {"initial": [100, 105]}}, "b": {"count": 1, "pool": {"initial": [105, 110]}}}},
     r"sets.b.pool: .*overlap .* of set 'a'"),
    ({"sets": {"h": {"count": 1, "pool": {"initial": [100, 101]}, "min_distance": {"value": 0}}}}, r"min_distance.value: must be > 0"),
    ({"sets": {"h": {"count": 1, "pool": {"initial": [100, 101]}, "min_distance": {"value": 1, "from": "nope"}}}},
     r"min_distance.from: 'nope' is not a split of the training spec"),
    ({"sets": {"h": {"count": 1, "pool": {"initial": [100, 101]}, "sampler": {"bins": {"fake_datagen.nope": 2}}}}},
     r"sets.h.sampler.bins.fake_datagen.nope"),
    ({"sets": {"h": {"count": 1, "pool": {"initial": [100, 101]}, "randomisers": {"fake_datagen": {"z": [0, 1]}}}}},
     r"sets.h.randomisers.fake_datagen.z: not a dim of the training spec"),
    ({"sets": {"h": {"count": 1, "pool": {"initial": [100, 101]}, "randomisers": {"fake_datagen": {"x": [-0.1, 0.7]}}}}},
     r"sets.h.randomisers.fake_datagen.x: Range\(lo=-0.1, hi=0.7\) is outside the training range Range\(lo=-0.5, hi=0.5\)"),
    ({"sets": {"t": {"from": "train", "count": 9}}}, r"sets.t.count: 9 > the 3 configs"),
    ({"sets": {"t": {"from": "nope", "count": 1}}}, r"sets.t.from: 'nope' is not a split"),
    ({"sets": {"t": {"from": "train", "count": 1, "pool": {"initial": [1, 2]}}}}, r"sets.t.pool: unknown key"),
])
def test_errors_name_the_yaml_path(root, edits, match):
    with pytest.raises(SpecError, match=match):
        parse(root, **edits)


def test_a_sampled_set_is_drawn_like_a_held_out_one_but_is_not_one(root):
    sampled = {"count": 2, "pool": {"initial": [100, 109]}, "kind": "sampled"}
    spec = parse(root, sets={"s": sampled, "h": {"count": 1, "pool": {"initial": [200, 201]}}})
    assert (spec.sets["s"].kind, spec.sets["s"].plugin, spec.sets["s"].pool.ranges()) == ("sampled", "heldout", [(100, 109)])
    assert spec.sets["h"].kind == "heldout" and spec.pool_ranges("s") == [(100, 109)]
    assert spec.leakage()["sets"] == {"s": {"kind": "sampled", "pool": [(100, 109)]}, "h": {"kind": "heldout", "pool": [(200, 201)]}}
    assert parse(root, sets={"s": sampled}).hash != parse(root, sets={"s": sampled | {"kind": "heldout"}}).hash
    with pytest.raises(SpecError, match=r"sets.s.kind: 'train' is not heldout"):
        parse(root, sets={"s": sampled | {"kind": "train"}})
    with pytest.raises(SpecError, match=r"sets.s.pool: seeds \[8, 12\] overlap \[0, 9\] of training split 'train'"):
        parse(root, sets={"s": sampled | {"pool": {"initial": [8, 12]}}})


def test_narrower_randomisers_are_kept_and_the_unrecorded_training_pool_may_be_reused(root):
    spec = parse(root, sets={"h": {"count": 1, "pool": {"initial": [20, 24]},
                                   "randomisers": {"fake_datagen": {"x": [-0.1, 0.1]}}}})
    assert spec.sets["h"].randomisers["fake_datagen"]["x"] == Range(-0.1, 0.1)      # training's heldout split is not trained on


def test_unreadable_yaml(tmp_path):
    (tmp_path / "bad.yaml").write_text("a: [")
    with pytest.raises(SpecError, match="cannot read"):
        S.load(tmp_path / "bad.yaml", tmp_path)


def test_run_reset_is_relaunch_or_warm_and_not_hashed(root):
    assert parse(root).run.reset == "relaunch"
    warm = parse(root, run={"reset": "warm", "workers": 2})
    assert warm.run == S.RunSpec(2, True, "warm") and warm.hash == parse(root).hash
    with pytest.raises(SpecError, match=r"run.reset: must be one of \['relaunch', 'warm'\], got 'hot'"):
        parse(root, run={"reset": "hot"})


def test_recovery_is_optional_validated_and_hashed_only_when_enabled(root):
    plain = parse(root)
    assert plain.recovery is None and not plain.coupled
    on = parse(root, recovery={"spec": "specs/recovery/x.yaml"})
    assert on.recovery == S.RecoveryRef("specs/recovery/x.yaml", True) and on.coupled and on.hash != plain.hash
    off = parse(root, recovery={"spec": "specs/recovery/x.yaml", "enabled": False})
    assert off.recovery.enabled is False and not off.coupled and off.hash == plain.hash        # a disabled recovery changes nothing
    assert parse(root, recovery={"spec": "other.yaml"}).hash != on.hash and parse(root, run={"workers": 3}).hash == plain.hash
    with pytest.raises(SpecError, match=r"recovery.enabled: expected true/false"):
        parse(root, recovery={"spec": "x.yaml", "enabled": "yes"})
    with pytest.raises(SpecError, match=r"recovery"):
        parse(root, recovery={"enabled": True})
