"""Unit tests of the loop's state machine and inputs (plan.py): next step, skips, the stop rule, each step's commands, the held-out
guard, what a finished step produced, summary.json."""
import json
import sys
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "components" / "manager" / "src")] + [str(REPO / "components" / c / "src")
                                                                  for c in ("datagen", "evaluation", "recovery", "recipe")]
from manager import bind  # noqa: E402
from manager import cli  # noqa: E402
from manager import plan as P  # noqa: E402

from revolve_common import specs  # noqa: E402

SPEC = REPO / "specs" / "experiments" / "fridge_panda_v2.yaml"


def experiment(**over):
    stop = over.pop("stop", None)
    e = specs.load_experiment(SPEC)
    return e.model_copy(update={**over, **({"stop": specs.Stop.model_validate(stop)} if stop else {})})


@pytest.fixture
def exp():
    return experiment(max_turns=3, stop={"any": [{"metric": "heldout.success_rate", "ge": 1.0}]})


@pytest.fixture
def paths(tmp_path):
    return P.Paths(tmp_path / "runs" / "fridge_panda_v2")


def finish(st, k, step, **outputs):
    st["turns"][k]["steps"][step].update(state="done", outputs=outputs)


def drive(st, exp, passed):
    """Walk the plan with every step succeeding; passed(k) = turn k's held-out first-try passes of 10 rollouts."""
    seen = []
    while True:
        a = P.next_action(st, exp)
        seen.append(a)
        if a[0] == "stop":
            return seen
        if a[0] == "turn":
            st["turns"].append(P.new_turn(a[1]))
        elif a[0] == "skip":
            st["turns"][a[1]]["steps"][a[2]]["state"] = "skipped"
        else:
            out = dict(rollouts=10, first_try_passed=passed(a[1]), passed_with_retries=passed(a[1])) if a[2] == "eval_heldout" else {}
            finish(st, a[1], a[2], **out)


def test_order_and_stop_on_max_turns(exp):
    st = P.new_state(exp, SPEC)
    seen = drive(st, exp, lambda k: 5)
    runs = [(a[1], a[2]) for a in seen if a[0] == "run"]
    assert runs[:4] == [(0, s) for s in ("datagen", "train", "eval_heldout", "eval_mined")]
    assert runs[4:11] == [(1, s) for s in ("recover", "dagger", "recipe", "dataset", "train", "eval_heldout", "eval_mined")]
    assert runs[11:] == [(2, s) for s in ("recover", "dagger", "recipe", "dataset", "train", "eval_heldout")]
    assert ("skip", 2, "eval_mined", "no turn follows: nothing to mine") in seen
    assert seen[-1] == ("stop", "max_turns") and len(st["turns"]) == 3


def test_stop_when_every_heldout_rollout_passes(exp):
    st = P.new_state(exp, SPEC)
    seen = drive(st, exp, lambda k: 10 if k == 1 else 5)
    assert seen[-1] == ("stop", "condition", "heldout.success_rate ge 1.0 (now 1.000)") and len(st["turns"]) == 2
    assert st["turns"][1]["steps"]["eval_mined"]["state"] == "skipped"


def test_stop_by_for_turns_and_plateau():
    e = experiment(max_turns=6, stop={"any": [{"metric": "heldout.success_rate", "ge": 0.8, "for_turns": 2}]})
    st = P.new_state(e, SPEC)
    seen = drive(st, e, lambda k: [3, 9, 5, 8, 9, 10][k])
    assert seen[-1][:2] == ("stop", "condition") and len(st["turns"]) == 5          # 0.8 then 0.9: two turns in a row
    e = experiment(max_turns=6, stop={"all": [{"metric": "heldout.success_rate", "plateau": {"patience": 1}},
                                              {"metric": "heldout.success_rate_with_retries", "ge": 0.5}]})
    st = P.new_state(e, SPEC)
    seen = drive(st, e, lambda k: [3, 6, 6, 9][k])
    assert seen[-1][:2] == ("stop", "condition") and len(st["turns"]) == 3          # no rise at turn 2


def test_unconfigured_steps_are_skipped(exp):
    e = experiment(max_turns=2, recovery=specs.Recovery(dagger=exp.recovery.dagger))
    st = P.new_state(e, SPEC)
    seen = drive(st, e, lambda k: 5)
    assert ("skip", 1, "recover", "no recovery.phases in the experiment") in seen
    assert not [a for a in seen if a[0] == "skip" and a[2] == "dagger"]
    e = experiment(max_turns=2, recovery=specs.Recovery(phases=exp.recovery.phases))
    assert ("skip", 1, "dagger", "no recovery.dagger in the experiment") in drive(P.new_state(e, SPEC), e, lambda k: 5)


def test_eval_mined_only_when_something_reads_it(exp, tmp_path):
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text("sources: {base: {plugin: datagen, manifest: m.json}}\n")
    e = experiment(max_turns=2, recipe=str(recipe), recovery=specs.Recovery())
    st = P.new_state(e, SPEC)
    for s in ("datagen", "train", "eval_heldout"):
        finish(st, 0, s)
    assert P.next_action(st, e) == ("skip", 0, "eval_mined", "neither the phase recovery nor the recipe reads it")
    assert P.next_action(P.new_state(exp, SPEC), exp) == ("run", 0, "datagen")


def test_single_turn_and_a_failed_step(exp):
    e = experiment(max_turns=1)
    assert drive(P.new_state(e, SPEC), e, lambda k: 5)[-1] == ("stop", "max_turns")
    st = P.new_state(exp, SPEC)
    st["turns"][0]["steps"]["datagen"]["state"] = "failed"
    assert P.next_action(st, exp) == ("stop", "failed")


def test_a_resume_tries_failed_steps_again_counting_only_new_attempts(exp):
    st = P.new_state(exp, SPEC)
    s = st["turns"][0]["steps"]["datagen"]
    s.update(state="failed", attempts=[dict(state="failed"), dict(state="failed")])
    P.reopen(st, exp)
    assert s["state"] == "pending" and s["since"] == 2 and P.next_action(st, exp) == ("run", 0, "datagen")
    st["turns"][0]["steps"]["train"].update(state="running")          # a step that was running stays as it is: re-attached
    P.reopen(st, exp)
    assert st["turns"][0]["steps"]["train"]["state"] == "running" and "since" not in st["turns"][0]["steps"]["train"]


def test_a_raised_max_turns_mines_the_last_turn_again(exp):
    st = P.new_state(exp, SPEC)
    e = experiment(max_turns=1, stop={"any": [{"metric": "heldout.success_rate", "ge": 1.0}]})
    assert drive(st, e, lambda k: 5)[-1] == ("stop", "max_turns")
    mined = st["turns"][0]["steps"]["eval_mined"]
    assert mined["state"] == "skipped"
    P.reopen(st, e)                                                    # nothing changed: the skip holds
    assert mined["state"] == "skipped"
    P.reopen(st, exp)                                                  # max_turns 3: a turn follows
    assert mined["state"] == "pending" and "reason" not in mined and P.next_action(st, exp) == ("run", 0, "eval_mined")


def test_a_skipped_step_is_reopened_only_while_nothing_after_it_has_run(exp):
    """recovery.dagger added with --accept-spec-change: dagger runs if the turn's recipe has not been made yet."""
    def turn_1(**states):
        st = P.new_state(exp, SPEC)
        st["turns"].append(P.new_turn(1))
        for name, s in states.items():
            st["turns"][1]["steps"][name].update(state=s)
        P.reopen(st, exp)
        return {n: s["state"] for n, s in st["turns"][1]["steps"].items()}
    assert turn_1(recover="done", dagger="skipped")["dagger"] == "pending"
    for later in (dict(recipe="done"), dict(recipe="running"), dict(recipe="done", dataset="done", train="done")):
        assert turn_1(recover="done", dagger="skipped", **later)["dagger"] == "skipped", later
    assert turn_1(recover="done", dagger="skipped", recipe="failed")["dagger"] == "pending"     # made nothing: retried, after dagger
    both = turn_1(recover="skipped", dagger="skipped")                  # two in a row, nothing after: both
    assert (both["recover"], both["dagger"]) == ("pending", "pending")


def test_spec_hash_follows_the_component_specs(exp, tmp_path):
    h = P.spec_hash(SPEC, exp)
    copy = tmp_path / SPEC.name
    copy.write_text(SPEC.read_text().replace("steps: 2000", "steps: 3000"))
    assert P.spec_hash(copy, exp) != h
    assert P.spec_hash(SPEC, exp) == h and P.new_state(exp, SPEC)["spec_sha256"] == h


# ------------------------------------------------------------------ inputs of each step
def rel(c):
    return [Path(x).name if "/" in str(x) else str(x) for x in c[2:]]


def test_turn_0_commands(exp, paths):
    st = P.new_state(exp, SPEC)
    d = P.step_params(st, 0, "datagen", exp, paths)
    assert d["commands"] == [paths.cmd("datagen", paths.datagen_spec, "all")] and d["specs"][str(paths.datagen_spec)]["out"].endswith("datagen")
    finish(st, 0, "datagen", dataset=str(paths.datagen / "datasets" / "train"), val_dataset=None)
    t = P.step_params(st, 0, "train", exp, paths)
    c = t["commands"][0]
    assert c[2:5] == ["train", str(paths.datagen / "datasets" / "train"), "--out"] and "--prev" not in c and "--val-dataset" not in c
    assert c[c.index("--mode") + 1] == "finetune_last" and c[c.index("--backend") + 1] == "gpu_machine"
    assert json.loads(c[c.index("--settings") + 1]) == {"scratch": "~/revolve_scratch"}
    e = P.step_params(st, 0, "eval_heldout", exp, paths)
    assert e["commands"] == [paths.cmd("evaluate", paths.eval_spec(0), "all", "--set", "heldout")] and e["sets"] == ["heldout"]
    assert P.step_params(st, 0, "eval_mined", exp, paths)["sets"] == ["train"]
    assert e["specs"][str(paths.eval_spec(0))]["ckpt"]["path"].endswith("turn_0/ckpt")


def test_recovery_only_training_starts_with_the_demonstrations(paths):
    e = experiment(training=specs.load_experiment(SPEC).training.model_copy(update={"mode": "finetune_recovery_only"}))
    st = P.new_state(e, SPEC)
    finish(st, 0, "datagen", dataset="d", val_dataset=None)
    c = P.step_params(st, 0, "train", e, paths)["commands"][0]
    assert c[c.index("--mode") + 1] == "finetune_last"                   # turn 0: demonstrations only, nothing to recover from
    st["turns"].append(P.new_turn(1))
    finish(st, 1, "dataset", dataset="d", val_dataset=None)
    c = P.step_params(st, 1, "train", e, paths)["commands"][0]
    assert c[c.index("--mode") + 1] == "finetune_recovery_only"


def test_the_steps_run_this_repos_revolve_whatever_the_shell_exports(exp, paths, monkeypatch):
    for name in ("REVOLVE_CLI", "REVOLVE_STUB"):
        monkeypatch.setenv(name, "/tmp/stub")
    c = P.step_params(P.new_state(exp, SPEC), 0, "datagen", exp, P.Paths(paths.exp))["commands"][0]
    assert c[1] == str(REPO / "revolve")
    assert P.step_params(P.new_state(exp, SPEC), 0, "datagen", exp, P.Paths(paths.exp, "/x/stub.py"))["commands"][0][1] == "/x/stub.py"


def test_turn_k_chain(exp, paths):
    st = P.new_state(exp, SPEC)
    st["turns"].append(P.new_turn(1))
    r = P.step_params(st, 1, "recover", exp, paths)
    spec = paths.turn(1) / "specs" / "recover_phases.yaml"
    assert r["commands"] == [paths.cmd("recover", spec, "collect"), paths.cmd("recover", spec, "run")]      # no `check`
    assert r["specs"][str(spec)]["from"]["eval"].endswith("turn_0/eval") and r["out"] == str(paths.phases(1))
    d = P.step_params(st, 1, "dagger", exp, paths)
    assert d["commands"][0][-2:] == [str(paths.turn(1) / "specs" / "recover_dagger.yaml"), "live"]
    assert d["specs"][d["commands"][0][-2]]["from"]["eval"] == str(paths.eval_spec(0)).replace(str(REPO) + "/", "")
    assert P.step_params(st, 1, "recipe", exp, paths)["commands"][0][2:] == [
        "recipe", str(paths.turn(1) / "specs" / "recipe.yaml"), "materialise"]
    finish(st, 1, "dataset", dataset=str(paths.dataset(1)), val_dataset=str(paths.dataset(1, "val")))
    t = P.step_params(st, 1, "train", exp, paths)["commands"][0]
    assert t[3] == str(paths.dataset(1)) and t[t.index("--prev") + 1] == str(paths.ckpt(0))
    assert t[t.index("--val-dataset") + 1] == str(paths.dataset(1, "val"))


@pytest.fixture
def ood_exp(tmp_path):
    """The evaluation has a second held-out set, `ood`, that the success rate is not taken on."""
    d = yaml.safe_load((REPO / specs.load_experiment(SPEC).eval.spec).read_text())
    d["sets"]["ood"] = dict(d["sets"]["heldout"], pool={"initial": [800, 809]}, count=5)
    spec = tmp_path / "eval.yaml"
    spec.write_text(yaml.safe_dump(d))
    return experiment(eval=specs.EvalRef(spec=str(spec), heldout=["heldout"]))


def test_every_heldout_set_is_kept_out_and_none_is_mined(ood_exp, paths):
    assert bind.heldout_sets(ood_exp) == ["heldout", "ood"] and bind.mined_sets(ood_exp) == ["train"]
    assert bind.recipe(ood_exp, paths, 1)["exclude"] == [str(paths.eval(0) / s) for s in ("heldout", "ood")]
    st = P.new_state(ood_exp, SPEC)
    heldout = P.step_params(st, 0, "eval_heldout", ood_exp, paths)
    assert heldout["sets"] == ["heldout"] and heldout["commands"] == [                    # the rate on `heldout`; `ood` is only sampled
        paths.cmd("evaluate", paths.eval_spec(0), "all", "--set", "heldout"), paths.cmd("evaluate", paths.eval_spec(0), "sample", "--set", "ood")]
    assert P.step_params(st, 0, "eval_mined", ood_exp, paths)["sets"] == ["train"]
    st["turns"].append(P.new_turn(1))
    ood = paths.eval(0) / "ood"
    (ood / "scene_800").mkdir(parents=True)
    selection(paths, 1, episode_dir=str(ood / "scene_800" / "episode_0"))
    with pytest.raises(P.HeldoutLeak, match="held-out"):
        P.step_params(st, 1, "dataset", ood_exp, paths)
    selection(paths, 1, config_seed=800)
    with pytest.raises(P.HeldoutLeak, match="seed 800"):
        P.step_params(st, 1, "dataset", ood_exp, paths)


def selection(paths, k, val=True, **item):
    run = paths.turn(k - 1) / "eval" / "train" / "scene_3"
    it = dict(kind="phase", episode_dir=str(run), result=str(run / "episode_0.json"), bag=str(run / "bag"), scene=str(run / "scene.yaml"),
              config_seed=3, passed=True, segment=None) | item
    (paths.recipe(k)).mkdir(parents=True, exist_ok=True)
    (paths.recipe(k) / "selection.json").write_text(json.dumps(dict(splits=dict(train=[it], val=[it] if val else []))))


def test_dataset_converts_the_selections_splits(exp, paths):
    st = P.new_state(exp, SPEC)
    st["turns"].append(P.new_turn(1))
    selection(paths, 1)
    p = P.step_params(st, 1, "dataset", exp, paths)
    sel = str(paths.recipe(1) / "selection.json")
    assert p["datasets"] == {s: str(paths.dataset(1, s)) for s in ("train", "val")} and p["commands"] == [
        paths.cmd("dataset", "convert", "--selection", sel, "--split", s, "--turn", 1, "--out", paths.dataset(1, s)) for s in ("train", "val")]
    selection(paths, 1, val=False)
    assert list(P.step_params(st, 1, "dataset", exp, paths)["datasets"]) == ["train"]
    finish(st, 1, "dataset", dataset=str(paths.dataset(1)), val_dataset=None)
    assert "--val-dataset" not in P.step_params(st, 1, "train", exp, paths)["commands"][0]


def test_heldout_never_trains(exp, paths):
    st = P.new_state(exp, SPEC)
    st["turns"].append(P.new_turn(1))
    held = paths.eval(0) / "heldout"
    (held / "scene_500").mkdir(parents=True)
    selection(paths, 1)
    P.step_params(st, 1, "dataset", exp, paths)                                 # mined scenes are fine
    for over in (dict(episode_dir=str(held / "scene_500" / "episode_0")), dict(scene=str(held / "scene_500" / "scene.yaml")),
                 dict(bag=str(held / "x")), dict(config_seed=500)):
        selection(paths, 1, **over)
        with pytest.raises(P.HeldoutLeak, match="held-out"):
            P.step_params(st, 1, "dataset", exp, paths)


# ------------------------------------------------------------------ what a finished step produced
def write(p, doc):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(doc))


def test_collect_datagen_recovery_recipe_dataset_train(paths):
    d = paths.datagen
    assert P.collect("datagen", dict(out=str(d)))[1] == "no manifest or no train dataset"
    write(d / "manifest.json", dict(episodes=[dict(passed=True), dict(passed=False), dict(passed=True)]))
    write(d / "datasets" / "train" / "meta" / "revolve_dataset.json", dict(episodes=2, frames=40))
    out, err = P.collect("datagen", dict(out=str(d)))
    assert err is None and out == dict(passed=2, dataset=str(d / "datasets" / "train"), episodes=2, frames=40, val_dataset=None)
    (d / "datasets" / "val").mkdir()
    assert P.collect("datagen", dict(out=str(d)))[0]["val_dataset"] == str(d / "datasets" / "val")
    assert P.collect("recover", dict(out=str(paths.phases(1))))[1] == "no recovery manifest"
    write(paths.phases(1) / "manifest.json", dict(episodes=[dict(passed=True), dict(passed=False)]))
    assert P.collect("recover", dict(out=str(paths.phases(1)))) == (dict(episodes=1, errors={}), None)
    write(paths.phases(1) / "manifest.json", dict(episodes=[], errors={"train_0": "plan: no plan"}))
    assert P.collect("recover", dict(out=str(paths.phases(1)))) == (dict(episodes=0, errors={"train_0": "plan: no plan"}), None)
    assert P.collect("recipe", dict(out=str(paths.recipe(1))))[1] == "no selection.json"
    write(paths.recipe(1) / "selection.json", dict(splits=dict(train=[1, 2], val=[3]), counts=[]))
    assert P.collect("recipe", dict(out=str(paths.recipe(1))))[0]["items"] == dict(train=2, val=1)
    turn = dict(datasets={s: str(paths.dataset(1, s)) for s in ("train", "val")})
    assert P.collect("dataset", turn)[1] == "no dataset summary"
    for s, n in (("train", 3), ("val", 1)):
        write(paths.dataset(1, s) / "meta" / "revolve_dataset.json", dict(episodes=n, frames=10 * n))
    out = P.collect("dataset", turn)[0]
    assert out["dataset"] == str(paths.dataset(1)) and out["val_dataset"] == str(paths.dataset(1, "val")) and out["episodes"] == 3
    assert P.collect("train", dict(out=str(paths.ckpt(1))))[1] == "no checkpoint"
    write(paths.ckpt(1) / "train.json", dict(steps=20, mode="finetune_last", losses=[[10, 1.0], [20, 0.5]]))
    (paths.ckpt(1) / "config.json").write_text("{}")
    assert P.collect("train", dict(out=str(paths.ckpt(1))))[0] == dict(ckpt=str(paths.ckpt(1)), steps=20, mode="finetune_last",
                                                                       final_loss=0.5)


def test_collect_eval(paths):
    row = lambda n, k, done=True: dict(rollouts=n, first_try_passed=k, first_try_pass_rate=k / n, passed_with_retries=k + 1,  # noqa: E731
                                       stack_errors=0, complete=done)
    p = dict(out=str(paths.eval(0)), sets=["heldout"])
    assert P.collect("eval_heldout", p)[1].startswith("incomplete evaluation")
    write(paths.eval(0) / "summary.json", dict(checkpoint=dict(id="abc"), sets=dict(heldout=row(10, 4), a=row(5, 5), b=row(5, 0, False))))
    out, err = P.collect("eval_heldout", p)
    assert err is None and (out["rollouts"], out["first_try_passed"], out["passed_with_retries"], out["checkpoint"]) == (10, 4, 5, "abc")
    out, err = P.collect("eval_mined", dict(p, sets=["a", "heldout"]))              # several sets are pooled
    assert err is None and (out["rollouts"], out["first_try_passed"]) == (15, 9) and out["sets"]["a"]["first_try_pass_rate"] == 1.0
    assert "['b']" in P.collect("eval_mined", dict(p, sets=["a", "b"]))[1]


def test_a_recovery_that_could_not_run_shows_in_the_summary_and_the_status(exp, paths, monkeypatch, capsys):
    st = P.new_state(exp, SPEC)
    st["turns"].append(P.new_turn(1))
    finish(st, 1, "recover", episodes=0, errors={"train_0_r0_t0": "plan: no plan"})
    finish(st, 1, "dagger", episodes=2, errors={})
    P.save(st, paths)
    turns = json.loads((paths.exp / "summary.json").read_text())["turns"]
    assert turns[1]["recovery"] == dict(recover=dict(episodes=0, errors={"train_0_r0_t0": "plan: no plan"}), dagger=dict(episodes=2, errors={}))
    assert "recovery" not in turns[0]
    monkeypatch.setattr(cli, "REPO", paths.exp.parent.parent)
    monkeypatch.setattr(cli, "exp_of", lambda arg: exp.name)
    cli.status(exp.name)
    out = capsys.readouterr().out
    assert "recover: 0 episodes, 1 could not be run\n      train_0_r0_t0: plan: no plan" in out and "dagger: 2 episodes\n" in out


def test_summary(exp, paths):
    st = P.new_state(exp, SPEC)
    finish(st, 0, "eval_heldout", rollouts=4, first_try_passed=3, passed_with_retries=4, sets={"heldout": {}})
    finish(st, 0, "datagen", dataset="d", episodes=4, frames=9)
    st["turns"][0]["steps"]["train"]["attempts"] = [dict(state="failed", error="exit 1", wall_s=3.0), dict(state="succeeded", wall_s=5.0)]
    P.save(st, paths)
    s = json.loads((paths.exp / "summary.json").read_text())
    assert s["turns"][0]["heldout"]["heldout.success_rate"] == 0.75 and s["turns"][0]["data"]["episodes"] == 4
    assert s["turns"][0]["steps"]["train"] == dict(state="pending", attempts=2, wall_s=8.0, error=None, reason=None)
    assert json.loads((paths.exp / "state.json").read_text())["spec_sha256"] == P.spec_hash(SPEC, exp)


def test_dry_run_warns_where_the_recipe_asks_for_more_than_the_specs_record(monkeypatch, capsys):
    monkeypatch.setattr(cli.check, "bound", lambda e: [])
    assert cli.dry_run(str(SPEC), 1) == 0
    out = capsys.readouterr()
    assert "WARN recovery.dagger: the recipe takes 15 `open` episodes" in out.err and "WARN" not in out.out


# ------------------------------------------------------------------ recovery.fill: rounds of the dagger step
SAMPLED = dict(kind="sampled", count=5, sampler={"strategy": "sobol"}, pool={"initial": [700, 709], "replacement": [710, 729]})


def fill_experiment(tmp_path, max_rounds=3, take=None):
    """The example with `recovery.fill`: an eval spec with a mined `kind: sampled` set, `take` of the DAgger runs."""
    ev = yaml.safe_load((REPO / specs.load_experiment(SPEC).eval.spec).read_text())
    ev["sets"]["scenes"] = SAMPLED
    rec = yaml.safe_load((REPO / specs.load_experiment(SPEC).recipe).read_text())
    rec["take"]["dagger"] = take or {"approach": 10, "grasp": 10}
    (tmp_path / "eval.yaml").write_text(yaml.safe_dump(ev, sort_keys=False))
    (tmp_path / "recipe.yaml").write_text(yaml.safe_dump(rec, sort_keys=False))
    e = specs.load_experiment(SPEC)
    recovery = e.recovery.model_copy(update={"quota": "recipe", "fill": specs.Fill(max_rounds=max_rounds)})
    return experiment(eval=specs.EvalRef(spec=str(tmp_path / "eval.yaml"), heldout=["heldout"]), recipe=str(tmp_path / "recipe.yaml"),
                      recovery=recovery)


def run_round(s, e, st, paths, **got):
    """The next round of turn 1's dagger step, recording `got` passed episodes per phase -> (its params, finish's answer)."""
    params = P.step_params(st, 1, "dagger", e, paths)
    return params, P.finish(s, e, "dagger", params, dict(episodes=sum(got.values()), errors={}, got=got))


def turn_1(e):
    st = P.new_state(e, SPEC)
    st["turns"].append(P.new_turn(1))
    return st, st["turns"][1]["steps"]["dagger"]


def test_rounds_ask_for_what_is_missing_and_the_recipe_reads_them_all(tmp_path, paths):
    e = fill_experiment(tmp_path)
    st, s = turn_1(e)
    params, out = run_round(s, e, st, paths, approach=4, grasp=10)
    assert out is None and params["asked"] == {"approach": 10, "grasp": 10} and "round" not in params
    assert params["specs"][str(paths.turn(1) / "specs" / "recover_dagger.yaml")]["live"]["quota"] == {"approach": 10, "grasp": 10, "open": 0}
    assert P.step_params(st, 1, "recipe", e, paths)["specs"].popitem()[1]["sources"]["dagger"]["run"].endswith("turn_1/recovery_dagger")
    params, out = run_round(s, e, st, paths, approach=4)
    assert out is None and params["round"] == 2 and params["out"] == str(paths.dagger(1, 2)) == params["watch"]
    spec = paths.turn(1) / "specs" / "recover_dagger_r2.yaml"
    doc = params["specs"][str(spec)]
    assert params["commands"] == [paths.cmd("recover", spec, "live")] and doc["live"]["quota"] == {"approach": 6, "grasp": 0, "open": 0}
    assert doc["from"] == {"eval": bind.ref(paths.dagger_eval_spec(1, 2)), "sets": ["scenes"]} and doc["out"].endswith("recovery_dagger_r2")
    assert str(paths.dagger_eval_spec(1, 2)) in params["specs"]
    params, out = run_round(s, e, st, paths, approach=2)
    assert params["out"] == str(paths.dagger(1, 3)) and (out["rounds"], out["episodes"]) == (3, 20)
    assert out["asked"] == [dict(source="dagger", phase=p, asked=10, got=10, short=None) for p in ("approach", "grasp")]
    runs = P.step_params(st, 1, "recipe", e, paths)["specs"].popitem()[1]["sources"]
    assert [Path(r).name for r in runs["dagger"]["run"]] == ["recovery_dagger", "recovery_dagger_r2", "recovery_dagger_r3"]
    assert runs["recovery"]["run"].endswith("turn_1/recovery_phases")


@pytest.mark.parametrize("rounds, why", [
    ([dict(approach=4), dict()], "nothing new in a round"),
    ([dict()], "nothing new in a round"),
    ([dict(approach=4, grasp=1), dict(approach=1), dict(grasp=1)], "max_rounds"),
    ([dict(approach=10), dict(approach=3)], "nothing new in a round"),        # nothing to what was short: a full phase is no progress
    ([dict(approach=10, grasp=10)], None),
])
def test_when_the_rounds_stop(tmp_path, paths, rounds, why):
    e = fill_experiment(tmp_path)
    st, s = turn_1(e)
    for got in rounds[:-1]:
        assert run_round(s, e, st, paths, **got)[1] is None
    out = run_round(s, e, st, paths, **rounds[-1])[1]
    short = {r["short"] for r in out["asked"] if r["got"] < r["asked"]}
    assert short == ({why} if why else set()) and out["rounds"] == len(rounds) == len(s["rounds"])


def test_without_fill_one_run_is_all_and_without_the_new_keys_the_outputs_are_as_before(tmp_path, paths, exp):
    st, s = turn_1(exp)
    params = P.step_params(st, 1, "dagger", exp, paths)
    assert not {"asked", "source", "round"} & set(params)
    write(paths.dagger(1) / "manifest.json", dict(episodes=[dict(passed=True)]))
    outputs, _ = P.collect("dagger", params | {"out": str(paths.dagger(1))})
    assert P.finish(s, exp, "dagger", params, outputs) == dict(episodes=1, errors={}) and "rounds" not in s


def test_without_fill_a_shortfall_is_reported_not_filled(paths, exp, monkeypatch, capsys):
    """Asked / got per source and phase, in the outputs, summary.json and status; got: passed and recorded, what the recipe can take."""
    e = experiment(recovery=exp.recovery.model_copy(update={"quota": "recipe"}))
    st = P.new_state(e, SPEC)
    st["turns"].append(P.new_turn(1))
    for step, out, phases in (("recover", paths.phases(1), ["approach"] * 10), ("dagger", paths.dagger(1), ["approach"] * 5)):
        episodes = [dict(passed=True, bag="b", recovery=dict(phase=p)) for p in phases]
        episodes += [dict(passed=True, bag=None, recovery=dict(phase="grasp")), dict(passed=False, bag="b", recovery=dict(phase="grasp"))]
        write(out / "manifest.json", dict(episodes=episodes))
        params = P.step_params(st, 1, step, e, paths)
        outputs = P.finish(st["turns"][1]["steps"][step], e, step, params, P.collect(step, params | {"out": str(out)})[0])
        st["turns"][1]["steps"][step].update(state="done", outputs=outputs)
        assert "rounds" not in st["turns"][1]["steps"][step]
    P.save(st, paths)
    recovery = json.loads((paths.exp / "summary.json").read_text())["turns"][1]["recovery"]
    assert recovery["recover"]["asked"] == [dict(source="recovery", phase="approach", asked=10, got=10, short=None),
                                            dict(source="recovery", phase="grasp", asked=10, got=0, short="not filled")]
    assert [(r["source"], r["phase"], r["asked"], r["got"], r["short"]) for r in recovery["dagger"]["asked"]] == [
        ("dagger", "approach", 5, 5, None), ("dagger", "grasp", 10, 0, "not filled"), ("dagger", "open", 15, 0, "not filled")]
    monkeypatch.setattr(cli, "REPO", paths.exp.parent.parent)
    monkeypatch.setattr(cli, "exp_of", lambda arg: e.name)
    cli.status(e.name)
    out = capsys.readouterr().out
    assert "recovery approach: 10 of 10 asked\n      recovery grasp: 0 of 10 asked, short: not filled\n" in out
    assert "dagger open: 0 of 15 asked, short: not filled" in out


def test_extra_rounds_draw_scenes_no_set_has_seen(tmp_path, paths):
    """Fresh seeds: outside the held-out pools, the training splits and every other round, and other scenes than round 1's."""
    import dataclasses

    from datagen.core import registry
    from evaluation.core.spec import load as load_eval
    from recovery.core import live
    from recovery.core.spec import load as load_recovery
    e = fill_experiment(tmp_path)
    taken = [r for p in [*(s.get("pool") for s in bind.load(e.eval.spec)["sets"].values()),
                         *(s["pool"] for s in bind.load(e.datagen)["splits"].values())] if p for r in p.values()]
    assert [500, 529] in taken and [0, 29] in taken and [700, 709] in taken

    def write(path, doc):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(doc, sort_keys=False))
        return path

    def scenes(spec):
        s = spec.sets["scenes"]
        split = dataclasses.replace(bind_split, pool=s.pool, sampler=s.sampler)
        return [c.values for c in registry.create("sampler", s.sampler.strategy).sample(
            split, spec.train.dims(), s.pool.seeds()[:5], spec.train.seed)]

    write(paths.datagen_spec, bind.datagen(e, paths))
    first = load_eval(write(paths.eval_spec(0), bind.evaluate(e, paths, 0)), REPO)
    bind_split = dataclasses.replace(first.train.splits[0], name="scenes", min_distance=None)
    drawn, seeds = [scenes(first)], set()
    for r in (2, 3, 4):
        doc = bind.dagger_eval(e, paths, 1, r)
        assert doc == bind.dagger_eval(e, paths, 1, r)                              # a resume gets the same seeds
        assert {n: s for n, s in doc["sets"].items() if n != "scenes"} == {
            n: s for n, s in bind.evaluate(e, paths, 0)["sets"].items() if n != "scenes"}
        spec = load_eval(write(paths.dagger_eval_spec(1, r), doc), REPO)
        mine = set(spec.sets["scenes"].pool.seeds())
        assert len(mine) == 30 and not mine & seeds and not any(lo <= x <= hi for x in mine for lo, hi in taken)
        seeds |= mine
        dg = load_recovery(write(paths.turn(1) / "specs" / f"r{r}.yaml", bind.dagger(e, paths, 1, r, {"grasp": 1})))
        assert list(live.live_eval_spec(dg, spec, paths.dagger(1, r)).sets) == ["scenes"]        # the leakage guard passes
        drawn.append(scenes(spec))
    assert all(a != b for i, a in enumerate(drawn) for b in drawn[i + 1:])
