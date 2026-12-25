"""`convert --selection` (a recipe's selection.json, components/recipe): manifest.read_selection, labels.of_item, the CLI's
refusals and launch's mounts. The items are the producer's episodes, listed the way the recipe's `selection` output writes them."""
import json
from pathlib import Path

import pytest
import yaml

from conftest import cli_main, no_env_image
from dataset import cli
from dataset import labels as L
from dataset import manifest as M


def item(entry, root, kind="datagen", **over):
    """The selection item of a producer's entry (absolute paths, as the recipe writes them)."""
    run = Path(root) / Path(entry["result"]).parent
    d = {"kind": kind, "source": kind, "phase": None, "scene": str(Path(root) / entry["scene"]), "config_seed": entry["seed"],
         "episode_dir": str(run), "result": str(Path(root) / entry["result"]), "bag": str(Path(root) / entry["bag"]),
         "segment": None, "passed": entry["passed"], "task": entry["task"], "robot": entry["robot"], "duration_s": 20.0,
         "labels": {"episode": entry["episode"], **entry.get("datagen", {})}}
    d.update(over)
    return d


def selection(path, **splits):
    path.write_text(json.dumps({"recipe": {"hash": "x"}, "splits": splits}))
    return path


@pytest.fixture
def made(producer, tmp_path):
    p = producer()
    es = [p.episode(seed=s) for s in (1, 2, 3)]
    return p, es, tmp_path / "selection.json"


def test_items_of_a_split_in_order(made):
    p, es, sel = made
    selection(sel, train=[item(es[0], p.root), item(es[1], p.root)], val=[item(es[2], p.root)])
    plan = M.read_selection(str(sel), "train", 3)
    assert plan.problems == [] and plan.task == "open_fridge_door" and plan.robot == "mobile_panda"
    assert [e.bag for e in plan.episodes] == [p.root / es[0]["bag"], p.root / es[1]["bag"]]
    assert plan.episodes[0].labels == dict(source="demo", seed=1, split="train", scene=str(p.root / es[0]["scene"]), episode=0,
                                           expert="fake_expert_v1", attempt=0, turn=3, manifest=str(sel))
    assert [e.labels["split"] for e in M.read_selection(str(sel)).episodes] == ["train", "train", "val"]


def test_kinds_label_their_source(made):
    p, es, sel = made
    items = [item(es[0], p.root, "rollout", task=None, robot=None, labels={"set": "train"}),
             item(es[1], p.root, "phase", labels={}), item(es[2], p.root, "dagger", labels={})]
    selection(sel, train=items)
    plan = M.read_selection(str(sel))
    assert plan.problems == [] and plan.task == "open_fridge_door"
    assert [(e.labels["source"], e.labels["expert"], e.labels["attempt"]) for e in plan.episodes] == [
        ("rollout", "", -1), ("recovery", "", -1), ("recovery", "", -1)]


def test_the_episode_label_is_the_items_own_else_the_result_files(made):
    p, es, sel = made
    base = dict(kind="rollout", config_seed=1, scene="s", result="/r/episode_7.json")
    assert L.of_item(dict(base, labels={"episode": 2}), "train", 0, "sel")["episode"] == 2
    assert L.of_item(dict(base, labels={}), "train", 0, "sel")["episode"] == 7
    rec = L.of_item(dict(base, kind="phase", labels={"episode": 2, "expert": "moveit", "attempt": 1}), "val", 0, "sel")
    assert (rec["source"], rec["expert"], rec["attempt"], rec["split"]) == ("recovery", "moveit", 1, "val")
    none = L.of_item(dict(base, kind="dagger", labels={"episode": None, "expert": None, "attempt": None}), "val", 0, "sel")
    assert (none["episode"], none["expert"], none["attempt"]) == (7, "", -1)


def test_not_passed_items_are_refused(made):
    p, es, sel = made
    selection(sel, train=[item(es[0], p.root, passed=False), item(es[1], p.root)])
    problems = M.read_selection(str(sel)).problems
    assert len(problems) == 1 and f"{sel} train[0]" in problems[0] and "only passed episodes" in problems[0]


@pytest.mark.parametrize("over, needle", [
    ({"segment": [2.0, 1.0]}, "labels: segment: [2.0, 1.0] is not [t0, t1]"),
    ({"segment": [1.0, 1.0]}, "is not [t0, t1]"),
    ({"segment": [-0.5, 1.0]}, "is not [t0, t1]"),
    ({"segment": [1.0]}, "is not [t0, t1]"),
    ({"segment": [1.0, float("nan")]}, "is not [t0, t1]"),
    ({"segment": [True, 2.0]}, "is not [t0, t1]"),
    ({"segment": "interventions"}, "is not [t0, t1]"),
    ({"kind": "mystery"}, "unknown item kind"),
    ({"config_seed": None}, "seed: None is not a int"),
    ({"bag": None}, "no `bag` or `result` path"),
    ({"robot": "mobile_so101"}, "robot 'mobile_so101'"),
])
def test_unusable_items_are_problems(made, over, needle):
    p, es, sel = made
    selection(sel, train=[item(es[0], p.root), item(es[1], p.root, **over)])
    problems = M.read_selection(str(sel)).problems
    assert len(problems) == 1 and f"{sel} train[1]" in problems[0] and needle in problems[0], problems


def test_unreadable_or_empty_selection(made):
    p, es, sel = made
    assert "unreadable selection" in M.read_selection(str(sel)).problems[0]
    sel.write_text("[]")
    assert "not a selection" in M.read_selection(str(sel)).problems[0]
    selection(sel, train=[item(es[0], p.root)], val=[])
    assert "no split 'test'" in M.read_selection(str(sel), "test").problems[0]
    assert "no passed items" in M.read_selection(str(sel), "val").problems[0]


def test_cli_converts_nothing_it_refuses(made, capsys, tmp_path):
    p, es, sel = made
    selection(sel, train=[item(es[0], p.root, passed=False)])
    out = tmp_path / "ds"
    rc, text = cli_main(capsys, ["convert", "--selection", sel, "--turn", 1, "--out", out])
    assert rc == 1 and "only passed episodes" in text and not out.exists()


def test_two_spans_of_one_episode_are_two_clips(made):
    p, es, sel = made
    selection(sel, train=[item(es[0], p.root, "dagger", segment=[2.0, 5.5]), item(es[0], p.root, "dagger", segment=[8, 12]),
                          item(es[1], p.root)])
    plan = M.read_selection(str(sel))
    assert plan.problems == [] and [e.segment for e in plan.episodes] == [(2.0, 5.5), (8.0, 12.0), None]
    assert plan.episodes[0].bag == plan.episodes[1].bag
    assert [(e.labels.get("segment_start"), e.labels.get("segment_end")) for e in plan.episodes] == [
        (2.0, 5.5), (8.0, 12.0), (None, None)]
    assert "segment_start" not in plan.episodes[2].labels


def check(sel):
    plan = M.read_selection(str(sel))
    return plan, M.check_inputs(plan.episodes, [], plan.task, plan.robot)


def test_a_clip_counts_from_the_results_start(made):
    p, es, sel = made
    es = [p.episode(seed=4, duration_s=27.915, result_extra={"sim_time_start": 2.555})]
    selection(sel, train=[item(es[0], p.root, "dagger", segment=[2.248, 27.915])])
    plan, problems = check(sel)
    (e,) = plan.episodes
    assert problems == [] and e.start_s == 2.555 and e.duration_s == 27.915 and e.seconds == pytest.approx(25.667)


@pytest.mark.parametrize("extra, segment, needle", [
    ({}, [1.0, 2.0], "no sim_time_start"),
    ({"sim_time_start": None}, [1.0, 2.0], "no sim_time_start"),
    ({"sim_time_start": 3.9}, [1.0, 20.1], "ends after the episode"),
])
def test_an_unusable_clip_is_refused(made, extra, segment, needle):
    p, es, sel = made
    e = p.episode(seed=4, duration_s=20.0, result_extra=extra)
    selection(sel, train=[item(e, p.root, "dagger", segment=segment)])
    _, problems = check(sel)
    assert len(problems) == 1 and f"{sel} train[0]" in problems[0] and needle in problems[0], problems


def test_a_whole_item_needs_no_start(made):
    p, es, sel = made
    selection(sel, train=[item(es[0], p.root)])
    plan, problems = check(sel)
    assert problems == [] and plan.episodes[0].seconds == plan.episodes[0].duration_s


def test_a_source_is_a_manifest_or_a_selection(made, capsys):
    p, es, sel = made
    for extra in ([], ["--manifest", "m.json", "--selection", str(sel)]):
        with pytest.raises(SystemExit) as e:
            cli.parser().parse_args(["convert", *extra, "--turn", "0", "--out", "d"])
        assert e.value.code == 2
    a = cli.parser().parse_args(["convert", "--selection", str(sel), "--split", "val", "--turn", "2", "--out", "d"])
    assert (a.selection, a.manifest, a.split, a.turn) == (str(sel), None, "val", 2)


@pytest.mark.skipif(not no_env_image(), reason="REVOLVE_DATASET_IMAGE set")
def test_launch_mounts_the_selection_and_its_bags(launch, made, tmp_path, monkeypatch):
    p, es, sel = made
    selection(sel, train=[item(es[0], p.root)])
    inst = tmp_path / "install"
    inst.mkdir()
    (inst / "BUILD_OK").write_text("deadbeef lyrical patches:none\n")
    monkeypatch.setattr(launch, "INSTALL", inst)
    out = tmp_path / "outs" / "ds"
    opts, entry = launch.docker_cmd(["convert", "--selection", str(sel), "--split", "train", "--turn", "1", "--out", str(out)])
    assert f"--selection={sel}" in entry and "--split=train" in entry
    mounted = [opts[i + 1].split(":")[0] for i, a in enumerate(opts) if a == "-v"]
    # the selection's file alone: its directory holds the writable out's parent
    assert str(sel.resolve()) in mounted and str((p.root / es[0]["bag"]).resolve()) in mounted


def test_a_selection_the_recipe_wrote_is_read(tmp_path, monkeypatch):
    """`recipe materialise` on its fixture runs (a datagen run, an evaluation run, a recovery run) -> selection.json -> read_selection."""
    import shutil
    recipe_comp = Path(__file__).resolve().parents[2] / "recipe"
    monkeypatch.syspath_prepend(str(recipe_comp / "src"))
    monkeypatch.syspath_prepend(str(recipe_comp.parent / "datagen" / "src"))
    from recipe import cli as recipe_cli
    root = tmp_path / "root"
    shutil.copytree(recipe_comp / "tests" / "data", root)
    sources = {"base": {"plugin": "datagen", "manifest": "datagen/manifest.json"}, "rollouts": {"plugin": "rollouts", "run": "eval"},
               "recovery": {"plugin": "recovery", "run": "recovery", "kind": "phase"},
               "dagger": {"plugin": "recovery", "run": "recovery", "kind": "dagger", "segment": "interventions"}}
    recipe = dict(seed=0, sources=sources, take={"base": "all", "rollouts": 2, "recovery": {"approach": 2, "grasp": 1},
                                                 "dagger": {"grasp": 1, "open": 1}},
                  splits={"train": 0.5, "val": 0.5}, exclude=["eval/heldout"], out="out")
    manifest = root / "recovery" / "manifest.json"
    doc = json.loads(manifest.read_text())
    for entry in doc["episodes"]:
        if entry["recovery"]["kind"] == "dagger":
            entry["datagen"]["expert"] = None                    # recovery writes f.get("expert")
    manifest.write_text(json.dumps(doc))
    (root / "recipe.yaml").write_text(yaml.safe_dump(recipe))
    assert recipe_cli.main([str(root / "recipe.yaml"), "materialise"], root=root) == 0
    sel = root / "out" / "selection.json"
    chosen = {k: len(v) for k, v in json.loads(sel.read_text())["splits"].items()}
    assert sum(chosen.values()) > 4 and all(chosen.values())
    plan = M.read_selection(str(sel), turn=2)
    assert plan.problems == [] and (plan.task, plan.robot) == ("open_fridge_door", "mobile_panda")
    assert len(plan.episodes) == sum(chosen.values())
    assert {e.labels["source"] for e in plan.episodes} == {"demo", "rollout", "recovery"}
    assert {k: sum(e.labels["split"] == k for e in plan.episodes) for k in chosen} == chosen
    assert all(e.labels["turn"] == 2 and e.labels["manifest"] == str(sel) for e in plan.episodes)
    assert {e.labels["expert"] for e in plan.episodes if e.labels["source"] == "recovery"} == {"moveit", ""}    # phase, dagger
    assert all(e.bag.is_dir() and e.result.is_file() for e in plan.episodes)
    assert sorted(e.segment for e in plan.episodes if e.segment) == [(8.0, 30.0), (12.0, 40.0)]     # the expert's spans
