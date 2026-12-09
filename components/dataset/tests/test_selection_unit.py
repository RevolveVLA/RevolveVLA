"""`convert --selection` (a recipe's selection.json, components/recipe): manifest.read_selection, labels.of_item, the CLI's
refusals and launch's mounts. The items are the producer's episodes, listed the way the recipe's `selection` output writes them."""
import json
from pathlib import Path

import pytest

from conftest import cli_main, no_env_image
from dataset import cli, labels as L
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


def test_not_passed_items_are_left_out(made):
    p, es, sel = made
    selection(sel, train=[item(es[0], p.root, passed=False), item(es[1], p.root)])
    assert [e.labels["seed"] for e in M.read_selection(str(sel)).episodes] == [2]


@pytest.mark.parametrize("over, needle", [
    ({"segment": [1.0, 2.0]}, "a bag is converted whole"),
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
    selection(sel, train=[item(es[0], p.root, segment=[0.0, 1.0])])
    out = tmp_path / "ds"
    rc, text = cli_main(capsys, ["convert", "--selection", sel, "--turn", 1, "--out", out])
    assert rc == 1 and "a bag is converted whole" in text and not out.exists()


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
