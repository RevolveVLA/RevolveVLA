"""A stand-in for ./revolve in the manager integration tests (cli.start(entrypoint=)): the component commands the loop runs (datagen, recover,
recipe, dataset convert, train, evaluate), each faking its work: PROGRESS lines, then the files the manager reads, in the components'
formats (manifest.json, datasets/train/meta/revolve_dataset.json, selection.json, train.json + config.json, summary.json). The manager,
manager.steps, the wrapper and its status files, stall kill, retry, stop and resume are real.

$REVOLVE_STUB=<script.json>:
  duration_s          seconds of PROGRESS lines per command (default 0.5); "durations": {"t1/train": 8}
  fail                {"t1/train": 1}: the first N attempts exit 1
  hang                {"t0/train": 1}: the first N attempts print once, then hang (until the manager cancels them)
  passed              {"<turn>": n}: first-try passes of the held-out evaluation's 10 rollouts (default 0)
  leak                {"<turn>": true}: that turn's selection holds an item of a held-out scene
  rates               {phase: n}: each DAgger run records min(n, the spec's live.quota) passed episodes of the phase, and the
                      recipe command runs the real recipe on the DAgger source
Every call is appended to runs/<exp>/stub_calls.jsonl (step, turn, attempt).
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

import yaml

from revolve_common import job as J

REPO = Path(__file__).resolve().parents[2]
ROLLOUTS = 10


def flags(args):
    """{--flag: [values]} of a command line's options."""
    out = {}
    for i, a in enumerate(args):
        if a.startswith("--"):
            out.setdefault(a, []).append(args[i + 1] if i + 1 < len(args) and not args[i + 1].startswith("--") else True)
    return out


def ticks(seconds, train=False):
    n = max(1, int(seconds / 0.25))
    for i in range(n):
        print("PROGRESS " + json.dumps(dict(step=(i + 1) * 10, total_steps=n * 10, loss=round(1.0 / (i + 1), 4))
                                       if train else dict(tick=i + 1, of=n)), flush=True)
        time.sleep(0.25)


def spec_out(spec):
    return REPO / yaml.safe_load(Path(spec).read_text())["out"]


def dataset_summary(d, episodes):
    J.write_json(Path(d) / "meta" / "revolve_dataset.json", dict(episodes=episodes, frames=100 * episodes))


def call(step, out, part, work, train=False):
    """One command of a step: logged, scripted (hang, fail), its progress, then `work()` writes its files."""
    script = json.loads(Path(os.environ["REVOLVE_STUB"]).read_text())
    exp, turn = re.search(r"runs/([^/]+)/", str(out))[1], int((re.search(r"turn_(\d+)", str(out)) or [0, 0])[1])
    log, key = REPO / "runs" / exp / "stub_calls.jsonl", f"t{turn}/{step}"
    before = [c for c in map(json.loads, log.read_text().splitlines()) if (c["turn"], c["step"], c["part"]) == (turn, step, part)] \
        if log.is_file() else []
    with open(log, "a") as f:
        f.write(json.dumps(dict(step=step, turn=turn, part=part, attempt=len(before), t=time.time())) + "\n")
    if len(before) < script.get("hang", {}).get(key, 0):
        print("stub: hanging", flush=True)
        time.sleep(3600)
    ticks(script.get("durations", {}).get(key, script.get("duration_s", 0.5)), train=train)
    if len(before) < script.get("fail", {}).get(key, 0):
        print("stub: scripted failure", flush=True)
        return 1
    work(script, turn)
    return 0


def datagen(args):
    out = spec_out(args[0])

    def work(script, turn):
        J.write_json(out / "manifest.json", dict(episodes=[dict(seed=s, passed=True) for s in range(4)] + [dict(seed=9, passed=False)]))
        dataset_summary(out / "datasets" / "train", 4)
    return call("datagen", out, "all", work)


def takeovers(spec, out, rates):
    """A live run's manifest and episode files: per phase min(rate, quota) passed takeovers, on the scenes of the eval spec's sampled set."""
    doc = yaml.safe_load(Path(spec).read_text())
    seed = yaml.safe_load((REPO / doc["from"]["eval"]).read_text())["sets"]["scenes"]["pool"]["initial"][0]
    episodes = []
    for phase, rate in rates.items():
        for _ in range(min(rate, doc["live"]["quota"].get(phase, 0))):
            scene = out / "live" / "scenes" / f"scene_{seed + len(episodes)}"
            (scene / "episode_0_bag").mkdir(parents=True, exist_ok=True)
            J.write_json(scene / "episode_0.json", dict(passed=True, duration_s=10.0))
            episodes.append(dict(episode=0, passed=True, result=str(scene.relative_to(out) / "episode_0.json"),
                                 bag=str(scene.relative_to(out) / "episode_0_bag"),
                                 recovery=dict(kind="dagger", phase=phase, segment=[2.0, 8.0], from_rollout=dict(
                                     scene=str((scene / "scene.yaml").relative_to(REPO)), set="scenes"))))
    J.write_json(out / "manifest.json", dict(episodes=episodes))


def recover(args):
    spec, stage = args[0], args[1]
    if stage == "collect":
        return 0
    out = spec_out(spec)

    def work(script, turn):
        if stage == "live" and "rates" in script:
            return takeovers(spec, out, script["rates"])
        J.write_json(out / "manifest.json", dict(episodes=[dict(passed=True), dict(passed=True), dict(passed=False)]))
    part = out.name if out.name.startswith("recovery_dagger_r") else stage      # each round is a run of its own
    return call("recover" if stage == "run" else "dagger", out, part, work)


def dagger_selection(spec):
    """The real recipe on the bound spec's DAgger source (the stub's other runs hold no episodes)."""
    sys.path[:0] = [str(REPO / "components" / c / "src") for c in ("recipe", "datagen")]
    from recipe import cli
    doc = yaml.safe_load(Path(spec).read_text())
    only = Path(spec).with_name("recipe_dagger.yaml")
    only.write_text(yaml.safe_dump({**doc, "sources": {"dagger": doc["sources"]["dagger"]},
                                    "take": {"dagger": doc["take"]["dagger"]}, "exclude": []}))
    if cli.main([str(only), "materialise"], root=REPO):
        raise SystemExit("stub: the recipe failed")


def recipe(args):
    out = spec_out(args[0])

    def work(script, k):
        if "rates" in script:
            return dagger_selection(args[0])
        item = lambda d: dict(kind="phase", episode_dir=str(d), result=str(d / "episode_0.json"), bag=str(d / "bag"),   # noqa: E731
                              scene=str(d / "scene.yaml"), config_seed=int(d.name[6:]), passed=True, segment=None)
        run = out.parents[1]
        heldout = run / f"turn_{k - 1}" / "eval" / "heldout" / "scene_500"
        mined = run / f"turn_{k - 1}" / "eval" / "train" / "scene_3"
        J.write_json(out / "selection.json", dict(counts=[], splits=dict(
            train=[item(mined), *([item(heldout)] if script.get("leak", {}).get(str(k)) else [])], val=[item(mined)])))
    return call("recipe", out, "materialise", work)


def dataset(args):
    f = flags(args)                                           # convert --selection S --split train|val --turn K --out D
    split, out = f["--split"][0], Path(f["--out"][0])
    return call("dataset", out, split, lambda script, turn: dataset_summary(out, 3 if split == "train" else 1))


def train(args):
    f = flags(args)
    out = Path(f["--out"][0])

    def work(script, turn):
        J.write_json(out / "config.json", dict(type="stub"))
        J.write_json(out / "train.json", dict(steps=int(f["--steps"][0]), mode=f["--mode"][0], dataset=args[0],
                                             prev=f.get("--prev", [None])[0], val_dataset=f.get("--val-dataset", [None])[0],
                                             losses=[[10, 1.0], [20, 0.5]]))
    return call("train", out, "train", work, train=True)


def evaluate(args):
    spec, stage, sets = args[0], args[1], flags(args)["--set"]
    out = spec_out(spec)
    if stage == "sample":
        return 0

    def work(script, turn):
        f = out / "summary.json"
        doc = json.loads(f.read_text()) if f.is_file() else dict(checkpoint=dict(id="stub"), sets={})
        passed = script.get("passed", {}).get(str(turn), 0) if "heldout" in sets else 5
        for n in sets:
            doc["sets"][n] = dict(rollouts=ROLLOUTS, first_try_passed=passed, first_try_pass_rate=passed / ROLLOUTS,
                                  passed_with_retries=passed, pass_rate_with_retries=passed / ROLLOUTS, stack_errors=0, complete=True)
        J.write_json(f, doc)
    return call("eval_heldout" if "heldout" in sets else "eval_mined", out, stage, work)


COMMANDS = {"datagen": datagen, "recover": recover, "recipe": recipe, "train": train, "evaluate": evaluate,
            "dataset": lambda args: dataset(args[1:])}               # dataset: `convert ...`


if __name__ == "__main__":
    sys.exit(COMMANDS[sys.argv[1]](sys.argv[2:]))
