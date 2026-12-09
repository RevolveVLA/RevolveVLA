"""Stub components for the manager integration tests: steps.py runs this instead of the step's commands when
REVOLVE_STUB=<script.json> is set. The manager, the step processes, the wrapper, polling, stall kill, retry and resume are real;
only the work is faked: progress lines, then the files the manager reads in the components' formats (manifest.json,
datasets/train/meta/revolve_dataset.json, selection.json, train.json + config.json, summary.json).

script.json:
  duration_s          seconds of PROGRESS lines per step (default 0.5); "durations": {"t1/train": 8}
  fail                {"t1/train": 1}: the first N attempts exit 1
  hang                {"t0/dataset": 1}: the first N attempts print once, then hang (until the manager cancels them)
  passed              {"<turn>": n}: first-try passes of the held-out evaluation's 10 rollouts (default 0)
  leak                {"<turn>": true}: that turn's selection holds an item of a held-out scene
Every call is appended to <exp dir>/stub_calls.jsonl (step, turn, attempt).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

from revolve_common import job as J

REPO = Path(__file__).resolve().parents[2]
ROLLOUTS = 10


def ticks(seconds, train=False):
    n = max(1, int(seconds / 0.25))
    for i in range(n):
        print("PROGRESS " + json.dumps(dict(step=(i + 1) * 10, total_steps=n * 10, loss=round(1.0 / (i + 1), 4))
                                       if train else dict(tick=i + 1, of=n)), flush=True)
        time.sleep(0.25)


def run(p, job_dir):
    script = json.loads(Path(os.environ["REVOLVE_STUB"]).read_text())
    key = f"t{p['turn']}/{p['step']}"
    exp_dir = REPO / "runs" / p["exp"]
    with open(exp_dir / "stub_calls.jsonl", "a") as f:
        f.write(json.dumps(dict(step=p["step"], turn=p["turn"], attempt=p["attempt"], t=time.time())) + "\n")
    if p["attempt"] < script.get("hang", {}).get(key, 0):
        print("stub: hanging", flush=True)
        time.sleep(3600)
    ticks(script.get("durations", {}).get(key, script.get("duration_s", 0.5)), train=p["step"] == "train")
    if p["attempt"] < script.get("fail", {}).get(key, 0):
        print("stub: scripted failure", flush=True)
        return 1
    globals()[p["step"].split("_")[0]](p, script)
    return 0


def dataset_summary(d, episodes):
    J.write_json(Path(d) / "meta" / "revolve_dataset.json", dict(episodes=episodes, frames=100 * episodes))


def datagen(p, script):
    out = Path(p["out"])
    J.write_json(out / "manifest.json", dict(episodes=[dict(seed=s, passed=True) for s in range(4)] + [dict(seed=9, passed=False)]))
    dataset_summary(out / "datasets" / "train", 4)


def recover(p, script):
    J.write_json(Path(p["out"]) / "manifest.json", dict(episodes=[dict(passed=True), dict(passed=True), dict(passed=False)]))


dagger = recover


def recipe(p, script):
    out, k = Path(p["out"]), p["turn"]
    item = lambda d: dict(kind="phase", episode_dir=str(d), result=str(d / "episode_0.json"), bag=str(d / "bag"),   # noqa: E731
                          scene=str(d / "scene.yaml"), config_seed=int(d.name[6:]), passed=True, segment=None)
    run = out.parents[1]
    heldout = run / f"turn_{k - 1}" / "eval" / "heldout" / "scene_500"
    mined = run / f"turn_{k - 1}" / "eval" / "train" / "scene_3"
    J.write_json(out / "selection.json", dict(counts=[], splits=dict(
        train=[item(mined), *([item(heldout)] if script.get("leak", {}).get(str(k)) else [])], val=[item(mined)])))


def dataset(p, script):
    for s, cmd in zip(p["splits"], p["commands"]):
        dataset_summary(cmd[cmd.index("--out") + 1], 3 if s == "train" else 1)


def train(p, script):
    c = p["commands"][0]
    flag = lambda f: c[c.index(f) + 1] if f in c else None             # noqa: E731
    out = Path(p["out"])
    J.write_json(out / "config.json", dict(type="stub"))
    J.write_json(out / "train.json", dict(steps=int(flag("--steps")), mode=flag("--mode"), dataset=c[3], prev=flag("--prev"),
                                         val_dataset=flag("--val-dataset"), losses=[[10, 1.0], [20, 0.5]]))


def eval(p, script):          # noqa: A001  (the step is eval_heldout / eval_mined)
    out = Path(p["out"])
    f = out / "summary.json"
    doc = json.loads(f.read_text()) if f.is_file() else dict(checkpoint=dict(id="stub"), sets={})
    passed = script.get("passed", {}).get(str(p["turn"]), 0) if p["step"] == "eval_heldout" else 5
    for n in p["sets"]:
        doc["sets"][n] = dict(rollouts=ROLLOUTS, first_try_passed=passed, first_try_pass_rate=passed / ROLLOUTS,
                              passed_with_retries=passed, pass_rate_with_retries=passed / ROLLOUTS, stack_errors=0, complete=True)
    J.write_json(f, doc)


if __name__ == "__main__":
    sys.exit("run through manager.steps")
