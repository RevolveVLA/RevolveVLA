"""The datagen output against DATAGEN-v2.md: `manifest.json` (8.4: schema, every path exists, `passed` as in the result file,
the scene instances validate) and the episode bags (7.2 frozen topics, the robot's Rosetta contract topics, 7.4 the 30 Hz
action series, JPEG cameras at ~30 Hz, `/tf_static`). Pure python except `read_bag` (rosbag2_py: the simulator image), so
`check_manifest` and `check_bag` run on the host and the bag part runs in a client container:

    python3 -m datagen.contract --out <datagen out> --record images|no-images     (prints one RESULT json line)

The action and the topics a bag must carry come from the robot's contract (`specs/robots/<r>/contract.yaml`), the file the
dataset component decodes the bag with: a bag it would refuse for a missing or empty contract topic (a FollowJointTrajectory
goal leaves no `joint_trajectory`) fails here too. Actions are decoded as the dataset does: `align: hold` on the bag's
receive time, each value the last message at or before the tick, at any age. rc 1 on a problem."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ACTION_HZ = 30.0
CAMERA_HZ = (25.0, 35.0)                    # "~30 Hz"
ON_DEMAND = ("/sensor/contact/",)           # messages only while in contact; the action topics are not on demand
KEEP_IMAGES = 5                             # messages kept per camera topic (the format check)
EPISODE_KEYS = {"seed", "scene", "robot", "task", "episode", "result", "bag", "passed", "datagen"}
REPO = Path(__file__).resolve().parents[4]


def load_contract(repo: Path, robot: str) -> dict:
    return yaml.safe_load((Path(repo) / "specs" / "robots" / robot / "contract.yaml").read_text())


def channels(contract: dict, section: str | None = None) -> list[dict]:
    """The `channel` mappings of a Rosetta contract in file order (`section`: only that top-level section, e.g. `actions`).
    Anchor definitions (`x-...`) are skipped: their contents are used where they are merged in."""
    out = []

    def walk(v):
        if isinstance(v, dict):
            if isinstance(v.get("channel"), dict) and isinstance(v["channel"].get("topic"), str):
                out.append({"select": v.get("select") or [], **v["channel"]})
            for x in v.values():
                walk(x)
        elif isinstance(v, list):
            for x in v:
                walk(x)
    for k, v in contract.items():
        if not k.startswith("x-") and section in (None, k):
            walk(v)
    return out


def contract_topics(contract: dict) -> list[str]:
    """Every topic the contract names, once, in file order: what the dataset requires (with messages) of a bag."""
    return list(dict.fromkeys(c["topic"] for c in channels(contract)))


def value(msg, select: str) -> float:
    """One selected value of an action message: `position.<joint>` of a JointTrajectory's first point, else a dotted field
    path (`twist.linear.x`)."""
    if select.startswith("position."):
        return msg.points[0].positions[list(msg.joint_names).index(select[len("position."):])]
    for part in select.split("."):
        msg = getattr(msg, part)
    return msg


def action_series(actions: list[dict], times: dict, msgs: dict, t0: float, t1: float):
    """The 30 Hz action on [t0, t1): per contract action channel the selected values of the last message received at or
    before each tick (zeros before the first) -> (grid, {topic: array}). `times`: receive time [s] of each message."""
    grid = np.arange(t0, t1, 1.0 / ACTION_HZ)
    out = {}
    for ch in actions:
        ts = np.asarray(times[ch["topic"]])
        v = np.array([[value(m, s) for s in ch["select"]] for m in msgs[ch["topic"]]], dtype=float).reshape(len(ts), -1)
        i = np.searchsorted(ts, grid, side="right") - 1
        out[ch["topic"]] = np.where((i >= 0)[:, None], v[np.clip(i, 0, None)], 0.0)
    return grid, out


def check_manifest(out: Path, instances: bool = True) -> list[str]:
    """Problems of `<out>/manifest.json` (empty = valid): the 8.4 schema, counts, every path exists, `passed` is the result
    file's, a bag path is a directory; instances (`instances`): every scene.yaml loads as a scene instance."""
    out, bad = Path(out), []
    try:
        m = json.loads((out / "manifest.json").read_text())
    except (OSError, json.JSONDecodeError) as e:
        return [f"manifest.json: {e}"]
    bad += [f"manifest.{k} missing" for k in ("task", "robot", "created", "episodes", "counts") if k not in m]
    eps = m.get("episodes", [])
    for e in eps:
        tag = f"episode (seed {e.get('seed')}, n {e.get('episode')})"
        bad += [f"{tag}: {k} missing" for k in sorted(EPISODE_KEYS - set(e))]
        if EPISODE_KEYS - set(e):
            continue
        bad += [f"{tag}: {k} {e[k]!r} != {m[k]!r}" for k in ("task", "robot") if e[k] != m.get(k)]
        bad += [f"{tag}: datagen.{k} missing" for k in ("expert", "attempt", "wall_s") if k not in e["datagen"]]
        for k in ("scene", "result"):
            if not (out / e[k]).is_file():
                bad.append(f"{tag}: {k} {e[k]} does not exist")
        if e["bag"] is not None and not (out / e["bag"] / "metadata.yaml").is_file():
            bad.append(f"{tag}: bag {e['bag']} is not a bag directory")
        if (out / e["result"]).is_file():
            closed = e["bag"] is not None and (out / e["bag"] / "metadata.yaml").is_file()
            if (json.loads((out / e["result"]).read_text()).get("passed") is True and closed) != e["passed"]:
                bad.append(f"{tag}: passed differs from {e['result']} (and its bag being closed)")
    counts = m.get("counts", {})
    want = {"scenes": len({e.get("seed") for e in eps}), "attempted": len(eps), "passed": sum(bool(e.get("passed")) for e in eps)}
    bad += [f"counts.{k} {counts.get(k)} != {v}" for k, v in want.items() if counts.get(k) != v]
    if instances:
        from revolve_common import specs
        for scene in sorted({e["scene"] for e in eps if "scene" in e and (out / e["scene"]).is_file()}):
            try:
                specs.load(out / scene, assets=False)
            except specs.SpecError as err:
                bad.append(f"instance {scene}: {err}")
    return bad


def coverage(times: dict, need: list[str], episode_s: float | None) -> dict:
    """Per topic: how many messages the bag holds and what span they cover, against the episode's own duration.

    rosbag2 writes `metadata.yaml` last, so a closed bag proves the writer exited cleanly. It does not prove the
    recorder ran for the whole episode: a subscriber that started late, dropped, or was starved leaves a cleanly closed
    bag with a hole in it. Every rate in `check_bag` is taken over a topic's own first-to-last span, so none of them can
    see that hole. This records the absolute coverage instead, so a short recording can be told apart from a real
    failure afterwards. Reported, never judged: a tolerance has to be measured before it may refuse an episode.
    `fraction` is the covered span over the episode's duration, None when that duration is unknown."""
    out = {}
    for topic in need:
        ts = times.get(topic) or []
        span = round(ts[-1] - ts[0], 3) if len(ts) > 1 else 0.0
        out[topic] = {"n": len(ts), "span_s": span,
                      "fraction": round(span / episode_s, 3) if episode_s and episode_s > 0 else None}
    return out


def check_bag(types: dict, times: dict, msgs: dict, expected: list[str], images: bool, robot_contract: dict,
              episode_s: float | None = None) -> tuple[list[str], dict]:
    """Problems of one episode bag + a report. `types` {topic: type}, `times` {topic: [receive time s]} (every topic), `msgs`
    {topic: [message]} (the contract's action topics in full; the first KEEP_IMAGES of each camera); `expected` = the frozen
    topics of the scene and robot; `robot_contract` = the robot's parsed contract.yaml. Every frozen and every contract topic
    must be in the bag with messages (only contacts may be absent); `/tf_static` always; cameras (`images`) JPEG at ~30 Hz;
    the action topics streamed at >= 30 Hz with finite values, from which a 30 Hz action series is extracted."""
    on_demand = lambda t: any(k in t for k in ON_DEMAND)                                    # noqa: E731
    need = list(dict.fromkeys([*expected, *contract_topics(robot_contract)]))
    bad = [f"topic {t} missing" for t in need if t not in types and not on_demand(t)]
    bad += [f"topic {t} has no messages" for t in need if t in types and not times[t] and not on_demand(t)]
    if "/tf_static" not in types:
        bad.append("topic /tf_static missing")
    report = {"topics": len(types), "extra": sorted(set(types) - set(need)),
              "coverage": coverage(times, need, episode_s)}
    cams = [t for t in expected if t.endswith("/image/compressed")] if images else []
    rates = {}
    for t in cams:
        ts = times.get(t, [])
        rates[t] = round((len(ts) - 1) / (ts[-1] - ts[0]), 2) if len(ts) > 1 and ts[-1] > ts[0] else 0.0
        if not CAMERA_HZ[0] <= rates[t] <= CAMERA_HZ[1]:
            bad.append(f"camera {t} runs at {rates[t]} Hz")
        if not msgs.get(t) or not all("jpeg" in m.format for m in msgs[t]):
            bad.append(f"camera {t} is not JPEG")
    report["camera_hz"] = rates
    actions = channels(robot_contract, "actions")
    if not actions:
        return bad + ["the robot's contract has no action channels"], report
    if not all(times.get(c["topic"]) for c in actions):
        return bad + ["no action to extract (an action topic has no messages)"], report
    hz = {c["topic"]: (len(times[c["topic"]]) - 1) / max(times[c["topic"]][-1] - times[c["topic"]][0], 1e-9) for c in actions}
    bad += [f"action {t} streamed at {h:.1f} Hz, want >= {ACTION_HZ:.0f}" for t, h in hz.items() if h < ACTION_HZ - 0.5]
    t0, t1 = min(times[c["topic"]][0] for c in actions), max(times[c["topic"]][-1] for c in actions)
    try:
        grid, series = action_series(actions, times, msgs, t0, t1)
    except (ValueError, AttributeError, IndexError) as e:
        return bad + [f"the action messages do not match the contract's select ({type(e).__name__}: {e})"], report
    report["action"] = {"n": len(grid), "duration_s": round(t1 - t0, 3), "topic_hz": {t: round(h, 1) for t, h in hz.items()},
                        "dims": {t: list(v.shape) for t, v in series.items()}}
    if len(grid) == 0:
        bad.append(f"the action spans {t1 - t0:.3f} s: no action series")
    if not all(np.isfinite(v).all() for v in series.values()):
        bad.append("action series has non-finite values")
    return bad, report


def read_bag(path, decode: list[str]):
    """-> ({topic: type}, {topic: [stamp s]}, {topic: [message]} for `decode`; cameras keep the first KEEP_IMAGES). Needs
    rosbag2_py (the simulator image)."""
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=str(path), storage_id="mcap"), rosbag2_py.ConverterOptions("", ""))
    types = {t.name: t.type for t in r.get_all_topics_and_types()}
    times, msgs = {t: [] for t in types}, {t: [] for t in decode}
    while r.has_next():
        topic, data, t = r.read_next()
        times[topic].append(t * 1e-9)
        if topic in msgs and not (topic.endswith("/image/compressed") and len(msgs[topic]) >= KEEP_IMAGES):
            msgs[topic].append(deserialize_message(data, get_message(types[topic])))
    return types, times, msgs


def frozen_topics(repo: Path, scene: Path, robot: str, images: bool) -> list[str]:
    """config/record.yaml filled in for the scene instance and robot (the simulator's own function, in the simulator image)."""
    sys.path.append(str(Path(repo) / "components/simulator/ros/revolve_sim/test"))
    from check_contract import frozen_topics as frozen
    return frozen(repo, str(scene), robot, images)


def check_bags(out: Path, record: str, repo: Path = REPO) -> tuple[list[str], dict]:
    """check_bag on every bag of `<out>/manifest.json` -> (problems, {bag: report})."""
    out, bad, reports = Path(out), [], {}
    manifest = json.loads((out / "manifest.json").read_text())
    robot_contract = load_contract(repo, manifest["robot"])
    decode = [c["topic"] for c in channels(robot_contract, "actions")]
    for e in manifest["episodes"]:
        if e["bag"] is None:
            continue
        expected = frozen_topics(repo, (out / e["scene"]).resolve(), manifest["robot"], record == "images")
        cams = [t for t in expected if t.endswith("/image/compressed")]
        result = out / e["result"]
        episode_s = json.loads(result.read_text()).get("duration_s") if result.is_file() else None
        problems, reports[e["bag"]] = check_bag(*read_bag(out / e["bag"], decode + cams), expected, record == "images",
                                                robot_contract, episode_s)
        bad += [f"{e['bag']}: {p}" for p in problems]
    return bad, reports


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="datagen.contract", description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--record", choices=("images", "no-images"), default="images")
    ap.add_argument("--repo", default=str(REPO))
    a = ap.parse_args(argv)
    problems, reports = check_bags(Path(a.out), a.record, Path(a.repo))
    print("RESULT " + json.dumps({"problems": problems, "bags": reports}), flush=True)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
