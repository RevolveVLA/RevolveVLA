"""The episodes of one scene instance: the per-scene log `<scene dir>/datagen.json` and the loop that fills it.

The scene dir is the sim's `--out` (DATAGEN-v2.md 8.3): `scene.yaml` (the instance), `episode_<n>.json` + `episode_<n>_bag/`
(the sim) and `datagen.json` (ours): {seed, tries: [{attempt, episode, passed, reason, wall_s, expert, notes}], faults:
[kind]}. A try is one episode the evaluator ruled on (a failed one stays: it is data); `faults` are the infrastructure
relaunches, which are not tries. The loop runs wherever a client of the sim runs (a client container, or the CPU fake);
it is resumable from the log alone, and `finished` decides from it whether a sim is needed at all."""
from __future__ import annotations

import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any, Mapping

from revolve_common.sim_session import NO_BAG, SimFault, has_bag

from .errors import DatagenError
from .interfaces import EpisodeClient, Generator, Result
from .spec import EpisodeSpec

LOG = "datagen.json"


class SceneError(DatagenError):
    """A scene instance that cannot be run (not a failed episode): infrastructure retries used up, a crashed generator."""


def read(scene_dir: Path) -> dict:
    try:
        return json.loads((Path(scene_dir) / LOG).read_text())
    except FileNotFoundError:
        return {"tries": [], "faults": []}


def write(scene_dir: Path, log: Mapping[str, Any]) -> None:
    path = Path(scene_dir) / LOG
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(log, indent=1))
    os.replace(tmp, path)


def add_faults(scene_dir: Path, faults: list[str]) -> None:
    """Append the infrastructure relaunches of a run of the scene to its log."""
    if faults:
        log = read(scene_dir)
        write(scene_dir, {**log, "faults": [*log["faults"], *faults]})


def bag_closed(bag: Path | str | None) -> bool:
    """That bag was closed: rosbag2 writes `metadata.yaml` last. A passed result next to an unclosed bag (or no bag) is
    not an episode anyone can convert. The bag is the one the result names, which is the sim's `--out` and only equals
    the scene dir on a datagen run; a recovery job's sim writes into the job's own out."""
    return bool(bag) and (Path(bag) / "metadata.yaml").is_file()


def accepted(log: Mapping) -> int:
    return sum(t["passed"] for t in log["tries"])


def finished(log: Mapping, episodes: EpisodeSpec) -> bool:
    """The scene has its accepted episodes, or no tries left."""
    return accepted(log) >= episodes.per_scene or len(log["tries"]) >= episodes.attempts


def verdict(log: Mapping, episodes: EpisodeSpec) -> Result:
    """ok when the scene has `per_scene` accepted episodes; else why not (the last failed try's reason)."""
    if accepted(log) >= episodes.per_scene:
        return Result()
    last = log["tries"][-1]["reason"] if log["tries"] else "no episode"
    return Result.fail(f"{accepted(log)}/{episodes.per_scene} accepted in {len(log['tries'])} tries (last: {last})")


def clean_partial(scene_dir: Path) -> None:
    """Remove the bags of episodes that never got their `episode_<n>.json` (a killed sim): by the completion rule (4.3)
    they are incomplete, and the sim numbers its next episode after the highest result file, so it would reuse them."""
    for bag in Path(scene_dir).glob("episode_*_bag"):
        n = re.fullmatch(r"episode_(\d+)_bag", bag.name)
        if n and not (bag.parent / f"episode_{n[1]}.json").exists():
            shutil.rmtree(bag, ignore_errors=True)


def run_episodes(client: EpisodeClient, generator: Generator, task: str, robot: str, instance: Path, seed: int,
                 episodes: EpisodeSpec, clock=time.monotonic, *, reset_first: bool = False,
                 extra: Mapping[str, Any] | None = None) -> dict:
    """The client loop of DATAGEN-v2.md 4.4 on a freshly launched sim of `instance`: ready, then tries (the first needs
    no reset, later ones reset the sim; `reset_first`: a sim that already ran, the first one resets too) until the scene
    is `finished`. `extra`: keys added to every try of the log. -> the log."""
    scene_dir = Path(instance).parent
    clean_partial(scene_dir)
    log = {**read(scene_dir), "seed": seed}
    if finished(log, episodes):
        return log
    client.wait_ready()
    generator.prepare(client, instance, task, robot)
    first = not reset_first
    while not finished(log, episodes):
        if not first:
            client.reset()
        first, t0 = False, clock()
        n = client.start_episode()
        notes = generator.drive(client, instance, task, robot)
        client.wait_result(n)
        result = client.wait_files(n)
        # Two ways a passed episode can be unusable, each with its own answer. No bag at all means the recorder answered
        # nothing, so the sim itself is broken and the host relaunches it.
        if result["passed"] and not has_bag(result):
            raise SimFault(NO_BAG, f"episode {n} passed without a bag ({result.get('bag')})")
        # A bag that is there but was never closed spoils only this try, so the sim stays and the episode is retried.
        unclosed = bool(result["passed"]) and not bag_closed(result["bag"])
        log["tries"].append({"attempt": len(log["tries"]), "episode": n,
                             "passed": bool(result["passed"]) and not unclosed,
                             "reason": f"{Path(result['bag']).name} has no metadata.yaml" if unclosed
                                       else result.get("reason"),
                             "wall_s": round(clock() - t0, 1),
                             "expert": notes["expert"], "notes": notes.get("notes", ""), **(extra or {})})
        write(scene_dir, log)
    return log
