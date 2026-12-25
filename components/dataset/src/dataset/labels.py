"""Episode labels: columns `labels/<name>` of a dataset's meta/episodes parquet (one row per episode, beside LeRobot's
own columns), so `LeRobotDataset(...).meta.episodes` carries them (DATASET-v2.md section 6). Training filters with
`select(meta.episodes, source="recovery")` -> episode indices for LeRobot's `--dataset.episodes`.

  source    demo (the manifest entry has a `datagen` block) | recovery (a `recovery` block)
  seed      entry.seed
  split     entry.split if the producer writes one, else <split> of a scene path <split>/<scene dir>/<file>
  scene     entry.scene, as written in the manifest
  episode   entry.episode (the simulator's episode number in its run dir)
  expert    datagen.expert (recovery: its `expert`, else "")
  attempt   datagen.attempt (recovery: its `attempt`, else -1)
  turn      --turn K
  manifest  the manifest's (or the recipe selection's) absolute path

A clip (a selection item with a `segment` [t0, t1], seconds from its episode's start) also has segment_start and
segment_end. Only a dataset that holds a clip has those two columns; its whole episodes hold -1 there.

Fixed types, never null: LeRobot's metadata parquet writer keeps the first row's schema. Pure Python."""
from __future__ import annotations

import math
from pathlib import Path

PREFIX = "labels/"
TYPES = {"source": str, "seed": int, "split": str, "scene": str, "episode": int, "expert": str, "attempt": int,
         "turn": int, "manifest": str}
NAMES = tuple(TYPES)
SEGMENT = ("segment_start", "segment_end")      # a clip's span [s]; the labels of a whole episode have neither
WHOLE = -1.0                                    # their columns' value for a whole episode
SOURCES = {"datagen": "demo", "recovery": "recovery"}      # the entry's producer block -> source
ITEM_SOURCES = {"datagen": "demo", "rollout": "rollout", "phase": "recovery", "dagger": "recovery"}   # a selection item's kind


class LabelError(ValueError):
    pass


def _typed(name, v):
    t = TYPES[name]
    if isinstance(v, bool) or not isinstance(v, t):      # bool is an int to Python, never a label value
        raise LabelError(f"{name}: {v!r} is not a {t.__name__}")
    return v


def split_of(entry: dict) -> str:
    """The entry's split: its `split` field, else the first component of its relative `scene` path, which must be
    `<split>/<scene dir>/<file>` (at least three components: `scene_7/scene.yaml` names no split)."""
    if "split" in entry:
        return _typed("split", entry["split"])
    scene = entry.get("scene")
    parts = scene.split("/") if isinstance(scene, str) and not scene.startswith("/") else []
    if len(parts) < 3 or not all(parts):
        raise LabelError(f"split: no `split` field and no split directory in scene {scene!r}")
    return parts[0]


def of_entry(entry: dict, turn: int, manifest: str) -> dict:
    """One manifest entry -> its labels; LabelError when the entry cannot be labelled (fail closed)."""
    blocks = [b for b in SOURCES if b in entry]
    if len(blocks) != 1:
        raise LabelError(f"source: the entry needs exactly one of the blocks {sorted(SOURCES)}, has {blocks}")
    block = entry[blocks[0]]
    if not isinstance(block, dict):
        raise LabelError(f"source: the `{blocks[0]}` block is not a mapping")
    if blocks[0] == "datagen":
        expert, attempt = block.get("expert"), block.get("attempt")
    else:
        expert, attempt = block.get("expert", ""), block.get("attempt", -1)
    d = dict(source=SOURCES[blocks[0]], seed=entry.get("seed"), split=split_of(entry), scene=entry.get("scene"),
             episode=entry.get("episode"), expert=expert, attempt=attempt, turn=turn, manifest=manifest)
    return {k: _typed(k, d[k]) for k in NAMES}


def of_item(item: dict, split: str, turn: int, selection: str) -> dict:
    """One item of a recipe's selection.json (components/recipe) in `split` -> its labels; LabelError when it cannot be labelled.
    The episode number is the item's own label (datagen's and recovery's sources give it), else the result file's (`episode_<n>.json`);
    expert and attempt come from the item's own labels, a null one (a DAgger episode may name no expert) like an absent one."""
    kind, extra = item.get("kind"), item.get("labels")
    if kind not in ITEM_SOURCES:
        raise LabelError(f"source: unknown item kind {kind!r}")
    stem = Path(item["result"]).stem if isinstance(item.get("result"), str) else ""
    extra = {k: v for k, v in extra.items() if v is not None} if isinstance(extra, dict) else {}
    episode = extra["episode"] if "episode" in extra else int(stem[8:]) if stem.startswith("episode_") and stem[8:].isdigit() else None
    d = dict(source=ITEM_SOURCES[kind], seed=item.get("config_seed"), split=split, scene=item.get("scene"), episode=episode,
             expert=extra.get("expert", ""), attempt=extra.get("attempt", -1), turn=turn, manifest=selection)
    d = {k: _typed(k, d[k]) for k in NAMES}
    if item.get("segment") is not None:
        d.update(zip(SEGMENT, _span(item["segment"])))
    return d


def _span(v) -> tuple[float, float]:
    if not (isinstance(v, (list, tuple)) and len(v) == 2
            and all(isinstance(t, (int, float)) and not isinstance(t, bool) and math.isfinite(t) for t in v)
            and 0 <= v[0] < v[1]):
        raise LabelError(f"segment: {v!r} is not [t0, t1] with 0 <= t0 < t1 (seconds from the episode's start)")
    return float(v[0]), float(v[1])


def span(labels: dict) -> tuple[float, float] | None:
    """(t0, t1) of a clip's labels, None for a whole episode's."""
    return tuple(labels[k] for k in SEGMENT) if SEGMENT[0] in labels else None


def columns(labels: dict, clips: bool = False) -> dict:
    """clips: the dataset holds a clip, so every episode gets the segment columns (LeRobot keeps the first row's
    schema)."""
    return {PREFIX + k: labels.get(k, WHOLE) for k in (NAMES + SEGMENT if clips else NAMES)}


def of_row(row) -> dict:
    """A meta/episodes row (dict-like) -> its labels."""
    d = {k: row[PREFIX + k] for k in NAMES}
    start = row.get(PREFIX + SEGMENT[0])      # None: no such column, or no value for it after a merge
    if start is not None and start >= 0:
        d.update({k: row[PREFIX + k] for k in SEGMENT})
    return d


def select(episodes, **want) -> list[int]:
    """Episode indices whose labels equal every `want` (e.g. source="recovery", split="train").
    episodes: LeRobotDatasetMetadata.episodes (a datasets.Dataset) or an iterable of row dicts."""
    bad = set(want) - set(NAMES)
    if bad:
        raise ValueError(f"unknown labels {sorted(bad)}; known: {NAMES}")
    return [int(r["episode_index"]) for r in episodes if all(r[PREFIX + k] == v for k, v in want.items())]
