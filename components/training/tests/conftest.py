"""Training tests. test_training_unit.py: progress parser, retrain-mode plans, the gpu_machine and modal backends
with fake ssh / a fake `modal` module (no docker). test_training.py: real jobs in revolve-training.

Fixtures are not committed binaries: dataset v2 outputs (components/dataset) made on the first run by
components/dataset/launch.py from a datagen manifest, reused after (delete runs/test_cache/training to regenerate):

  turn_0     convert of the manifest's `train` entries, --turn 0 (labels/source demo)
  recovery   convert of the manifest's `val` entries re-labelled as recovery entries (their `datagen` block renamed
             `recovery`: the one thing the manifest schema uses to tell the sources apart), --turn 1
  turn_1     merge of turn_0 and recovery (demo episodes first, then the recovery ones)

The manifest is $REVOLVE_TRAINING_MANIFEST, else dataset's own fixture, runs/test_cache/dataset/mobile_panda/
manifest.fixture.json (`./revolve test dataset` records it: 2 train and 1 val episode). Any datagen manifest with
passed `train` and `val` entries works, e.g. the 50-episode one. Outputs: runs/training_tests/<stamp>/;
numbers.json sums up. The first local train downloads lerobot/smolvla_base (public, no token) into cache/hf.

Needs: `./revolve build training` and `./revolve build dataset`; the gpu_machine test passwordless ssh access to
$REVOLVE_GPU_MACHINE_HOST (user@host; unset or empty skips that test).
"""
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

COMP = Path(__file__).resolve().parents[1]
REPO = COMP.parents[1]
sys.path[:0] = [str(COMP), str(COMP / "src" / "training")]
CACHE = REPO / "runs" / "test_cache" / "training"
MANIFEST = Path(os.environ.get("REVOLVE_TRAINING_MANIFEST") or
                REPO / "runs" / "test_cache" / "dataset" / "mobile_panda" / "manifest.fixture.json")
RUN = REPO / "runs" / "training_tests" / time.strftime("%Y%m%d_%H%M%S")
GPU_MACHINE = os.environ.get("REVOLVE_GPU_MACHINE_HOST", "")


def load(p):
    return json.loads(Path(p).read_text())


def _module(name, path):
    s = importlib.util.spec_from_file_location(name, path)
    m = sys.modules.get(name) or importlib.util.module_from_spec(s)
    sys.modules[name] = m           # before exec: a dataclass in the module looks itself up here
    s.loader.exec_module(m)
    return m


def preflight():
    import launch as L
    D = _module("dataset_launch", COMP.parent / "dataset" / "launch.py")
    for image in (L.IMAGE, D.IMAGE):
        if subprocess.run(["docker", "image", "inspect", image], capture_output=True).returncode:
            pytest.fail(f"not built: {image} (./revolve build training, ./revolve build dataset)", pytrace=False)
    return D


def recovery_manifest(manifest: Path, out: Path) -> Path:
    """The `val` entries of a datagen manifest as recovery entries, with absolute paths, written to out."""
    doc = json.loads(manifest.read_text())
    entries = []
    for e in doc["episodes"]:
        split = e.get("split") or e["scene"].split("/")[0]
        if e.get("passed") is not True or split != "val":
            continue
        e = {**e, "bag": str((manifest.parent / e["bag"]).resolve()), "result": str((manifest.parent / e["result"]).resolve())}
        e["recovery"] = e.pop("datagen")
        entries.append(e)
    if not entries:
        pytest.fail(f"{manifest} has no passed `val` entry to use as the recovery episodes", pytrace=False)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({**doc, "episodes": entries}, indent=1))
    return out


def make_datasets():
    """{"turn_0": demo-only dataset, "recovery": the manifest's val episodes, "turn_1": both merged} (host paths),
    cached in CACHE."""
    D = preflight()
    out = {"turn_0": CACHE / "turn_0" / "dataset", "recovery": CACHE / "recovery" / "dataset",
           "turn_1": CACHE / "turn_1" / "dataset"}
    if all((d / "meta" / "info.json").is_file() for d in out.values()):
        return out
    if not MANIFEST.is_file():
        pytest.fail(f"no datagen manifest {MANIFEST}: run ./revolve test dataset first, or set REVOLVE_TRAINING_MANIFEST",
                    pytrace=False)
    recovery = out["recovery"]
    r0 = D.convert([MANIFEST], out["turn_0"], 0, split="train")
    assert r0["exit"] == 0, r0
    r1 = D.convert([recovery_manifest(MANIFEST, CACHE / "recovery" / "manifest.json")], recovery, 1, split="val")
    assert r1["exit"] == 0, r1
    r2 = D.merge([out["turn_0"], recovery], out["turn_1"])
    assert r2["exit"] == 0, r2
    return out


def episodes(dataset) -> list[dict]:
    """[{index, source, frames}] of a dataset v2 output, from its build record (meta/revolve_dataset.json)."""
    rec = load(Path(dataset) / "meta" / "revolve_dataset.json")
    return [{"index": i, "source": e["labels"]["source"], "frames": e["frames"]} for i, e in enumerate(rec["per_episode"])]


@pytest.fixture(scope="session")
def datasets():
    return make_datasets()


@pytest.fixture(scope="session")
def numbers():
    d = {}
    yield d
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / "numbers.json").write_text(json.dumps(d, indent=1, default=str))
