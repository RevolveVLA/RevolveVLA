"""Held-out validation loss recorded beside the training loss: validation.mean_loss, train.record_validation, entry train."""
import json
import types
from pathlib import Path

import pytest
import entry as E
import train as T
import validation as V

@pytest.mark.parametrize("batches, want", [
    ([(1.0, 1), (4.0, 3)], 3.25),               # contract 1: weighted by sample count, not the mean of batch means (2.5)
    ([(4.0, 3), (1.0, 1)], 3.25),               # contract 1: order does not matter, so not the last batch's value
    ([(0.0, 0), (5.0, 2)], 5.0),                # contract 1: a zero-sample batch carries no weight
    (((x, 2) for x in (1.0, 2.0, 6.0)), 3.0),   # contract 1: any iterable, e.g. a generator
])
def test_mean_loss_weights_every_sample(batches, want):
    assert V.mean_loss(batches, lambda b: b) == pytest.approx(want)

@pytest.mark.parametrize("batches", [[], [(1.0, 0), (2.0, 0)]])
def test_mean_loss_without_samples_raises(batches):
    # contract 1: no yielded samples (empty, or all counts zero) is a ValueError
    with pytest.raises(ValueError):
        V.mean_loss(batches, lambda b: b)

def finished_run(root: Path):
    out = root / "ckpt"
    for s in ("ckpt", "ckpt_000002", "ckpt_9", "ckpt_10", "ckpt.partial", "ckpt_foo", "ckpt_12", "ckpt_20"):
        (root / s).mkdir()
    base = {"steps": 12, "losses": [[1, 0.9], [12, 0.1]], "model_sha256": "abc"}
    (out / "train.json").write_text(json.dumps(base))
    return out, base

def spy(fail=()):
    calls = []

    def validate(d, ds):
        calls.append((Path(d).name, ds))
        if Path(d).name in fail:
            raise ValueError("bad")
        return 0.5 + len(Path(d).name) / 100
    return validate, calls

def test_record_validation_measures_each_checkpoint_in_step_order(tmp_path):
    out, base = finished_run(tmp_path)
    validate, calls = spy()
    val_ds = tmp_path / "val_ds"
    assert T.record_validation(out, val_ds, validate) is None
    doc = json.loads((out / "train.json").read_text())
    # contract 3: once per saved checkpoint (siblings <out>_<step>, then <out>), not for .partial / _foo, nor for a step at or past the run's last one (a stale or foreign dir)
    assert sorted(c[0] for c in calls) == ["ckpt", "ckpt_000002", "ckpt_10", "ckpt_9"]
    assert all(c[1] == val_ds for c in calls)  # contract 3: second arg is val_dataset as given
    # contract 3: val_losses ascending by numeric step (9 before 10), int steps, final step = train.json["steps"]
    assert [s for s, _ in doc["val_losses"]] == [2, 9, 10, 12]
    assert all(type(s) is int for s, _ in doc["val_losses"])
    # contract 3: each loss belongs to the checkpoint of its step (loss derived from the dir name length)
    assert [round(l, 2) for _, l in doc["val_losses"]] == [0.61, 0.56, 0.57, 0.54]
    # contract 3: val_dataset is str(val_dataset), existing keys untouched, no val_errors without a failure
    assert doc["val_dataset"] == str(val_ds) and {k: doc[k] for k in base} == base and "val_errors" not in doc

def test_record_validation_skips_a_failing_checkpoint_and_keeps_going(tmp_path):
    out, _ = finished_run(tmp_path)
    T.record_validation(out, "v", spy(fail={"ckpt_9", "ckpt"})[0])
    doc = json.loads((out / "train.json").read_text())
    # contract 3: failed checkpoints leave val_losses, the others are still measured (even after a failure)
    assert [s for s, _ in doc["val_losses"]] == [2, 10]
    # contract 3: val_errors lists [step, "<ExceptionType>: <message>"] for each failure
    assert sorted(doc["val_errors"]) == [[9, "ValueError: bad"], [12, "ValueError: bad"]]

@pytest.mark.parametrize("train_json", [None, "{not json", "[1, 2]"])
def test_record_validation_never_raises(tmp_path, train_json):
    out = tmp_path / "ckpt"
    out.mkdir()
    train_json is None or (out / "train.json").write_text(train_json)
    # contract 3: a missing or unreadable train.json must not raise
    assert T.record_validation(out, "v", spy()[0]) is None

def run_train(monkeypatch, tmp_path, name, extra=(), steps=("000004",)):
    out = tmp_path / name / "ckpt"

    def run(p, settings, job, on_line):
        for step in steps:
            d = Path(p["lerobot_out"]) / "checkpoints" / step / "pretrained_model"
            d.mkdir(parents=True)
            (d / "config.json").write_text("{}")
            (d / "model.safetensors").write_bytes(b"weights-" + step.encode())
        return {"rc": 0, "ckpt": None}

    monkeypatch.setattr(E, "backend", lambda n: types.SimpleNamespace(run=run))
    rc = E.main(["train", "--backend", "local", "--dataset", "/d", "--out", str(out), "--mode", "from_base",
                 "--base", "b", "--steps", "4", "--batch-size", "1", *extra])
    return rc, out, json.loads((out / "train.json").read_text())

def test_entry_without_val_dataset_never_validates(monkeypatch, tmp_path):
    called = []
    monkeypatch.setattr(V, "validation_loss", lambda *a, **k: called.append(a) or 1.0)
    rc, out, doc = run_train(monkeypatch, tmp_path, "a")
    # contract 4a: no --val-dataset means no validation, exit 0, no val_* key
    assert (rc, called, [k for k in doc if k.startswith("val_")]) == (0, [], [])

def test_entry_records_val_losses_for_the_final_checkpoint(monkeypatch, tmp_path):
    monkeypatch.setattr(V, "validation_loss", lambda *a, **k: 0.25)
    rc, out, doc = run_train(monkeypatch, tmp_path, "b", ["--val-dataset", "/v"], steps=("000002", "000004"))
    # contract 4b: exit 0, val_dataset echoed, val_losses has [4, value] for the final checkpoint
    assert rc == 0 and doc["val_dataset"] == "/v" and [4, 0.25] in doc["val_losses"]

def test_entry_survives_a_failing_validation(monkeypatch, tmp_path):
    _, base_out, base = run_train(monkeypatch, tmp_path, "base")

    def boom(*a, **k):
        raise RuntimeError("boom")

    monkeypatch.setattr(V, "validation_loss", boom)
    rc, out, doc = run_train(monkeypatch, tmp_path, "c", ["--val-dataset", "/v"])
    # contract 4c: exit 0 and the trained artifact is intact (same weights, hash and losses key as an unvalidated run)
    assert rc == 0 and (out / "model.safetensors").read_bytes() == (base_out / "model.safetensors").read_bytes()
    assert doc["model_sha256"] == base["model_sha256"] and "losses" in doc
    # contract 4c: the failure is reported in val_errors, and no val_losses entry exists for step 4
    assert any(s == 4 and "boom" in reason for s, reason in doc["val_errors"])
    assert all(s != 4 for s, _ in doc.get("val_losses", []))
