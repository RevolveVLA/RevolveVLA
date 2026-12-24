"""Unit tests (no docker, no GPU, no LeRobot): progress parser, retrain-mode plans, checkpoint finalize, and the
gpu_machine / modal backends against a fake ssh/rsync runner and a fake `modal` module."""
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest
import yaml

import gpu_machine as G
import modal_backend as M
import progress as P
import train as T

LOG = ("INFO 2026-11-09 00:14:27 ot_train.py:641 step:1K smpl:2K ep:4 epch:2.21 loss:0.512 grdn:3.200 lr:1.0e-04 "
       "updt_s:0.140 data_s:0.012 smp/s:13 mem_gb:1.86")
BAR = "Training:  15%|##        | 3/20 [00:05<00:30,  1.52s/step]"


def test_progress_log_bar_and_counted_steps():
    P.reset()
    assert P.parse("PROGRESS {\"log_freq\": 5, \"phase\": \"train\"}") == {"log_freq": 5, "phase": "train"}
    d = P.parse(LOG)
    assert d["step"] == 5 and d["loss"] == 0.512 and d["lr"] == 1e-4 and d["grad_norm"] == 3.2
    assert d["gpu_mem_gb"] == 1.86 and d["s_per_step"] == 0.152 and d["losses"] == [[5, 0.512]]
    assert P.parse(LOG)["losses"] == [[5, 0.512], [10, 0.512]]
    assert P.parse(BAR) == dict(step=3, total_steps=20, elapsed_s=5, eta_s=30)
    assert P.parse("Training:   0%|          | 0/20 [00:00<?, ?step/s]") == dict(step=0, total_steps=20, elapsed_s=0)
    assert P.parse("random line") is None
    P.reset()
    assert P.parse(LOG)["step"] == 1000            # no log_freq reported: LeRobot's rounded number
    assert P.big("2M") == 2_000_000 and P.big("7") == 7


def test_progress_serve():
    assert P.parse_serve("INFO ... RosettaPolicyServer started on 0.0.0.0:8080") == dict(ready=True, address="0.0.0.0:8080")
    assert P.parse_serve("INFO Action chunk #0 generated | Total time: 580ms") == dict(chunks=1)


def ckpt(d: Path) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    for f in T.CKPT_FILES:
        (d / f).write_text("x")
    return d


def test_plan_modes(tmp_path):
    prev = ckpt(tmp_path / "prev")
    kw = dict(dataset="/d", out=str(tmp_path / "ckpt"), base="lerobot/smolvla_base", steps=40, batch_size=2)
    fb = T.plan(mode="from_base", prev=str(prev), **kw)
    assert fb["init"] == "lerobot/smolvla_base" and fb["episodes"] is None
    fl = T.plan(mode="finetune_last", prev=str(prev), **kw)
    assert fl["init"] == str(prev) and fl["args"]["policy.pretrained_path"] == str(prev)
    assert T.plan(mode="finetune_last", prev=None, **kw)["init"] == "lerobot/smolvla_base"   # turn 0
    ro = T.plan(mode="finetune_recovery_only", prev=str(prev), episodes=[1, 3], **kw)
    assert ro["init"] == str(prev) and ro["args"]["dataset.episodes"] == "[1,3]"
    a = T.argv(fl)
    assert a[0] == "lerobot-train" and "--policy.type=smolvla" in a and "--policy.push_to_hub=false" in a
    assert "--wandb.enable=false" in a and "--steps=40" in a and "--batch_size=2" in a and "--save_freq=40" in a
    assert f"--output_dir={tmp_path}/ckpt.partial/lerobot" in a and "--dataset.repo_id=revolve/dataset" in a
    with pytest.raises(ValueError):
        T.plan(mode="finetune_last", prev=str(tmp_path / "missing"), **kw)
    with pytest.raises(ValueError):
        T.plan(mode="bogus", **kw)


def test_recovery_selection_uses_dataset_labels():
    labels = T.dataset_labels()
    rows = [{"episode_index": 0, "labels/source": "demo"}, {"episode_index": 1, "labels/source": "recovery"},
            {"episode_index": 2, "labels/source": "recovery"}]
    assert labels.select(rows, source="recovery") == [1, 2]


def test_finalize_moves_last_step(tmp_path):
    p = T.plan(mode="from_base", dataset="/d", out=str(tmp_path / "ckpt"), base="b", steps=4, batch_size=1)
    for s in ("000002", "000004"):
        ckpt(Path(p["lerobot_out"]) / "checkpoints" / s / "pretrained_model")
    info = T.finalize(p, {"losses": [[2, 1.0], [4, 0.5]]})
    out = tmp_path / "ckpt"
    assert info["step"] == "000004" and (out / "model.safetensors").is_file() and not Path(p["out"] + ".partial").exists()
    assert json.loads((out / "train.json").read_text())["losses"] == [[2, 1.0], [4, 0.5]]


def test_save_every_copies_earlier_checkpoints_locally(tmp_path):
    p = T.plan(mode="from_base", dataset="/d", out=str(tmp_path / "ckpt"), base="b", steps=4, batch_size=1, save_every=2)
    assert p["args"]["save_freq"] == 2
    assert T.plan(mode="from_base", dataset="/d", out="/o", base="b", steps=4, batch_size=1)["args"]["save_freq"] == 4
    ck = Path(p["lerobot_out"]) / "checkpoints"
    with T.local_copier(p, every_s=3600) as c:
        assert c.saved() == []                     # nothing saved yet
        ckpt(ck / "000002" / "pretrained_model")
        (ck / "last").symlink_to("000002")
        ckpt(ck / "000004" / "pretrained_model")   # being written: `last` does not point at it yet
        c.poll()
        assert (tmp_path / "ckpt_000002" / "model.safetensors").is_file() and c.done == {"000002"}
        os.remove(ck / "last")
        (ck / "last").symlink_to("000004")
    assert not (tmp_path / "ckpt_000004").exists()  # the final step is finalize()'s
    assert T.saved_steps("garbage", ["000002"]) == [] and not T.local_copier(T.plan(
        mode="from_base", dataset="/d", out="/o", base="b", steps=4, batch_size=1)).on


class FakeRunner:
    """subprocess.run stand-in: records ssh / rsync calls; `fail` = substring of a command that exits 1."""

    def __init__(self, cleanup="CLEAN", fail=None):
        self.calls, self.cleanup, self.fail = [], cleanup, fail

    def __call__(self, cmd, **kw):
        self.calls.append(cmd)
        text = " ".join(cmd)
        out = ""
        if self.fail and self.fail in text:
            return subprocess.CompletedProcess(cmd, 1, "", "boom")
        if text.endswith("echo $HOME"):
            out = "/home/u\n"
        elif "pkill" in text:
            out = self.cleanup + "\n"
        elif "out/lerobot/checkpoints |" in text:
            out = "000020\n"
        elif "readlink last" in text:              # CheckpointCopier: `last` -> 000010, then the listing
            out = "000010\n000010\nlast\n"
        return subprocess.CompletedProcess(cmd, 0, out, "")


def gm_plan(tmp_path, init_dir=True):
    prev = ckpt(tmp_path / "prev") if init_dir else None
    return T.plan(mode="finetune_last", dataset=str(tmp_path / "ds"), out=str(tmp_path / "ckpt"), base="lerobot/smolvla_base",
                  prev=str(prev) if prev else None, steps=20, batch_size=2)


def test_gpu_machine_round_trip_commands(tmp_path):
    run, streamed = FakeRunner(), []
    res = G.run(gm_plan(tmp_path), {"host": "u@h", "scratch": "~/revolve_scratch"}, "exp_turn_1",
                stream=lambda cmd, env, on_line: streamed.append(cmd) or 0, runner=run)
    s = "/home/u/revolve_scratch/exp_turn_1"
    assert res["rc"] == 0 and res["ckpt"] == tmp_path / "ckpt.partial" / "ckpt" and res["remote"]["cleanup"] == ["CLEAN"]
    rsyncs = [c for c in run.calls if c[0] == "rsync"]
    assert [c[-1] for c in rsyncs] == [f"u@h:{s}/bin/uv", f"u@h:{s}/bin/requirements.lock", f"u@h:{s}/data/dataset/",
                                       f"u@h:{s}/init/", f"{tmp_path}/ckpt.partial/ckpt/"]
    assert rsyncs[-1][-2] == f"u@h:{s}/out/lerobot/checkpoints/000020/pretrained_model/"
    env, train = streamed[0][-1], streamed[1][-1]
    assert "uv pip sync" in env and "--require-hashes" in env and f"export HOME={s}/home;" in env
    assert f"export HF_HOME={s}/cache/hf;" in env and "unset HF_TOKEN" in env
    assert f"--dataset.root={s}/data/dataset" in train and f"--policy.pretrained_path={s}/init" in train
    assert f"--output_dir={s}/out/lerobot" in train and "huggingface_hub.get_token()" in train
    clean = run.calls[-1][-1]
    assert "pkill -TERM -f '[/]home/u/revolve_scratch/exp_turn_1/'" in clean and f"rm -rf -- {s}" in clean
    assert "rmdir /home/u/revolve_scratch" in clean


def test_gpu_machine_save_every_fetches_intermediate_checkpoints(tmp_path):
    run = FakeRunner()
    p = T.plan(mode="from_base", dataset=str(tmp_path / "ds"), out=str(tmp_path / "ckpt"), base="b", steps=20,
               batch_size=2, save_every=10)
    streamed = []
    res = G.run(p, {"host": "u@h"}, "j", stream=lambda cmd, env, on_line: streamed.append(cmd) or 0, runner=run)
    s = "/home/u/revolve_scratch/j"
    assert res["rc"] == 0 and (tmp_path / "ckpt_000010").is_dir() and not (tmp_path / "ckpt_000010.partial").exists()
    rs = [c for c in run.calls if c[0] == "rsync" and "000010" in c[-2]]
    assert len(rs) == 1 and rs[0][-2:] == [f"u@h:{s}/out/lerobot/checkpoints/000010/pretrained_model/",
                                           f"{tmp_path}/ckpt_000010.partial/"]
    assert "--save_freq=10" in streamed[1][-1]


def test_gpu_machine_cleans_up_on_failure_and_cancel(tmp_path):
    run = FakeRunner()
    res = G.run(gm_plan(tmp_path, init_dir=False), {"host": "u@h"}, "j", stream=lambda *a: 1, runner=run)
    assert res["rc"] == 1 and "pkill" in run.calls[-1][-1]
    run = FakeRunner()

    def cancelled(*a):
        raise SystemExit(143)
    with pytest.raises(SystemExit):
        G.run(gm_plan(tmp_path, init_dir=False), {"host": "u@h"}, "j", stream=cancelled, runner=run)
    assert "pkill" in run.calls[-1][-1]
    run = FakeRunner(fail="data/dataset/")
    with pytest.raises(RuntimeError, match="rsync"):
        G.run(gm_plan(tmp_path), {"host": "u@h"}, "j", stream=lambda *a: 0, runner=run)
    assert "pkill" in run.calls[-1][-1]
    with pytest.raises(RuntimeError, match="left on"):
        G.run(gm_plan(tmp_path), {"host": "u@h"}, "j", stream=lambda *a: 0, runner=FakeRunner(cleanup="LEFT"))


class FakeModal:
    """The parts of the modal SDK the backend uses, recording what it does."""

    def __init__(self, rc=0):
        self.log, rc_ = [], rc
        log = self.log

        class FileEntryType:
            FILE, DIRECTORY = 1, 2

        class Entry:
            def __init__(self, path, type_):
                self.path, self.type = path, type_

        class Volume:
            files = {}

            @staticmethod
            def from_name(name, create_if_missing=False):
                log.append(("volume", name, create_if_missing))
                return Volume()

            def batch_upload(self, force=False):
                class B:
                    def __enter__(s):
                        return s

                    def __exit__(s, *a):
                        return False

                    def put_directory(s, src, dst):
                        log.append(("put", src, dst))
                return B()

            def reload(self):
                pass

            def listdir(self, path, recursive=False):
                base = path.rstrip("/")
                if not recursive:
                    return [Entry(f"{base}/000020", FileEntryType.DIRECTORY), Entry(f"{base}/last", FileEntryType.DIRECTORY)]
                return [Entry(f"{base}/model.safetensors", FileEntryType.FILE), Entry(f"{base}/config.json", FileEntryType.FILE)]

            def read_file_into_fileobj(self, path, f):
                f.write(b"x")

            def remove_file(self, path, recursive=False):
                log.append(("remove", path, recursive))

        class Image:
            @staticmethod
            def debian_slim(python_version):
                log.append(("image", python_version))
                return Image()

            def __getattr__(self, name):
                def step(*a, **kw):
                    log.append(("image." + name, a))
                    return self
                return step

        class App:
            def __init__(self, name):
                log.append(("app", name))

            def function(self, **kw):
                log.append(("function", kw))

                def deco(fn):
                    return types.SimpleNamespace(remote=lambda *a: log.append(("remote", a)) or rc_)
                return deco

            def run(self):
                return Ctx()

        class Ctx:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        self.Volume, self.Image, self.App = Volume, Image, App
        self.volume = types.SimpleNamespace(FileEntryType=FileEntryType)
        self.enable_output = Ctx


def test_modal_backend_with_fake_sdk(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "has_credentials", lambda: True)
    m = FakeModal()
    res = M.run(gm_plan(tmp_path), {"gpu": "L4", "volume": "v"}, "exp_t1", modal=m)
    assert res["rc"] == 0 and (res["ckpt"] / "model.safetensors").is_file() and res["remote"]["cleanup"] == "removed"
    fn = next(e[1] for e in m.log if e[0] == "function")
    assert fn["gpu"] == "L4" and fn["secrets"] == [] and fn["volumes"].keys() == {"/vol"}
    puts = [e[2] for e in m.log if e[0] == "put"]
    assert puts == ["jobs/exp_t1/dataset", "jobs/exp_t1/init"]
    argv = next(e[1] for e in m.log if e[0] == "remote")[0]
    assert "--dataset.root=/vol/jobs/exp_t1/dataset" in argv and "--policy.pretrained_path=/vol/jobs/exp_t1/init" in argv
    assert "--policy.push_to_hub=false" in argv
    assert ("image.run_commands", ("uv venv --python 3.12.12 /opt/venv",
                                   "uv pip sync --python /opt/venv/bin/python --require-hashes /opt/requirements.lock")) in m.log
    assert m.log[-1] == ("remove", "jobs/exp_t1", True)
    m = FakeModal(rc=1)
    assert M.run(gm_plan(tmp_path), {}, "j", modal=m)["rc"] == 1 and m.log[-1][0] == "remove"


def test_modal_refuses_without_credentials(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "has_credentials", lambda: False)
    with pytest.raises(SystemExit, match="no Modal credentials"):
        M.run(gm_plan(tmp_path), {}, "j", modal=FakeModal())


def test_container_docker_cannot_start_is_removed(monkeypatch, tmp_path):
    """A train job whose container docker creates but cannot start (nvml error) leaves nothing behind."""
    import docker

    import launch as L
    made = []

    class C:
        def __init__(self, kw):
            self.kw, self.removed = kw, False

        def remove(self, force=False):
            self.removed = True

    class Coll:
        def run(self, image, command=None, **kw):
            made.append(C(kw))
            raise docker.errors.APIError("500", explanation="nvml error: gpu requires reset")

        def list(self, all=False, filters=None):
            k, v = filters["label"].split("=")
            return [c for c in made if c.kw["labels"].get(k) == v]

    monkeypatch.setattr(L.docker, "from_env", lambda: types.SimpleNamespace(containers=Coll()))
    monkeypatch.setenv("REVOLVE_GPU_PREFLIGHT", "0")
    monkeypatch.setenv("REVOLVE_GPU_MACHINE_HOST", "user@gpu-host")
    jd = L.REPO / "runs" / "training_tests" / f"unit_{os.getpid()}" / "jobs" / "train_ckpt"   # job dirs: under runs/
    try:
        with pytest.raises(docker.errors.APIError):
            L.start_train(tmp_path / "ds", jd.parent.parent / "ckpt", steps=1, batch_size=1, backend="gpu_machine",
                          job_dir=jd)
    finally:
        shutil.rmtree(jd.parent.parent, ignore_errors=True)
    with pytest.raises(docker.errors.APIError):
        L.in_image(["true"])
    assert len(made) == 2 and all(c.removed for c in made)


def test_gpu_machine_host_from_env(monkeypatch):
    import launch as L
    monkeypatch.delenv(L.GPU_HOST_ENV, raising=False)
    with pytest.raises(RuntimeError, match=L.GPU_HOST_ENV):
        L.gpu_machine_settings({"scratch": "~/revolve_scratch"})
    monkeypatch.setenv(L.GPU_HOST_ENV, "user@gpu-host")
    assert L.gpu_machine_settings({"scratch": "~/s"}) == {"scratch": "~/s", "host": "user@gpu-host"}
    assert L.gpu_machine_settings({"host": "a@b"})["host"] == "a@b"


def test_policy_server_drops_a_repeated_observation(monkeypatch):
    """Against a stub of Rosetta's server (the real one needs LeRobot, see test_training.py): a timestep is marked at
    accept time, a non-must_go observation of a marked timestep is dropped, a must_go one is not."""
    import threading

    class Base:
        def __init__(self, config):
            self._predicted_timesteps, self._predicted_timesteps_lock = set(), threading.Lock()
            self.queue = []

        def _enqueue_observation(self, obs):
            self.queue.append(obs)
            return True

    pkg = types.ModuleType("lerobot_rosetta")
    pkg.policy_server = types.SimpleNamespace(RosettaPolicyServer=Base)
    monkeypatch.setitem(sys.modules, "lerobot_rosetta", pkg)
    monkeypatch.setitem(sys.modules, "lerobot_rosetta.policy_server", pkg.policy_server)
    monkeypatch.delitem(sys.modules, "policy_server", raising=False)
    import policy_server as PS

    s = PS.Server(None)
    obs = lambda t, go: types.SimpleNamespace(get_timestep=lambda: t, must_go=go)
    assert [s._enqueue_observation(obs(*a)) for a in ((0, True), (0, False), (0, False), (0, True), (1, False))] \
        == [True, False, False, True, True]
    assert len(s.queue) == 3 and sorted(s._predicted_timesteps) == [0, 1]
    assert yaml.safe_load((Path(PS.__file__).parent / "smolvla.yaml").read_text())["serve"]["module"] == "policy_server"


def test_finish_reports_exit_and_result_then_removes_the_container(tmp_path):
    import launch as L
    from revolve_common import job as J

    class C:
        removed = False

        def wait(self, timeout):
            return {"StatusCode": 3}

        def logs(self):
            return b"log"

        def remove(self, force=False):
            self.removed = True

    (tmp_path / J.RESULT).write_text('{"state": "failed"}')
    c = C()
    res = L.finish(L.Job(c, tmp_path, 60.0, time.time()))
    assert res["exit"] == 3 and res["result"] == {"state": "failed"} and res["dir"] == tmp_path
    assert c.removed and (tmp_path / "container.log").read_bytes() == b"log"


class FakeJob:
    """A started job whose container reports `states` one `reload()` at a time; the status.json progress is `progress`."""

    def __init__(self, tmp_path, states, progress):
        from revolve_common import job as J
        self.dir, self.timeout, self.t0, self.states, self.stopped = tmp_path, 60.0, time.time(), list(states), False
        J.write_json(tmp_path / J.STATUS, J.Status(job_id="j", state="running", progress=progress).model_dump(mode="json"))
        self.container = types.SimpleNamespace(reload=self.reload, stop=lambda timeout=None: setattr(self, "stopped", True),
                                               status=None)

    def reload(self):
        self.container.status = self.states.pop(0) if len(self.states) > 1 else self.states[0]


def run_main(monkeypatch, tmp_path, job, argv, finished=0):
    import launch as L
    seen = {}
    seen["order"] = order = []
    monkeypatch.setattr(L, "start_train", lambda *a, **kw: order.append("start_train") or seen.update(args=a, kw=kw) or job)
    monkeypatch.setattr(L, "finish", lambda j: dict(exit=finished, wall_s=1.0, result=None, dir=j.dir))
    monkeypatch.setattr(L, "stop", lambda j: (j.container.stop(), dict(exit=None, wall_s=2.0, result=None, dir=j.dir))[1])
    monkeypatch.setattr(L.signal, "signal", lambda *a: order.append("signal"))
    return L.main(argv, poll_s=0), seen


def test_train_cli_runs_start_train_and_relays_progress(monkeypatch, tmp_path, capsys):
    job = FakeJob(tmp_path, ["running", "running", "exited"], dict(step=10, total_steps=20, loss=0.5, losses=[[10, 0.5]]))
    rc, seen = run_main(monkeypatch, tmp_path, job, [
        "runs/ds", "--out", "runs/ckpt", "--mode", "from_base", "--prev", "runs/prev", "--steps", "20", "--batch-size", "2",
        "--backend", "gpu_machine", "--settings", '{"scratch": "~/s"}', "--save-every", "10", "--val-dataset", "runs/val"])
    assert rc == 0 and seen["args"] == ("runs/ds", "runs/ckpt")
    assert seen["kw"] == dict(mode="from_base", base="lerobot/smolvla_base", prev="runs/prev", steps=20, batch_size=2,
                              backend="gpu_machine", settings={"scratch": "~/s"}, save_every=10, val_dataset="runs/val")
    out = capsys.readouterr().out.splitlines()
    assert out[0] == 'PROGRESS {"step": 10, "total_steps": 20, "loss": 0.5}' and out.count(out[0]) == 1   # unchanged: once
    assert out[-1].startswith("train: exit 0")


def test_train_cli_failed_job_and_cancel(monkeypatch, tmp_path, capsys):
    rc, _ = run_main(monkeypatch, tmp_path, FakeJob(tmp_path, ["exited"], {}), ["d", "--out", "o", "--steps", "1",
                                                                                "--batch-size", "1"], finished=3)
    assert rc == 1
    job = FakeJob(tmp_path, ["running"], {})
    job.container.reload = lambda: (_ for _ in ()).throw(KeyboardInterrupt)       # the SIGTERM handler's exception
    rc, _ = run_main(monkeypatch, tmp_path, job, ["d", "--out", "o", "--steps", "1", "--batch-size", "1"])
    assert rc == 143 and job.stopped and "cancelled" in capsys.readouterr().out


def test_train_cli_handles_sigterm_before_the_job_starts(monkeypatch, tmp_path, capsys):
    import launch as L
    rc, seen = run_main(monkeypatch, tmp_path, FakeJob(tmp_path, ["exited"], {}), ["d", "--out", "o", "--steps", "1", "--batch-size", "1"])
    assert seen["order"] == ["signal", "start_train"]                      # the handler first: a SIGTERM while the job starts is caught
    monkeypatch.setattr(L, "start_train", lambda *a, **kw: (_ for _ in ()).throw(KeyboardInterrupt))      # ... and no job to stop
    monkeypatch.setattr(L, "stop", lambda j: pytest.fail("no job to stop"))
    assert L.main(["d", "--out", "o", "--steps", "1", "--batch-size", "1"], poll_s=0) == 143
    assert "cancelled" in capsys.readouterr().out


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
def test_train_cli_a_cancel_inside_start_train_stops_the_job_it_started(monkeypatch, tmp_path, capsys, sig):
    """The signal arrives after the container is created, before start_train returns: the job must still be stopped."""
    import launch as L
    job, stopped = FakeJob(tmp_path, ["running"], {}), []

    def start_train(*a, **kw):
        os.kill(os.getpid(), sig)
        time.sleep(0.05)                                     # the container exists; the handle is not returned yet
        return job
    monkeypatch.setattr(L, "start_train", start_train)
    monkeypatch.setattr(L, "stop", lambda j: stopped.append(j) or dict(wall_s=1.0))
    before = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT)}
    try:
        assert L.main(["d", "--out", "o", "--steps", "1", "--batch-size", "1"], poll_s=0) == 143
        assert stopped == [job] and not signal.pthread_sigmask(signal.SIG_BLOCK, ()) & {signal.SIGTERM, signal.SIGINT}
    finally:
        for s, handler in before.items():
            signal.signal(s, handler)
