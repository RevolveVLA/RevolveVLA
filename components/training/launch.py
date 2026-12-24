"""Host side: run training and serve jobs in revolve-training (docker SDK) under revolve_common.wrapper.

  res = train(dataset, out, mode=..., base=..., prev=None, steps=..., batch_size=..., backend="local",
              settings={}, save_every=None, val_dataset=None)   # -> out/ = the final checkpoint + train.json
                                                                # (+ out_<step>/; + val_losses with val_dataset)
  job = start_train(...); res = finish(job)      # start = non-blocking; /status on job.ip():8000
  job = start_serve(ckpt, job_dir, network)      # policy server on an INTERNAL docker network only
  code, out = in_image(argv, gpu=False, network=None)   # one-off command (tests, parity)
  main(argv)                                     # ./revolve train: start_train + wait, live progress as PROGRESS lines

Mounts: repo read-only at /repo, runs/ read-write, cache/hf read-write at /hf (HF_HOME: lerobot/smolvla_base and
SmolVLM2, public, no token). Backends (`--backend`):
  local        the container gets the GPU and runs lerobot-train itself
  gpu_machine  a CPU container drives ssh/rsync to the machine (components/training/src/training/gpu_machine.py);
               the user's ~/.ssh and /etc/passwd + /etc/group are mounted read-only (ssh needs the uid's entry).
               The host (user@host, passwordless ssh) is $REVOLVE_GPU_MACHINE_HOST unless the settings give one.
  modal        a CPU container runs the Modal client; ~/.modal.toml is mounted read-only when it exists
Jobs use docker's bridge network for the wrapper's HTTP (no published ports). Serve refuses a network that is
not --internal: the server unpickles what clients send.
"""
from __future__ import annotations

import argparse
import json
import os
import pwd
import signal
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

import docker

from revolve_common import containers
from revolve_common import gpu as gpu_health
from revolve_common import job as J

REPO = Path(__file__).resolve().parents[2]
IMAGE = os.environ.get("REVOLVE_TRAINING_IMAGE", "revolve-training:latest")
SRC = "/repo/components/training/src/training"
ENTRY = f"{SRC}/entry.py"
HF = REPO / "cache" / "hf"
ROSETTA = "/repo/ThirdParty/rosetta/policies/lerobot/lerobot_rosetta"
GPU_HOST_ENV = "REVOLVE_GPU_MACHINE_HOST"
LABEL = "revolve.component"
RELAY = ("step", "total_steps", "loss", "eta_s", "s_per_step", "gpu_mem_gb")     # the job's progress main() prints
CANCEL = (signal.SIGTERM, signal.SIGINT)


def cpath(p) -> str:
    """Host path under the repo -> its container path."""
    p = Path(p).resolve()
    return "/repo/" + str(p.relative_to(REPO)) if p != REPO else "/repo"


@dataclass
class Job:
    container: object
    dir: Path
    timeout: float
    t0: float

    def ip(self):
        self.container.reload()
        ns = self.container.attrs["NetworkSettings"]
        return ns.get("IPAddress") or next(n["IPAddress"] for n in ns["Networks"].values() if n.get("IPAddress"))


def finish(job: Job) -> dict:
    """Waits for the job's container (until job.timeout, then stops it), keeps its log, removes it.
    -> {exit (None after a timeout), wall_s, result (result.json or None), dir}."""
    c = job.container
    try:
        try:
            code = c.wait(timeout=max(1.0, job.timeout - (time.time() - job.t0)))["StatusCode"]
        except Exception:                      # timeout: the wrapper's SIGTERM path cancels the command
            c.stop(timeout=20)
            code = None
        (job.dir / "container.log").write_bytes(c.logs())
    finally:
        c.remove(force=True)
    f = job.dir / J.RESULT
    return dict(exit=code, wall_s=round(time.time() - job.t0, 1), result=json.loads(f.read_text()) if f.is_file() else None,
                dir=job.dir)


def _arg(a) -> str:
    return cpath(a) if str(a).startswith(str(REPO) + "/") else str(a)


def _base_kw(env=None, gpu=False):
    HF.mkdir(parents=True, exist_ok=True)
    # USER: getpass.getuser() (torch inductor) needs it when the uid has no passwd entry
    kw = dict(user=f"{os.getuid()}:{os.getgid()}", working_dir="/repo", shm_size="8g",
              environment={"HOME": "/tmp", "USER": "revolve", "HF_HOME": "/hf", "PYTHONDONTWRITEBYTECODE": "1", "REPO": "/repo",
                           "PYTHONPATH": f"/repo/common:{SRC}:{ROSETTA}", **(env or {})},
              volumes={str(REPO): {"bind": "/repo", "mode": "ro"}, str(REPO / "runs"): {"bind": "/repo/runs", "mode": "rw"},
                       str(HF): {"bind": "/hf", "mode": "rw"}})
    if gpu:
        gpu_health.launch_check()             # a GPU in a broken state: fail now, not at the job's timeout
        kw["device_requests"] = [docker.types.DeviceRequest(count=-1, capabilities=[["gpu"]])]
    return kw


def _backend_kw(backend, kw):
    if backend == "gpu_machine":
        home = pwd.getpwuid(os.getuid()).pw_dir
        kw["environment"]["HOME"] = home
        kw["volumes"].update({"/etc/passwd": {"bind": "/etc/passwd", "mode": "ro"},
                              "/etc/group": {"bind": "/etc/group", "mode": "ro"},
                              f"{home}/.ssh": {"bind": f"{home}/.ssh", "mode": "ro"}})
    elif backend == "modal":
        toml = Path.home() / ".modal.toml"
        if toml.is_file():
            kw["volumes"][str(toml)] = {"bind": "/tmp/.modal.toml", "mode": "ro"}
    return kw


def gpu_machine_settings(settings) -> dict:
    """gpu_machine settings with `host` from $REVOLVE_GPU_MACHINE_HOST when the experiment gives none."""
    s = dict(settings or {})
    s["host"] = s.get("host") or os.environ.get(GPU_HOST_ENV, "")
    if not s["host"]:
        raise RuntimeError(f"training backend gpu_machine: no GPU machine host. Set {GPU_HOST_ENV}=user@host "
                           "(passwordless ssh) or training.backends.gpu_machine.host in the experiment yaml")
    return s


def _job(job_dir, args, component_args, parser, timeout, linger_s, kw, name=None) -> Job:
    job_dir = Path(job_dir) if Path(job_dir).is_absolute() else REPO / job_dir
    job_dir.mkdir(parents=True, exist_ok=True)
    for f in (J.STATUS, J.RESULT, J.LOG):
        (job_dir / f).unlink(missing_ok=True)
    cmd = ["python3", ENTRY, *map(_arg, args)]
    jid = f"training_{job_dir.name}_{uuid.uuid4().hex[:6]}"
    J.write_model(job_dir / J.JOB, J.Job(id=jid, component="training", command=cmd, params=component_args))
    c = containers.run(
        docker.from_env(), IMAGE, ["python3", "-m", "revolve_common.wrapper", "--job-dir", cpath(job_dir),
                                   "--parser", parser, "--linger-s", str(linger_s)],
        detach=True, labels={LABEL: "training", "revolve.job": jid}, name=name, **kw)
    return Job(c, job_dir, timeout, time.time())


def start_train(dataset, out, *, mode="finetune_last", base="lerobot/smolvla_base", prev=None, steps, batch_size,
                backend="local", settings=None, save_every=None, val_dataset=None, seed=1000, log_freq=10, num_workers=4,
                job_dir=None, timeout=4 * 3600.0, linger_s=0.0, network=None) -> Job:
    out = Path(out)
    job_dir = job_dir or out.parent / "jobs" / f"train_{out.name}"
    name = f"{Path(job_dir).parent.parent.name}_{Path(job_dir).name}"
    if backend == "gpu_machine":
        settings = gpu_machine_settings(settings)
    args = ["train", "--backend", backend, "--dataset", dataset, "--out", out, "--mode", mode, "--base", base,
            "--steps", steps, "--batch-size", batch_size, "--seed", seed, "--log-freq", log_freq,
            "--num-workers", num_workers, "--settings", json.dumps(settings or {}), "--job", name]
    if prev:
        args += ["--prev", prev]
    if save_every:
        args += ["--save-every", save_every]
    if val_dataset:
        args += ["--val-dataset", str(val_dataset)]
    kw = _backend_kw(backend, _base_kw(gpu=backend == "local"))
    kw["network"] = network
    return _job(job_dir, args, dict(args=list(map(str, args))), "progress:parse", timeout, linger_s, kw)


def train(dataset, out, **kw) -> dict:
    return finish(start_train(dataset, out, **kw))


def start_serve(ckpt, job_dir, network, name=None, device="cuda", port=8080, timeout=24 * 3600.0) -> Job:
    """Rosetta's policy server on `network`, which must be an internal docker network; clients reach it as
    <name>:<port>. The wrapper (HTTP :8000) reports ready + chunks; cancel or finish() stops it."""
    net = docker.from_env().networks.get(network)
    if not net.attrs.get("Internal"):
        raise ValueError(f"serve: network {network} is not internal (docker network create --internal); the server "
                         "unpickles client data")
    kw = _base_kw({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}, gpu=device.startswith("cuda"))
    kw.update(network=network, working_dir="/tmp")      # LeRobot's server writes logs/ into its cwd
    args = ["serve", "--ckpt", ckpt, "--port", port, "--device", device]
    return _job(job_dir, args, dict(args=list(map(str, args))), "progress:parse_serve", timeout, 0.0, kw,
                name=name or f"serve_{uuid.uuid4().hex[:8]}")


def stop(job: Job, timeout=20) -> dict:
    """Stops a serve job (SIGTERM -> the wrapper cancels the server) and collects it like finish()."""
    try:
        job.container.stop(timeout=timeout)
    except docker.errors.NotFound:
        pass
    job.timeout = time.time() - job.t0 + 30
    return finish(job)


def in_image(argv, gpu=False, network=None, timeout=900, env=None) -> tuple[int, str]:
    kw = _base_kw({"HF_HUB_OFFLINE": "1", **(env or {})}, gpu=gpu)
    c = containers.run(docker.from_env(), IMAGE, list(map(_arg, argv)), detach=True, labels={LABEL: "training"},
                       network=network, **({} if network else {"network_mode": "none"}), **kw)
    try:
        code = c.wait(timeout=timeout)["StatusCode"]
        return code, c.logs().decode()
    finally:
        c.remove(force=True)


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="revolve train", description="Train on a dataset in revolve-training; PROGRESS lines "
                                 "(step, loss, ETA) on stdout until the job ends. Exit 0 when the checkpoint is at --out.")
    ap.add_argument("dataset", help="a LeRobot v3.0 dataset (the dataset component's output)")
    ap.add_argument("--out", required=True, help="the checkpoint directory (under runs/)")
    ap.add_argument("--mode", default="finetune_last", help="finetune_last | from_base | finetune_recovery_only")
    ap.add_argument("--base", default="lerobot/smolvla_base")
    ap.add_argument("--prev", help="the previous checkpoint (the modes that start from it)")
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--batch-size", type=int, required=True)
    ap.add_argument("--backend", default="local", help="local | gpu_machine | modal")
    ap.add_argument("--settings", default="{}", help="the backend's settings as JSON")
    ap.add_argument("--save-every", type=int)
    ap.add_argument("--val-dataset", help="a dataset the run does not train on: its loss per checkpoint goes to train.json")
    return ap


def main(argv=None, poll_s=5.0) -> int:
    """`./revolve train`: start_train, relay its /status progress as PROGRESS lines, finish. SIGTERM or SIGINT, also while the job
    starts, stops the job (exit 143): they are held back until start_train has returned the job, so none leaves a container behind."""
    a = parser().parse_args(argv)

    def cancelled(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, cancelled)
    job, last = None, None
    try:
        signal.pthread_sigmask(signal.SIG_BLOCK, CANCEL)
        try:
            job = start_train(a.dataset, a.out, mode=a.mode, base=a.base, prev=a.prev, steps=a.steps, batch_size=a.batch_size,
                              backend=a.backend, settings=json.loads(a.settings), save_every=a.save_every, val_dataset=a.val_dataset)
        finally:
            signal.pthread_sigmask(signal.SIG_UNBLOCK, CANCEL)          # one that came meanwhile is raised here
        while True:
            job.container.reload()
            s = J.read_status(job.dir)
            cur = {k: s.progress[k] for k in RELAY if s and k in s.progress}
            if cur and cur != last:
                print("PROGRESS " + json.dumps(cur), flush=True)
                last = cur
            if job.container.status not in ("created", "running"):
                break
            time.sleep(poll_s)
    except KeyboardInterrupt:
        wall = stop(job)["wall_s"] if job else 0
        print(f"train: cancelled after {wall} s", flush=True)
        return 143
    res = finish(job)
    print(f"train: exit {res['exit']}, {res['wall_s']} s", flush=True)
    return 0 if res["exit"] == 0 else 1
