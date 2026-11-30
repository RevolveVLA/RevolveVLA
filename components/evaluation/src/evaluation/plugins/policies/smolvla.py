"""SmolVLA on the new simulator: the checkpoint is served by a policy service container (the training image: LeRobot + torch + the
GPU, `evaluation.policy_service`, started at the first `client_args` and shared by every rollout of the run; it serves the
checkpoint the pipeline resolved, the one results.json records, which is not resolved again here) and the policy client
in the sim's client container (`rollout_client --serve`, evaluation.served) builds the observation from the sim's topics and streams
the chunk's actions at 30 Hz (no blend: `actions_per_chunk` actions of each chunk are sent, then the next chunk is asked for).

Params (yaml `policy: {plugin: smolvla, ...}`): `actions_per_chunk` (executed per chunk; default the runner's `n_action_steps`, 20),
`image_size` (cameras resized to size x size; default none: the frames as the sim publishes them, 480, which the checkpoint was
trained on), `image` (the service's docker image, default $REVOLVE_TRAINING_IMAGE or revolve-training:latest), `device` (cuda),
`startup_s` (wall seconds for the service to load, 300). The observation and action vectors are the ones of the robot's contract
(`specs/robots/<robot>/contract.yaml`, evaluation.policy_contract), the one the checkpoint's dataset was built with."""
from __future__ import annotations

import atexit
import json
import os
import socket
import subprocess
import threading
import time
from pathlib import Path

from revolve_common.sim_session import REPO

from ...core.errors import EvalError
from ...core.interfaces import Policy, ResolvedCkpt
from ...core.registry import REGISTRY
from ...core.sims import sim_prefix
from ...core.task import load_task
from ...policy_contract import load as load_contract
from ...policy_wire import PolicyClient

PARAMS = ("actions_per_chunk", "image_size", "image", "device", "startup_s")
IMAGE = os.environ.get("REVOLVE_TRAINING_IMAGE", "revolve-training:latest")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Service:
    """The policy service container `name` serving `ckpt` (a path under the repo) on 127.0.0.1:`port`."""

    def __init__(self, name: str, ckpt: Path, state_dim: int, image: str = IMAGE, device: str = "cuda", repo: Path = REPO,
                 run=subprocess.run):
        self.name, self.ckpt, self.state_dim, self.image, self.device, self.repo, self.run = name, ckpt, state_dim, image, device, repo, run
        self.port = free_port()
        self.url = f"http://127.0.0.1:{self.port}"

    def argv(self) -> list[str]:
        r, hf = self.repo, self.repo / "cache" / "hf"
        return ["docker", "run", "-d", "--name", self.name, "--network", "host", "--gpus", "all", "--shm-size", "2g",
                "-u", f"{os.getuid()}:{os.getgid()}", "-w", "/repo",
                "-e", "HOME=/tmp", "-e", "USER=revolve", "-e", "HF_HOME=/hf", "-e", "HF_HUB_OFFLINE=1", "-e", "PYTHONDONTWRITEBYTECODE=1",
                "-e", "PYTHONPATH=/repo/common:/repo/components/evaluation/src", "-v", f"{r}:/repo:ro", "-v", f"{hf}:/hf",
                self.image, "python", "-m", "evaluation.policy_service", "--ckpt", f"/repo/{self.ckpt.relative_to(r)}",
                "--port", str(self.port), "--device", self.device, "--state-dim", str(self.state_dim)]

    def running(self) -> bool:
        r = self.run(["docker", "inspect", "-f", "{{.State.Running}}", self.name], capture_output=True, text=True)
        return r.stdout.strip() == "true"

    def logs(self) -> str:
        r = self.run(["docker", "logs", "--tail", "30", self.name], capture_output=True, text=True)
        return (r.stdout + r.stderr).strip()

    def start(self, timeout_s: float, client=None, sleep=time.sleep) -> dict:
        """`docker run` and wait for the model to be loaded and warm -> its /health. EvalError (with the container's log)
        otherwise. The container is not started with --rm, so the log of one that crashed is still there to read; `stop`
        removes it. A container of this name left by an earlier run is removed first."""
        (self.repo / "cache" / "hf").mkdir(parents=True, exist_ok=True)
        self.stop()
        r = self.run(self.argv(), capture_output=True, text=True)
        if r.returncode:
            raise EvalError(f"policy service: docker run failed: {r.stderr.strip()[:500]}")
        client, end = client or PolicyClient(self.url, 5.0), time.monotonic() + timeout_s
        while True:
            try:
                if (health := client.health()).get("ready"):
                    return health
            except OSError:
                pass
            if not self.running():
                log = self.logs()
                self.stop()
                raise EvalError(f"policy service {self.name} exited:\n{log}")
            if time.monotonic() > end:
                log = self.logs()
                self.stop()
                raise EvalError(f"policy service {self.name}: not ready after {timeout_s:.0f} s:\n{log}")
            sleep(1.0)

    def stop(self) -> None:
        self.run(["docker", "rm", "-f", self.name], capture_output=True)


@REGISTRY.register("policy", "smolvla")
class SmolVLA(Policy):
    name = "smolvla"

    def __init__(self, spec, params):
        if unknown := sorted(set(params) - set(PARAMS)):
            raise EvalError(f"policy smolvla: unknown parameters {unknown} (known: {list(PARAMS)})")
        self.spec, self.params = spec, dict(params)
        self.lock, self.service, self.starting = threading.Lock(), None, None

    # ---- seam: what the CPU tests replace
    def new_service(self, ckpt: Path, state_dim: int) -> Service:
        return Service(f"{sim_prefix(self.spec)}-policy", ckpt, state_dim, self.params.get("image", IMAGE),
                       self.params.get("device", "cuda"))

    # ----
    def contract(self):
        try:
            return load_contract(self.spec.train.robot, self.spec.root / "specs")
        except ValueError as e:
            raise EvalError(f"policy smolvla: {e}") from e

    def url(self, ckpt: ResolvedCkpt | None) -> str:
        """The url of the service of `ckpt` (the pipeline's resolved checkpoint); it is started by the first caller (one per
        policy, shared by the run's rollouts)."""
        with self.lock:
            if self.service is None:
                if ckpt is None:
                    raise EvalError("policy smolvla: needs a `ckpt:`")
                contract = self.contract()
                service = self.new_service(Path(ckpt.path), contract.state_dim)
                atexit.register(service.stop)
                self.starting = service
                try:
                    health = service.start(float(self.params.get("startup_s", 300)))
                finally:
                    self.starting = None
                if problem := contract.fit(health):
                    service.stop()
                    raise EvalError(f"policy smolvla: checkpoint {service.ckpt.name} does not fit the contract of robot "
                                    f"{contract.robot}: {problem} (train it on a dataset v2 of this robot)")
                self.service = service
            return self.service.url

    def client_args(self, item, ckpt):
        per_chunk = int(self.params.get("actions_per_chunk") or self.spec.runner.n_action_steps)
        task = load_task(self.spec.train.task, self.spec.root)
        if task is None:
            raise EvalError(f"policy smolvla: no task {self.spec.train.task!r} under {self.spec.root / 'specs' / 'tasks'}")
        serve = {"url": self.url(ckpt), "prompt": task.prompt, "robot": self.spec.train.robot, "actions_per_chunk": per_chunk,
                 "image_size": self.params.get("image_size")}
        return ["--serve", json.dumps(serve)]

    def close(self) -> None:
        if starting := self.starting:                   # a start still waiting for the model holds the lock: removing its
            starting.stop()                             # container ends that wait (start raises: the run is being aborted)
        with self.lock:
            service, self.service = self.service, None
        if service:
            service.stop()

    stop = close                                    # an aborted run removes the service as a finished one does
