"""Plugin interfaces (small, one job each) and the value objects they exchange.

Constructor convention (REGISTRY.create): CkptSource, TrainingSource, Rollout, Policy and Judge take `(spec: EvalSpec, params: Mapping)`,
the params being their yaml block's free-form keys; EvalSet takes `(spec)`. Configs are datagen's `Config` (sampled
dims) and `Result` (ok / reason) value objects."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

from datagen.core.interfaces import Config, Result

from .spec import RunnerSpec, SetSpec

if TYPE_CHECKING:
    from revolve_common.specs import Task


@dataclass(frozen=True)
class ResolvedCkpt:
    """A checkpoint ready to serve: a dir under runs/, where it came from (source, repo, commit, hashes, ...)."""
    path: str
    origin: Mapping[str, Any] | str


@dataclass(frozen=True)
class EvalItem:
    """One evaluation config: the scene instance the policy starts from (`scene.yaml`) and, for a training config, the
    episodes datagen recorded on it (its manifest.json entries, paths made absolute: `bag`, `result`, `scene`)."""
    config: Config
    scene: Path
    episodes: tuple[Mapping[str, Any], ...] = ()


@dataclass(frozen=True)
class Built:
    """An eval set ready to roll out: its items and the verdicts of its checks by check name."""
    items: Sequence[EvalItem]
    checks: Mapping[str, Result] = field(default_factory=dict)


@dataclass(frozen=True)
class Verdict:
    passed: bool
    detail: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TrainingRun:
    """The run the policy was trained on: its state file (for messages; scene paths in it are relative to its dir), its
    state in datagen's shape (`{spec_hash, splits: {<split>: {sampled, used, rejected}}}`; None = no state: sampled-only)
    and its recorded episodes by seed (datagen manifest.json `episodes`, paths absolute; empty without a manifest)."""
    path: Path
    data: Mapping[str, Any] | None
    episodes: Mapping[int, Sequence[Mapping[str, Any]]] = field(default_factory=dict)


class TrainingSource(ABC):
    @abstractmethod
    def load(self, root: Path) -> TrainingRun:
        """The training run, read in memory (never written); `root` = what the spec's relative paths are relative to."""


class CkptSource(ABC):
    @abstractmethod
    def resolve(self) -> ResolvedCkpt:
        """Make the checkpoint available (download, ...) under the spec's root / runs/ and say where it is."""


class EvalSet(ABC):
    @abstractmethod
    def build(self, spec: SetSpec, out: Path, workers: int, abort: Callable[[], None] | None = None) -> Built:
        """The set's configs + scene instances (written under `<out>/<spec.name>/`) and its checks; resumable (state in
        `<out>/<spec.name>/state.json`). `abort()` stops what the build's workers started when it fails or is interrupted."""


class Policy(ABC):
    name: str
    needs_ckpt: bool = True         # False: the policy brings its own actions (the oracle replays the expert's)
    client_only: bool = False       # True: no policy server container, the client side produces the actions

    def client_args(self, item: EvalItem, ckpt: ResolvedCkpt | None) -> list[str]:
        """The command line arguments of the policy client (rollout_client.py) for the scene `item`. Called for every
        config before any rollout: raise an EvalError for a config the policy cannot run. `ckpt` = the run's checkpoint as
        the pipeline resolved it once (the one results.json records; None for a policy that needs none): a policy that
        serves a checkpoint serves this one and never resolves its own."""
        return []

    def plan(self, item: EvalItem) -> Result:
        """Host side, once per config before its first rollout: make what the client needs for `item` (the expert: its
        generator's `plan` step). A failed Result makes the config's tries stack errors with its reason. Default: nothing."""
        return Result()

    def stop(self) -> None:
        """The run is being aborted: remove what `plan` started (the expert: its generator's plan containers)."""

    def close(self) -> None:
        """The rollouts are over: stop what the policy started (a policy service)."""


class Rollout(ABC):
    @abstractmethod
    def run(self, item: EvalItem, out: Path, *, seed: int, runner: RunnerSpec, policy: Policy,
            ckpt: ResolvedCkpt | None, gui: bool = False) -> dict:
        """One episode of the policy from the scene instance `item.scene` into `out` (a retry is a new episode from the
        start: no state is restored); the rollout record (a JSON dict: passed, phases, failed_phase, reason, error, ...)."""

    def validate(self, policy: Policy) -> None:
        """Raise a SpecError when this rollout cannot run `policy` (checked before anything runs)."""

    def begin(self, items: Sequence[EvalItem]) -> None:
        """The configs about to run (before the first `run`): a rollout that shares one sim between configs counts them."""

    def release(self, item: EvalItem) -> None:
        """The rollouts of the config `item` are over: free what `run` kept for it (the sim of its scene instance)."""

    def idle(self) -> None:
        """The calling worker slot has no rollout left to run (or ends): free the sim it kept (a rollout that keeps a sim per slot)."""

    def stop(self) -> None:
        """The run is being aborted: start nothing more."""

    def default_workers(self, policy: Policy) -> int:
        """Rollouts to run at a time when the spec sets no `run.workers`."""
        return 1


def try_record(seed: int, item: EvalItem, out: Path, policy: Policy, ckpt: ResolvedCkpt | None, **fields) -> dict:
    """A rollout record (Rollout.run): which try (seed, dir, policy, ckpt, scene), then the episode's `fields`."""
    return dict(seed=seed, dir=str(out), policy=policy.name, ckpt=ckpt.path if ckpt else None, scene=str(item.scene),
                **fields)


def failed_record(seed: int, item: EvalItem, out: Path, policy: Policy, ckpt: ResolvedCkpt | None, error: str) -> dict:
    """The record of a try with no verdict (a stack error): no episode ran to its end, `error` says why."""
    return try_record(seed, item, out, policy, ckpt, episode=None, phases=None, failed_phase=None, reason=None,
                      passed=False, notes=None, error=error)


class Follow(ABC):
    """Work that follows the rollouts on the same worker slots (a recovery of their failures): after a config's rollouts are
    committed it gives tasks that a slot runs when no rollout is pending."""

    @abstractmethod
    def after(self, set_name: str, entries: Mapping[str, Mapping]) -> Sequence[Callable[[], None]]:
        """The tasks of the committed rollouts `entries` (results.json entries by key; also the ones of an earlier run: what
        it already took is not taken again) and of what an earlier run left unfinished."""

    def flush(self) -> None:
        """The rollout walk of a set is over: write what is kept and free what the tasks used."""

    def check(self) -> bool:
        """Judge what the tasks made (False: the `recover` stage fails)."""
        return True

    def report(self) -> str:
        """Markdown appended to the evaluation's report.md ('' for none)."""
        return ""

    def stop(self) -> None:
        """The run is being aborted: stop what running tasks started."""


class Judge(ABC):
    @abstractmethod
    def score(self, record: Mapping[str, Any], rollout_dir: Path, task: Task | None) -> Verdict:
        """The success verdict of one rollout: its record, its dir and the training spec's task (None when its
        task.yaml is not found)."""
