"""expert moveit_correct: the correcting MoveIt expert (datagen's plugins/moveit/correct.py) taking over from a mistake where the
robot is: hold and open the hand, back off without the planner, regrasp from here, finish; never an empty pull. Unlike
moveit_takeover it also says whether the episode is worth keeping (`dropped`). Params: `backoff_m` (0.06), `planning_s` (30: wall
time one takeover may spend planning), `keep_fold_drive` (false: a clip that had to fold and drive to reach the handle is
dropped), `repo` (the repo as the client container sees it)."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from datagen.core.spec import SpecError
from revolve_common import specs

from ...core.interfaces import LiveContext
from ...core.registry import REGISTRY
from .moveit_takeover import max_delta_action

EXPERT = "moveit_correct_v1"
NUMBERS, FLAGS = ("backoff_m", "planning_s"), ("keep_fold_drive",)
PARAMS = (*NUMBERS, *FLAGS, "repo")


@REGISTRY.register("expert", "moveit_correct")
class MoveItCorrect:
    judges_clips = True             # `takeover` says `dropped`; one that raises is dropped too (plugins/live/dagger.py)
    hands_back = False              # it takes the task to its end: no `live.handback`

    def __init__(self, spec, params: Mapping[str, Any]):
        from datagen.plugins.moveit.correct import CORRECTORS
        if unknown := sorted(set(params) - set(PARAMS)):
            raise SpecError(f"live.expert.{unknown[0]}: unknown key (allowed: {', '.join(PARAMS)})")
        for key in NUMBERS:
            v = params.get(key, 1.0)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or v <= 0:
                raise SpecError(f"live.expert.{key}: expected a number > 0, got {v!r}")
        for key in FLAGS:
            if not isinstance(v := params.get(key, False), bool):
                raise SpecError(f"live.expert.{key}: expected true/false, got {v!r}")
        if spec.task not in CORRECTORS:
            raise SpecError(f"live.expert moveit_correct: it has an expert for {sorted(CORRECTORS)}, not for task {spec.task!r}")
        self.repo = Path(params["repo"]) if "repo" in params else specs.REPO_SPECS.parent
        self.params = {**{k: float(params[k]) for k in NUMBERS if k in params}, **{k: params[k] for k in FLAGS if k in params}}
        self.expert = None

    def prepare(self, ctx: LiveContext) -> None:
        from datagen.plugins.moveit import correct
        self.expert = correct.build(ctx.client, ctx.instance, ctx.task, ctx.robot, self.repo, **self.params)

    def takeover(self, ctx: LiveContext, why: str) -> Mapping[str, Any]:
        notes, dropped = self.expert.correct(stop=ctx.stop)
        return {"expert": EXPERT, "notes": notes, "max_delta_action": max_delta_action(notes), "dropped": dropped,
                "commanded_sim_t": self.expert.io.commanded_t}
