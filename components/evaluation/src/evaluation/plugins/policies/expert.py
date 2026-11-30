"""The training spec's datagen generator as a closed-loop policy (the stack proof): the generator that made the training
episodes (e.g. `moveit`) runs in the policy client container on the sim's domain and drives the episode from the scene
instance, through the same controller interfaces a policy uses. Nothing is replayed: no bag, no checkpoint.

As in datagen, the generator's host-side `plan` step runs on each config before its first rollout (`automoma`: the planner
run that leaves `plan.json` beside the instance; held-out instances have none yet). The generator is created with the
policy, so a task or robot it does not support is refused before anything runs. It gets the training spec with this eval's
absolute `out` in place of the training run's: what the plan step writes (its log) and the containers it starts (`stop`
removes them) belong to the eval run, never to the training run."""
from __future__ import annotations

import dataclasses
import json

from datagen.core import registry
from datagen.core.naming import container_prefix

from ...core.errors import EvalError
from ...core.interfaces import Policy
from ...core.registry import REGISTRY


@REGISTRY.register("policy", "expert")
class Expert(Policy):
    name = "expert"
    needs_ckpt = False
    client_only = True

    def __init__(self, spec, params):
        if params:
            raise EvalError(f"policy expert: takes no parameters, got {sorted(params)}")
        self.spec = spec
        g = spec.train.generator
        self.train = dataclasses.replace(spec.train, out=spec.out)
        self.generator = registry.create("generator", g.plugin, self.train, g.params)

    def plan(self, item):
        return self.generator.plan(item.scene, self.train.task, self.train.robot)

    def stop(self):
        from revolve_common.sim_session import stop_sims
        stop_sims(container_prefix(self.train.out))

    def client_args(self, item, ckpt):
        return ["--spec", json.dumps(self.spec.train.raw), "--instance", str(item.scene)]
