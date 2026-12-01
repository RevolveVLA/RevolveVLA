# evaluation

Evaluation measures how often a policy completes its task in the simulator. It draws scene instances (a scene with
the robot's start and the randomised values filled in) from the datagen spec the policy was trained on: new ones the
policy has never seen, and some it was trained on. It runs the policy on each one, and the simulator's evaluator
scores every episode as passed or failed. It is the last stage of the loop the manager drives (datagen, dataset,
training, evaluation).

## Inputs

| Input | Comes from | Format |
|---|---|---|
| Eval spec | written by hand; examples in `specs/eval/` | YAML: `train`, `out`, `sets`, and optionally `training`, `train_manifest`, `policy`, `ckpt`, `judge`, `rollout`, `rollouts`, `retries`, `runner`, `run` |
| Training spec | the datagen spec named by `train:`, e.g. `specs/datagen/smoke_v2.yaml` | datagen YAML: task, robot, randomiser ranges, validators, splits |
| Training run | datagen, at `<training out>/state.json` and `manifest.json` | the configs datagen used and the episodes it recorded. The `train` set and the `oracle` policy need it. Without it, held-out instances are checked against configs drawn again from the training spec, and the check says so |
| Checkpoint | training: `ckpt: {source: local, path: runs/...}` or `{source: hf, repo: org/name, revision, subfolder}` | a model folder (`config.json`, `model.safetensors`, the processors). Only the `smolvla` policy uses one. Local paths must be under `runs/` |
| Robot contract | `specs/robots/<robot>/contract.yaml`, the file the checkpoint's dataset was built with | the `smolvla` policy reads the camera names, the state and the action layout from it. Only `mobile_panda` has safety limits so far |
| Task, scene and robot specs | `specs/tasks/`, `specs/scenes/`, `specs/robots/`, through the training spec | the task's limits (time budget, phase timeouts) and what the evaluator checks |
| Simulator | `./revolve build simulator`, the `revolve-simulator` image, the scene assets, a GPU | needed by the `rollout` stage only. The `automoma` expert's plan step also needs the `revolve-datagen` image |
| Training image | `./revolve build training`, the `revolve-training` image, `cache/hf/` (the SmolVLM2 weights) | the `smolvla` policy runs its policy service in it, on the GPU, offline |

Relative paths in the spec are relative to the repo root, wherever the command runs from. The policies are `oracle`
(replays the actions of a passed datagen episode on the same instance), `expert` (runs the training spec's datagen
generator live, after its plan step on each config) and `smolvla` (runs a trained checkpoint, below).

`smolvla` starts one policy service container from the training image when the rollout stage begins (`evaluation.policy_service`:
LeRobot with the checkpoint's own processors, one HTTP endpoint on 127.0.0.1, one model for the whole run). In each rollout the
policy client, in the client container beside the sim, builds the observation from the sim's topics (the contract's three
cameras, odometry twist and joint states), asks the service for a chunk, and streams the first `runner.n_action_steps` actions
of it at 30 Hz on sim time as the oracle's actions go out (a `joint_trajectory` per controller and `cmd_vel`). It asks for the
next chunk when those are sent, while the sim keeps running. Its params are `actions_per_chunk`, `image_size`, `image`, `device`
and `startup_s` (see the file's docstring). The service starts after the runner is checked against the checkpoint's chunk
size, and a checkpoint whose cameras or vector sizes differ from the contract is refused with a clear message before any
rollout. If the container crashes while loading, its log is in the error. The service is removed when the rollout stage
ends, fails or is interrupted.

## Outputs

| Output | Lands in | Read by |
|---|---|---|
| Held-out scene instances | `<out>/<set>/scene_<seed>/scene.yaml` | the rollouts, as the sim's scene |
| Held-out set state | `<out>/<set>/state.json`, held-out sets only | evaluation itself, to resume a run |
| Sim output per config | `<out>/<set>/<seed>_sim/`: `episode_<n>.json` results and `episode_<n>_bag/` bags | anyone debugging a rollout |
| One try | `<out>/<set>/<seed>_r<i>/`, retries in `retry_<j>/`: `episode.json` (a served policy adds its steps, chunks and inference rate), `rollout.json`, `client.log` | `results.json` collects them |
| Results | `<out>/results.json`: the spec hash, the checkpoint, every try with its verdict, failed phase and why it ended | the `report` stage, a resumed run |
| Summary | `<out>/summary.json`, written after the rollout and report stages (below) | the manager |
| Report | `<out>/report.md` | people |
| Progress | stdout lines `PROGRESS {json}` per set | the manager's job wrapper |
| Expert plan (automoma) | `plan.json` beside the instance, log in `<out>/logs/scene_<seed>.plan.log` | the expert's generator |

The summary is small: `spec_hash`, `policy`, `checkpoint` (`id` = the first 12 hex digits of the weights' sha256, which
training's `train.json` also holds; `path`; `origin`), `complete` (every set has all its rollouts), then per spec set (a set
with no rollout yet shows 0) `rollouts` done of `expected` (`count` x `rollouts`), `complete`, `first_try_pass_rate` (the
headline: the policy alone), `pass_rate_with_retries`, the two counts and `stack_errors`, and `seeds`. `all` pools the sets.
Each row of `seeds` has `seed`, `rollout` (the try's folder name), `first_try_passed`, `outcome` (the final verdict: `pass`,
`fail` or `error`), `failed_phase` and `reason` (how the last try ended: `success`, `timeout_s`, `budget_s`, `while`,
`sanity`, `reset`, `wall_limit`, `stack_error`), `tries`, `error`, `bag`, and `chunks` and `inference` (how fast a served
policy was answered on the last try, as its `episode.json` has them; null for a policy that measured none). A run that is
interrupted or runs one `--set` still writes the whole file, so check `complete`.

## Spec (`specs/eval/*.yaml`)
Required: `train` (the training datagen spec), `out` (inside runs/), `sets` (`heldout: {count, sampler, pool, min_distance}`,
`train: {from: train, count}`). Optional: `training` (`datagen`, default: reads the training run's `state.json` + `manifest.json`),
`policy` (`oracle` replays a training bag's actions, `expert` runs the training spec's generator closed loop, `smolvla` serves a
checkpoint, reading its cameras and its state and action layout from the robot's `contract.yaml`), `ckpt` (`local` path or `hf` repo[@revision][/subfolder]),
`judge: {criterion: c0}`, `rollout` (`sim`, or `fake` for tests; params `record`, `wall_s`, `ready_s`, `infra_retries`, `lead_s`),
`rollouts` per config, `retries` (new episode from the start), `runner` (policy runner chunking), `run: {workers, headless, reset}` (`reset: relaunch` = a sim per config, the default; `warm` = a sim per worker slot for the configs of a world (up to `workers` sims per world), the
robot is driven to each config's `robot_start` after the reset, a miss falls back to a sim of its own; the record's `reset` says which),
`recovery: {spec: specs/recovery/<x>.yaml, enabled: true}` (couples the recovery component, below).
Plugins live under `src/evaluation/plugins/<kinds>/`.

## Coupled recovery (`recovery:`)
With an enabled `recovery:` the recovery component's spec runs inside the evaluation (default: absent, nothing changes). Its `live`
recorder (DAgger) wraps the policy of the rollouts (the sets `from.sets` of that spec, default the ones that are not held-out; the
leakage guard applies) and its `phases` (phase-wise recovery of the failed tries) become jobs that the evaluation's worker slots run
once no rollout is pending: as a config's rollouts are committed their failures are scanned and the quota picks the jobs, so
rollouts and jobs never run on more than `run.workers` sims together (a slot's rollout sim is closed when it moves to jobs). The
recovery spec may have both `phases` and `live`; `run` (workers, reset, headless) is this spec's. Output in `<out>/recovery/` (state,
manifest, report.md; the takeover sidecars sit next to the episode results) and a `## Recovery` section in report.md that shows the
policy-alone successes apart from the takeovers'. Stage `recover` takes what the rollouts left (committed rollouts not scanned yet,
unfinished jobs) and judges it: exit 1 when the recovery's check fails. Example: `specs/eval/fridge_recovery.yaml`.

## Run
```
./revolve evaluate <spec.yaml> [sample|check|rollout|recover|report|all] [--set S] [--workers N] [--gui|--headless] [--dry-run]

./revolve evaluate specs/eval/smoke_v2.yaml sample              # draw the scene instances of every set
./revolve evaluate specs/eval/smoke_v2.yaml all --set train     # every stage of this spec, train set
./revolve evaluate specs/eval/smoke_v2.yaml all --dry-run       # print the plan; nothing is built or written
./revolve evaluate specs/eval/smoke_v2.yaml rollout --set train --workers 2 --headless   # flags over run:
./revolve evaluate specs/eval/fridge_panda_v2.yaml all --set heldout   # a trained checkpoint (runs/ckpts/fridge_panda_v2)
```

The smoke spec uses the oracle, which replays the episodes datagen recorded on the train set's instances, so its full
run is `all --set train` (after `./revolve datagen specs/datagen/smoke_v2.yaml`). Held-out instances have no recorded
episode, so the run refuses the oracle there before any rollout; the expert can run them.

The `fridge_panda_v2` spec runs `smolvla` on a checkpoint that `components/training/launch.py` wrote from a dataset v2 of
the same training spec. Copy or point the spec's `ckpt.path` at that folder, under `runs/`. The run starts one sim per
config, so it needs `--workers 1` on one GPU (the spec's default) and the policy service holds about 3 GB of GPU memory.

A re-run of the same command resumes from `<out>/results.json`. A changed spec refuses an existing `out`, and so does
a checkpoint with new contents at the same path. `--dry-run` creates the run's plugins, so it refuses an unknown
plugin, bad plugin params and a recovery spec it cannot load. It does not build the sets, so it cannot tell whether the
policy can run each config; the real run checks that for every config before its first rollout. The expert plans each
config once, before its first rollout.

Exit codes: 0 done, 1 a failed check or an error, 2 an invalid spec (an unknown plugin or bad plugin params included),
128 + n when stopped by signal n. A stopped run removes its containers and keeps its results, so the same command
resumes it.

## Test

```
./revolve test evaluation                              # CPU only: unit and system tests with fake plugins, about 40 s
EVAL_GPU=1 ./revolve test evaluation -- -k sim_rollout_gpu   # the expert on the real simulator, about 1 min
EVAL_GPU=1 EVAL_SMOLVLA_CKPT=runs/ckpts/<name> ./revolve test evaluation -- -k served_gpu   # a trained checkpoint, a few minutes
```

The GPU tests need Docker, a GPU, `./revolve build simulator` and the scene's assets. The expert test runs one held-out
config twice with the `moveit` expert, expects both rollouts to pass, and checks that its own containers are gone afterwards.
The served test also needs `./revolve build training` and a checkpoint trained on a dataset v2 of `mobile_panda`. It runs one
held-out config twice, expects each rollout to reach a verdict (a pass is not required) with finite commands, a bag and a
measured inference rate, checks `summary.json`, and checks that the policy service and the sims are gone.

## Files

- `src/evaluation/cli.py`: the command line and which plugins each stage creates.
- `src/evaluation/core/pipeline.py`: the stages and the resume rules.
- `src/evaluation/plugins/`: the sets, training sources, policies, checkpoint sources, rollouts and judges, one folder
  per kind.
- `src/evaluation/rollout_client.py`: what runs in the client container beside the sim for each episode.
- `src/evaluation/served.py`, `policy_contract.py`, `policy_wire.py`, `policy_service.py`: the served checkpoint's client, the
  contract it reads, the wire format and the service in the training image.
- `src/evaluation/plugins/policies/smolvla.py`: starts and stops the policy service.

The simulator side of an episode (start, result file, faults) is in `components/datagen/DATAGEN-v2.md`, section 4.
