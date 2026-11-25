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
| Checkpoint | training: `ckpt: {source: local, path: runs/...}` or `{source: hf, repo: org/name, revision, subfolder}` | a model folder. Only the `smolvla` policy uses one, and it cannot run on the new simulator yet |
| Task, scene and robot specs | `specs/tasks/`, `specs/scenes/`, `specs/robots/`, through the training spec | the task's limits (time budget, phase timeouts) and what the evaluator checks |
| Simulator | `./revolve build simulator`, the `revolve-simulator` image, the scene assets, a GPU | needed by the `rollout` stage only. The `automoma` expert's plan step also needs the `revolve-datagen` image |

Relative paths in the spec are relative to the repo root, wherever the command runs from. The policies are `oracle`
(replays the actions of a passed datagen episode on the same instance), `expert` (runs the training spec's datagen
generator live, after its plan step on each config) and `smolvla` (serves a checkpoint; the sim rollout refuses it for
now).

## Outputs

| Output | Lands in | Read by |
|---|---|---|
| Held-out scene instances | `<out>/<set>/scene_<seed>/scene.yaml` | the rollouts, as the sim's scene |
| Held-out set state | `<out>/<set>/state.json`, held-out sets only | evaluation itself, to resume a run |
| Sim output per config | `<out>/<set>/<seed>_sim/`: `episode_<n>.json` results and `episode_<n>_bag/` bags | anyone debugging a rollout |
| One try | `<out>/<set>/<seed>_r<i>/`, retries in `retry_<j>/`: `episode.json`, `rollout.json`, `client.log` | `results.json` collects them |
| Results | `<out>/results.json`: the spec hash, the checkpoint, every try with its verdict, failed phase and why it ended | the `report` stage, a resumed run |
| Report | `<out>/report.md` | people |
| Progress | stdout lines `PROGRESS {json}` per set | the manager's job wrapper |
| Expert plan (automoma) | `plan.json` beside the instance, log in `<out>/logs/scene_<seed>.plan.log` | the expert's generator |

## Run

```
./revolve evaluate specs/eval/smoke_v2.yaml sample              # draw the scene instances of every set
./revolve evaluate specs/eval/smoke_v2.yaml all --set train     # every stage (sample, check, rollout, report), train set
./revolve evaluate specs/eval/smoke_v2.yaml all --dry-run       # print the plan; nothing is built or written
./revolve evaluate specs/eval/smoke_v2.yaml rollout --set train --workers 2 --headless   # flags over run:
```

The smoke spec uses the oracle, which replays the episodes datagen recorded on the train set's instances, so its full
run is `all --set train` (after `./revolve datagen specs/datagen/smoke_v2.yaml`). Held-out instances have no recorded
episode, so the run refuses the oracle there before any rollout; the expert can run them.

A re-run of the same command resumes from `<out>/results.json`. A changed spec refuses an existing `out`, and so does
a checkpoint with new contents at the same path. `--dry-run` creates the run's plugins, so it refuses an unknown
plugin, bad plugin params and a policy the rollout cannot run. It does not build the sets, so it cannot tell whether the
policy can run each config; the real run checks that for every config before its first rollout. The expert plans each
config once, before its first rollout.

Exit codes: 0 done, 1 a failed check or an error, 2 an invalid spec (an unknown plugin or bad plugin params included),
128 + n when stopped by signal n. A stopped run removes its containers and keeps its results, so the same command
resumes it.

## Test

```
./revolve test evaluation                              # CPU only: unit and system tests with fake plugins, about 35 s
EVAL_GPU=1 ./revolve test evaluation -- -k gpu         # the expert on the real simulator, about 1 min
```

The GPU test needs Docker, a GPU, `./revolve build simulator` and the scene's assets. It runs one held-out config twice
with the `moveit` expert, expects both rollouts to pass, and checks that its own containers are gone afterwards.

## Files

- `src/evaluation/cli.py`: the command line and which plugins each stage creates.
- `src/evaluation/core/pipeline.py`: the four stages and the resume rules.
- `src/evaluation/plugins/`: the sets, training sources, policies, checkpoint sources, rollouts and judges, one folder
  per kind.
- `src/evaluation/rollout_client.py`: what runs in the client container beside the sim for each episode.

The simulator side of an episode (start, result file, faults) is in `components/datagen/DATAGEN-v2.md`, section 4.
