# manager

The manager runs the experiment loop: datagen, training and evaluation, then recovery, a recipe, a dataset, training and
evaluation again, turn after turn, until the held-out success rate says stop or the turns run out. It drives the other
components through their own commands (`./revolve datagen|recover|recipe|dataset|train|evaluate`), watches each step,
retries it once, and can resume after a crash.

## Inputs

| Input | Comes from | Format |
|---|---|---|
| Experiment spec | `specs/experiments/<exp>.yaml` (example: `fridge_panda_v2.yaml`) | names the component specs of the loop, plus `training`, `max_turns`, `stop`, `stall_timeout_s` (below) |
| Component specs | the paths the experiment names: `datagen`, `eval.spec`, `recovery.phases`, `recovery.dagger`, `recipe` | the specs `./revolve datagen`, `evaluate`, `recover` and `recipe` take. Used as templates: each run gets its own `out` and checkpoint |
| Host | the repo's `.venv`, Docker, the images of the components that run in them | the manager itself needs no image; the steps need what their commands need (simulator, dataset, training) |
| Environment | your shell | `REVOLVE_GPU_PREFLIGHT=0` skips the GPU checks; `REVOLVE_GPU_MACHINE_HOST` is the `gpu_machine` training backend's host |

```yaml
name: fridge_panda_v2            # = the file name
max_turns: 3                     # the pass limit
datagen: specs/datagen/fridge_panda_v2.yaml            # needs a `converter:` and a `train` split
eval:
  spec: specs/eval/fridge_smolvla_v2.yaml
  heldout: [heldout]             # the eval sets the success rate is taken on (never trained on); the others are mined
recovery:                        # both optional
  phases: specs/recovery/fridge_smolvla_phases.yaml    # phase-wise, on the failures of the previous checkpoint's evaluation
  dagger: specs/recovery/fridge_smolvla_dagger.yaml    # the previous checkpoint rolled out under the recorder
  quota: specs                                         # per phase, what the two record: their own quota | recipe (below)
  fill: {max_rounds: 3}                                # DAgger runs again while short; needs quota: recipe (below; default: once)
recipe: specs/recipes/fridge_loop.yaml                 # the data of each round; needs a `train` split
training: {mode: finetune_last, steps: 2000, batch_size: 16, backend: gpu_machine, settings: {scratch: ~/revolve_scratch}}
stop:                            # optional; default: every held-out rollout passes on its first try
  any:                           # or `all`
    - {metric: heldout.success_rate, ge: 0.8, for_turns: 2}                       # ge gt le lt; metric: heldout.success_rate[_with_retries]
    - {metric: heldout.success_rate, plateau: {patience: 1, min_delta: 0.05}}     # no gain of more than min_delta for `patience` turns
stall_timeout_s: 1800
```

**Recovery quotas.** With `recovery.quota: recipe` the amounts are written once, in the recipe: the `take` of its `recovery`
sources of a kind (two add up) becomes the quota of that kind's spec (`phases.quota`, `live.quota`), 0 for a phase of the task it
does not list. A `take` that is `all` or one number (for the whole source, or for a phase) leaves the spec's own quota. It needs
`unit: episodes` and a source of each kind that has a recovery spec. With `specs` (default) `./revolve validate` and `run` warn where
the recipe takes more of a phase than the spec's quota records.

**Filling what is short.** With `recovery.fill: {max_rounds: n}` the `dagger` step counts, per phase, the passed episodes its run
recorded against what the recipe takes, and runs again for the missing ones, up to `n` runs a turn. An extra round (`r` >= 2) is
`turn_k/recovery_dagger_r<r>`: the same `kind: sampled` sets of the evaluation on new scenes (seeds above every eval set and
training split; `sobol` / `lhs` sets are drawn `random`, as their points repeat from pool to pool). It stops early when a round
added nothing to any phase that was short: a full phase gets no takeover, so a policy that always fails there never reaches the
next one. The recipe reads all rounds; a resume never runs a finished one again. Phase-wise recovery is bounded by the failures
there are and is not repeated. It needs `quota: recipe`, a `dagger` spec, a number per phase in the recipe and a `kind: sampled`
set the DAgger spec mines.

`training` is what `./revolve train` takes (`mode`, `base`, `steps`, `batch_size`, `backend`, `settings`, `save_every`). The loop
supplies the dataset, `--prev` (the previous checkpoint) and `--val-dataset` (the round's `val` split, when it has one). Turn 0 has
demonstrations only, so `finetune_recovery_only` trains turn 0 as `finetune_last` (from the base model) and turns k as configured.

## The loop

| Turn | Steps |
|---|---|
| 0 | `datagen` (its converter makes `datasets/train`), `train`, `eval_heldout`, `eval_mined` |
| k | `recover` (phase-wise recovery, `collect` + `run`, on turn k-1's evaluation), `dagger` (`recover live`, turn k-1's checkpoint), `recipe` (`materialise`), `dataset` (`convert --selection --split train` and `val`), `train` (mode as configured, from turn k-1's checkpoint), `eval_heldout`, `eval_mined` |

`eval_heldout` evaluates the new checkpoint on the `eval.heldout` sets, `eval_mined` on the spec's other sets (what the recovery and
the recipe's `rollouts` source read). A step with nothing to do is skipped: no `recovery.phases` / `recovery.dagger`, `eval_mined`
when no turn follows or nothing reads it. After each turn's `eval_heldout` the `stop` conditions are checked (stop reason
`condition`, the met ones in `stop_condition`), then `max_turns` (`max_turns`).

Each turn's runs get their own paths (`runs/<exp>/turn_<k>/`): the specs below are the templates with the runs bound in
(`manager/bind.py`; written to `turn_<k>/specs/`), the evaluation is the loop's own (no coupled `recovery:`), the recipe's
sources point at the previous evaluation, the turn's recovery runs and the datagen run, and its `exclude` is every held-out set of
the previous evaluation (also those the success rate is not taken on, which are only sampled). The sets the recovery and the
recipe's `rollouts` source mine are the evaluation's others (a training split's, or `kind: sampled`). A turn's dataset is exactly its recipe's selection (the dataset component does not take a failed
episode, so every recipe source must keep `passed: true`; only a `kind: dagger` source may set `segment: interventions`): what an earlier round's recovery contributed is in it only through the
recipe's sources. Held-out data never reaches training: the recipe's `exclude`, the recovery's own guard, and a check of the
selection (no item under a held-out set or from one of its scenes) that stops the experiment with `heldout_leak`.

## Outputs

| Output | Where it lands | Read by |
|---|---|---|
| Loop state | `runs/<exp>/state.json`, written before each step starts | the manager, when it resumes |
| Summary | `runs/<exp>/summary.json`: per turn the step states, held-out and mined results and success rates, the recovery's episodes and the jobs it could not run (they do not stop the loop); with `recovery.quota: recipe`, `asked`: per source and phase the episodes asked and recorded, and why they are short (`max_rounds`, `nothing new in a round`, `not filled`; also in `status`); dataset size, final loss; the stop reason | you |
| Turn data | `runs/<exp>/datagen/`, `turn_<k>/{specs,recovery_phases,recovery_dagger,recipe,dataset,dataset_val,ckpt,eval}/` | the next step |
| Step records | `runs/<exp>/turn_<k>/steps/<step>_a<n>/`: `job.json`, `status.json`, `result.json`, `stdout.log`, `wrapper.log` | you |
| Log, pid | `runs/<exp>/manager.log`, `manager.pid` | you |

## Run

```
./revolve run fridge_panda_v2 --dry-run [--turns N]   # the steps and commands of the first N turns (default 2); nothing started
./revolve run fridge_panda_v2          # the manager in the background; log runs/fridge_panda_v2/manager.log
./revolve status fridge_panda_v2       # steps, held-out and mined success rates, the running step's progress (training step / loss)
./revolve resume fridge_panda_v2 [--accept-spec-change]    # after a crash, a stop or a failed step
./revolve stop fridge_panda_v2         # stops the manager and cancels the running step (it resumes later)
```

The manager is a host process in the repo's venv (`python -m manager.loop`), not a container: the steps start the simulators and
jobs through Docker themselves (`./revolve datagen` etc.), so it needs no image of its own. Each step is a `revolve_common.wrapper`
process in a session of its own that outlives the manager: a restarted manager (`resume`) re-attaches to it, or reads its
`result.json` (the wrapper runs without its HTTP server: the manager reads its `status.json`, progress and last line). A
restarted manager finds a step whose pid it never saved by its job directory, so a crash between starting a step and saving it
runs nothing twice. A step with no progress line and no new file under its output for `stall_timeout_s` is cancelled: SIGTERM to its
wrapper, which cancels the commands and kills them after 60 s, then SIGKILL for whatever is left in the wrapper's and the step's
process groups (nothing else is touched, whatever its command line names). A failed or stalled step is retried once (the components resume from their state), then the experiment stops as
`failed`; `resume` tries a failed step again, twice more. Raising `max_turns` of a finished experiment (`resume
--accept-spec-change`) mines the last turn it had skipped and goes on. A GPU in a broken state (`nvidia-smi`
shows `ERR!`) stops it as `gpu_unhealthy` before the step: `resume` after a reboot. An edited experiment or component spec is refused on
`resume` (`--accept-spec-change` takes it; the done steps are kept).
An error of the manager itself ends the run as `failed` with the error and leaves a running step alone: `status` names it,
`resume` re-attaches to it, `stop` cancels it.

## Test

```
./revolve test manager        # unit tests (tests/) and the loop against stub steps (tests/integration/, about 2.5 min)
```

No Docker, GPU or simulator: a stub `./revolve` (`tests/integration/stub_revolve.py`, given as the manager's `entrypoint` by the test, scripted by `REVOLVE_STUB=<script.json>`) writes the files the
manager reads, the manager, wrappers, status files, stall kill, retry, stop and kill + resume are real. `test_bind.py` and `test_check.py` load each bound spec with its component's own loader: `./revolve run` and
`./revolve validate` do too (before any step), so a spec a component refuses is found at once.

## Files

- `src/manager/plan.py`: the loop as data (which step is next, its commands, the stop rule, what a step produced), no process.
- `src/manager/bind.py`: a turn's component specs, the templates with the loop's runs bound in.
- `src/manager/check.py`: the bound specs through the components' own loaders.
- `src/manager/loop.py`: starts and watches the step processes, stalls, retries, resume.
- `src/manager/steps.py`: one step's process: writes its specs, runs its commands.
- `src/manager/cli.py`: the host side of `run`, `resume`, `status` and `stop`.
