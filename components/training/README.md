# training

Training fine-tunes a SmolVLA policy on a dataset with LeRobot 0.6.1's own `lerobot-train`, and serves a trained
checkpoint to the robot through Rosetta's policy server. It sits between dataset and evaluation in the loop. Each
job runs in the `revolve-training` container under the shared job wrapper, on the local GPU, on a remote GPU
machine over ssh, or on Modal.

Training reads a dataset v2 output (repo id `revolve/dataset`, episode labels in `meta/episodes`) as it is, and the
launcher takes explicit arguments (`./revolve train`, or `launch.start_train` from Python); the manager's experiment
spec carries the training block of a loop.

## Inputs

| Input | Comes from | Format |
|---|---|---|
| Dataset | the dataset component | a LeRobot v3.0 dataset directory |
| Base model | Hugging Face, cached in `cache/hf/` | default `lerobot/smolvla_base`, public, no token |
| Previous checkpoint | an earlier training job's `<out>/` | needs `config.json` and `model.safetensors` |
| Retrain mode | the caller | `finetune_last` (previous weights, full dataset), `from_base`, `finetune_recovery_only` (previous weights, recovery episodes only) |
| Validation dataset | the caller, optional: `val_dataset=` (datagen's `datasets/val`) | a LeRobot v3.0 dataset the run does not train on |
| Run settings | the caller | `steps`, `batch_size`, `save_every`, `backend` (`local`, `gpu_machine`, `modal`) and its settings |
| GPU machine | `REVOLVE_GPU_MACHINE_HOST=user@host`, your `~/.ssh` | passwordless ssh; the job builds its own venv in a scratch dir there and removes it at the end |
| Modal credentials | `~/.modal.toml` | mounted read-only when it exists |
| Rosetta | `ThirdParty/rosetta` submodule | mounted read-only for serving |

## Outputs

| Output | Where it lands | Read by |
|---|---|---|
| Final checkpoint | `<out>/`: the `pretrained_model` files plus `train.json` (mode, init, episodes, steps, losses, model sha256; with a validation dataset also `val_dataset`, `val_losses` and, where a checkpoint could not be measured, `val_errors`) | evaluation, the next training turn |
| Earlier checkpoints | `<out>_<step>/`, only with `save_every` (backends `local` and `gpu_machine`) | evaluation |
| Job files | `<out parent>/jobs/train_<out name>/`: `job.json`, `status.json`, `result.json`, `stdout.log` | the manager |
| Live progress | `GET /status` on the job container, port 8000: step, loss, learning rate, ETA, GPU memory | the manager |
| Policy server | `<container name>:8080` on an internal Docker network only, because the server unpickles what clients send | evaluation rollouts |

## Run

```
./revolve build training      # the dependency image; nothing is built from source
```

Then
```
./revolve train DATASET --out runs/ckpts/x --steps 2000 --batch-size 16 [--mode finetune_last] [--prev PREV_CKPT]
                [--backend local|gpu_machine|modal] [--settings '{"scratch": "~/revolve_scratch"}'] [--save-every N] [--val-dataset V]
```
starts the job, prints its step, loss and ETA as `PROGRESS {json}` lines and exits 0 when the checkpoint is at `--out` (SIGTERM
stops the job, exit 143). From Python:

```
launch.train(dataset, out, mode=M, steps=N, batch_size=B, backend="local")   # blocks; -> {exit, wall_s, result, dir}
job = launch.start_train(dataset, out, ...)                                   # same, without blocking
job = launch.start_serve(ckpt, job_dir, network)    # policy server; network from docker network create --internal
launch.stop(job)                                    # stop the server
```

Validation loss: with `val_dataset`, each saved checkpoint (every `<out>_<step>/` and `<out>/`) is run over that
dataset after training, in evaluation mode with no gradients, and `train.json` gets `val_losses: [[step, loss], ...]`
on the same step axis as `losses`. It is the training objective (flow-matching MSE of SmolVLA's `forward()`, scaled
with the checkpoint's own training statistics), averaged over every frame; the noise and time it draws are seeded,
so each checkpoint sees the same draws. The pass runs in the job container, on its GPU for `local` and on the CPU
for `gpu_machine` and `modal`. A failure is recorded in `val_errors` and never fails the job. Without `val_dataset`
nothing runs and `train.json` has no `val_*` keys.

Exit codes of a training job: those of `lerobot-train`, 3 when a Hugging Face token was found, 2 for bad arguments
or a missing checkpoint. On the reference laptop (RTX 5060, 8 GB) batch 2 used 1.9 GB at 0.15 s per step.

## Test

```
./revolve test training
```

`test_training_unit.py` needs no Docker: progress parsing, retrain plans, and the `gpu_machine` and `modal`
backends against fakes. `test_training.py` runs real jobs on the GPU (40 steps, then serving one request) on dataset
v2 outputs that `conftest.py` makes with `components/dataset/launch.py` from a datagen manifest
(`REVOLVE_TRAINING_MANIFEST`, else dataset's own fixture in `runs/test_cache/dataset/mobile_panda/`). Its GPU machine
part runs only when `REVOLVE_GPU_MACHINE_HOST` is set.

## Files

- `launch.py`: host side; starts training and serve jobs with the Docker SDK.
- `src/training/entry.py`: what the job container runs, `train` or `serve`.
- `src/training/train.py`: retrain mode to `lerobot-train` flags, and the final checkpoint to `<out>/`.
- `src/training/validation.py`: `validation_loss(checkpoint, dataset_root) -> float`, the LeRobot side of validation.
- `src/training/local.py`, `gpu_machine.py`, `modal_backend.py`: one module per backend.
- `requirements.lock`: the hashed pins for the image (LeRobot 0.6.1, torch 2.11.0 with CUDA 13.0).
