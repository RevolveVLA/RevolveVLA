"""Held-out loss of a saved checkpoint: the training objective, measured on a dataset the run never trained on.

validation_loss(checkpoint, dataset_root) -> float. Everything LeRobot-specific stays in here; the caller decides
which checkpoints to measure and when (train.record_validation).

The objective is what lerobot-train 0.6.1 optimises (lerobot_train.py, the same code path as its own `eval_loss`):
the policy's forward() on a batch the checkpoint's own preprocessor has normalised. Three things are kept as in
training so the two curves are comparable:
  - the normaliser is the checkpoint's: lerobot-train saves the TRAIN dataset's statistics into it, and held-out
    frames are scaled with those, never with statistics of the validation data;
  - delta_timestamps come from the policy config (the action chunk and observation window);
  - camera frames go from uint8 to float32 / 255 before the preprocessor.
Two things differ, and neither moves the expected value. forward() draws a random flow-matching noise and time per
sample (the logged training loss does too), so the RNG is seeded here: every checkpoint then sees the same draws on
the same frames, which keeps one checkpoint's number comparable with the next (at one batch size: the draws are
per batch). And no gradient is taken.
"""
from __future__ import annotations

from pathlib import Path

from train import REPO_ID


def mean_loss(batches, loss_of) -> float:
    """Mean over every sample of every batch. loss_of(batch) -> (that batch's mean loss, its sample count)."""
    total, samples = 0.0, 0
    for batch in batches:
        loss, n = loss_of(batch)
        total += loss * n
        samples += n
    if not samples:
        raise ValueError("the validation dataset has no frames")
    return total / samples


def validation_loss(checkpoint, dataset_root, *, batch_size: int = 8, num_workers: int = 2, seed: int = 0) -> float:
    """Mean training loss of the policy in `checkpoint` (a pretrained_model/ directory) over every frame of the
    LeRobot dataset at `dataset_root`, in evaluation mode, no gradients. Runs on the GPU when there is one."""
    import torch
    from lerobot.configs import PreTrainedConfig
    from lerobot.datasets import LeRobotDataset, LeRobotDatasetMetadata
    from lerobot.datasets.factory import resolve_delta_timestamps
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    from lerobot.utils.collate import lerobot_collate_fn

    checkpoint, root = Path(checkpoint), Path(dataset_root)
    if not (root / "meta").is_dir():
        raise FileNotFoundError(f"validation dataset {root}: no meta/ (not a LeRobot dataset)")
    cfg = PreTrainedConfig.from_pretrained(checkpoint)
    cfg.device = "cuda" if torch.cuda.is_available() else "cpu"
    policy = get_policy_class(cfg.type).from_pretrained(checkpoint, config=cfg)
    policy.eval()
    preprocessor, _ = make_pre_post_processors(
        cfg, pretrained_path=str(checkpoint), preprocessor_overrides={"device_processor": {"device": cfg.device}})
    meta = LeRobotDatasetMetadata(REPO_ID, root=root)
    dataset = LeRobotDataset(REPO_ID, root=root, delta_timestamps=resolve_delta_timestamps(cfg, meta),
                             return_uint8=True)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, drop_last=False,
        collate_fn=lerobot_collate_fn if meta.has_language_columns else None)

    def loss_of(batch):
        for key in meta.camera_keys:
            if key in batch and batch[key].dtype == torch.uint8:
                batch[key] = batch[key].to(dtype=torch.float32) / 255.0
        batch = preprocessor(batch)
        loss, _ = policy.forward(batch)
        return loss.item(), batch["action"].shape[0]

    with torch.random.fork_rng(), torch.no_grad(), torch.autocast(cfg.device, enabled=cfg.use_amp):
        torch.manual_seed(seed)
        return mean_loss(loader, loss_of)
