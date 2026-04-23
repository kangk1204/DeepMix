"""
Meta-pretraining entry point.

Trains a DeepMix model (exposure_mode='shared') on ``n_tasks`` synthetic
tabular tasks, using TabPFN as the in-context teacher. Saves a prior
checkpoint that can be loaded by DeepMixSOTA at per-dataset fine-tune time.

Example
-------
    python scripts/pretrain_meta.py \\
        --n-tasks 5000 \\
        --save checkpoints/deepmix_prior_v4.pt \\
        --cache-dir cache/tabpfn_teacher \\
        --device cuda
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from deepmix.meta import (
    MetaDistillTrainer,
    SyntheticTaskSampler,
    TabPFNTeacher,
    TaskSamplerConfig,
)
from deepmix.model.deepmix import DeepMix
from deepmix.utils.reproducibility import seed_everything


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n-tasks", type=int, default=5000)
    p.add_argument("--start-task-id", type=int, default=0)
    p.add_argument("--p-max", type=int, default=64)
    p.add_argument("--p-min-task", type=int, default=4)
    p.add_argument("--p-max-task", type=int, default=40)
    p.add_argument("--n-min-task", type=int, default=200)
    p.add_argument("--n-max-task", type=int, default=2000)
    p.add_argument("--d-embed", type=int, default=32)
    p.add_argument("--subnet-hidden", type=int, default=32)
    p.add_argument("--subnet-layers", type=int, default=2)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--n-encoder-layers", type=int, default=3)
    p.add_argument("--d-out", type=int, default=64)
    p.add_argument("--feature-id-dim", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--base-seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--cache-dir", default="cache/tabpfn_teacher")
    p.add_argument("--save", default="checkpoints/deepmix_prior_v4.pt")
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--amp", action="store_true")
    args = p.parse_args()

    seed_everything(args.base_seed)

    print("=" * 70)
    print("DeepMix Meta-Distillation Pretraining")
    print("=" * 70)
    print(f"n_tasks={args.n_tasks}, device={args.device}, save={args.save}")
    print(f"task p∈[{args.p_min_task},{args.p_max_task}], n∈[{args.n_min_task},{args.n_max_task}]")
    print(f"student: d_embed={args.d_embed}, {args.n_encoder_layers}L×{args.n_heads}H, p_max={args.p_max}")
    print()

    cfg = TaskSamplerConfig(
        p_range=(args.p_min_task, args.p_max_task),
        n_range=(args.n_min_task, args.n_max_task),
        p_max=args.p_max,
        base_seed=args.base_seed,
    )
    sampler = SyntheticTaskSampler(cfg)
    teacher = TabPFNTeacher(device=args.device, cache_dir=args.cache_dir)

    model = DeepMix(
        p=args.p_max_task,  # placeholder; variable at meta-pretrain time
        q=0,
        d_embed=args.d_embed,
        subnet_hidden=args.subnet_hidden,
        subnet_layers=args.subnet_layers,
        n_heads=args.n_heads,
        n_encoder_layers=args.n_encoder_layers,
        d_out=args.d_out,
        exposure_mode="shared",
        feature_id_dim=args.feature_id_dim,
        p_max=args.p_max,
        task="regression",
    )

    trainer = MetaDistillTrainer(
        model=model,
        teacher=teacher,
        sampler=sampler,
        lr=args.lr,
        weight_decay=args.weight_decay,
        device=args.device,
        amp=args.amp,
    )

    t0 = time.time()
    trainer.pretrain(
        n_tasks=args.n_tasks,
        start_task_id=args.start_task_id,
        log_every=args.log_every,
        checkpoint_path=args.save,
        progress=True,
    )
    dt = time.time() - t0
    print()
    print(f"Done in {dt:.1f}s. Checkpoint: {args.save}")

    # Final save with hyperparameters
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    import torch

    payload = {
        "state_dict": model.state_dict(),
        "exposure_mode": "shared",
        "hparams": {
            "d_embed": args.d_embed,
            "subnet_hidden": args.subnet_hidden,
            "subnet_layers": args.subnet_layers,
            "n_heads": args.n_heads,
            "n_encoder_layers": args.n_encoder_layers,
            "d_out": args.d_out,
            "feature_id_dim": args.feature_id_dim,
            "p_max": args.p_max,
        },
        "history_tail": trainer.history[-500:],
        "n_tasks": args.n_tasks,
    }
    torch.save(payload, path)
    print(f"Final checkpoint saved: {path}")


if __name__ == "__main__":
    main()
