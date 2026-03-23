#!/usr/bin/env python
"""DEAR Training Script for BIMCV-R with DDP support.

Usage:
  Single GPU:  python scripts/train.py --config configs/default.yaml
  Multi GPU:   torchrun --nproc_per_node=2 scripts/train.py --config configs/default.yaml
"""

import os
import sys
import yaml
import torch
import random
import numpy as np
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datasets.bimcv_r import BIMCVRDataset, load_phrases, collate_fn
from models.dear import DEARModel
from trainers.trainer import DEARTrainer


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def is_distributed():
    return dist.is_available() and dist.is_initialized()


def get_rank():
    return dist.get_rank() if is_distributed() else 0


def get_world_size():
    return dist.get_world_size() if is_distributed() else 1


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    args = parser.parse_args()

    # DDP init
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    use_ddp = world_size > 1

    if use_ddp:
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)

    device = torch.device(f"cuda:{local_rank}")
    is_main = (local_rank == 0)

    # Load config
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    config_path = os.path.join(project_root, args.config)
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg["training"]["seed"] + local_rank)

    if is_main:
        print(f"World size: {world_size}, Device: {device}")

    # Load entity phrases
    organ_phrases = load_phrases(
        os.path.join(project_root, cfg["data"]["organ_phrases"])
    )
    lesion_phrases = load_phrases(
        os.path.join(project_root, cfg["data"]["lesion_phrases"])
    )
    if is_main:
        print(f"Loaded {len(organ_phrases)} organ phrases, "
              f"{len(lesion_phrases)} lesion phrases")

    # Build model
    if is_main:
        print("Building DEAR model...")
    model = DEARModel(cfg)
    tokenizer = model.llm.tokenizer

    # Build datasets
    csv_root = cfg["data"]["csv_root"]
    train_ds = BIMCVRDataset(
        csv_path=os.path.join(csv_root, cfg["data"]["train_csv"]),
        data_root=cfg["data"]["data_root"],
        volume_size=tuple(cfg["data"]["volume_size"]),
        organ_phrases=organ_phrases,
        lesion_phrases=lesion_phrases,
        max_report_len=cfg["data"]["max_report_len"],
        tokenizer=tokenizer,
        is_train=True,
    )
    val_ds = BIMCVRDataset(
        csv_path=os.path.join(csv_root, cfg["data"]["valid_csv"]),
        data_root=cfg["data"]["data_root"],
        volume_size=tuple(cfg["data"]["volume_size"]),
        organ_phrases=organ_phrases,
        lesion_phrases=lesion_phrases,
        max_report_len=cfg["data"]["max_report_len"],
        tokenizer=tokenizer,
        is_train=False,
    )
    if is_main:
        print(f"Train: {len(train_ds)} samples, Val: {len(val_ds)} samples")

    # Upcast trainable params to fp32 for numerical stability.
    # Base LLM stays fp16 (frozen), but LoRA/vision/aligner grads are fp32.
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()

    # Move model to device
    model = model.to(device)

    if use_ddp:
        # static_graph=True: required for gradient checkpointing + DDP
        # (reentrant backward in checkpointed layers marks params ready twice otherwise)
        model = DDP(model, device_ids=[local_rank], static_graph=True)

    # Print trainable params
    raw_model = model.module if use_ddp else model
    total = sum(p.numel() for p in raw_model.parameters())
    trainable = sum(p.numel() for p in raw_model.parameters() if p.requires_grad)
    if is_main:
        print(f"Total params: {total:,} | Trainable: {trainable:,} "
              f"({100*trainable/total:.2f}%)")

    # Build data loaders
    tcfg = cfg["training"]
    train_sampler = DistributedSampler(train_ds) if use_ddp else None
    val_sampler = DistributedSampler(val_ds, shuffle=False) if use_ddp else None

    train_loader = DataLoader(
        train_ds,
        batch_size=tcfg["batch_size"],
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=tcfg["num_workers"],
        collate_fn=collate_fn,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=tcfg["batch_size"],
        shuffle=False,
        sampler=val_sampler,
        num_workers=tcfg["num_workers"],
        collate_fn=collate_fn,
        pin_memory=True,
    )

    # Train
    trainer = DEARTrainer(
        model, train_loader, val_loader, cfg,
        is_main=is_main, train_sampler=train_sampler,
    )
    trainer.train()

    if is_main:
        print("Training complete!")

    if use_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
