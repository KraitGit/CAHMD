"""Helpers for multi-GPU runs launched with torchrun; all are no-ops in a single process."""

import os
from datetime import timedelta

import torch
import torch.distributed as dist


def rank():
    return int(os.environ.get("RANK", 0))


def world_size():
    return int(os.environ.get("WORLD_SIZE", 1))


def local_rank():
    return int(os.environ.get("LOCAL_RANK", 0))


def is_main():
    return rank() == 0


def active():
    return dist.is_available() and dist.is_initialized()


def init():
    if world_size() > 1 and not active():
        torch.cuda.set_device(local_rank())
        dist.init_process_group(backend="nccl", timeout=timedelta(hours=2))


def cleanup():
    if active():
        dist.destroy_process_group()


def shard(n):
    """Row indices handled by this rank."""
    return torch.arange(n)[rank() :: world_size()]


def merge_shards(values, device, max_elements=1 << 24):
    """Merge per-rank results in place; rows outside a rank's shard must be zero."""
    if active() and values.numel() > 0:
        chunk = max(1, max_elements // values[0].numel())
        for start in range(0, len(values), chunk):
            part = values[start : start + chunk].to(device)
            dist.all_reduce(part)
            values[start : start + chunk] = part.cpu()
    return values
