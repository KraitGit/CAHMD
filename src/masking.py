"""Forward (training-time) diffusion masks for the supported coordinate partitions.

Every sampler returns a boolean tensor (True = masked) in which a group of
coordinates is masked with probability `1 - keep`, where `keep` has shape (B,).
"""

import torch


def coordinate_mask(keep, n, image_shape=None):
    """Singleton partition. Image channels of one pixel share a mask."""
    B = keep.shape[0]
    if image_shape is None:
        return torch.rand((B, n), device=keep.device) > keep.view(B, 1)
    C, H, W = image_shape
    mask = torch.rand((B, 1, H, W), device=keep.device) > keep.view(B, 1, 1, 1)
    return mask.repeat(1, C, 1, 1).reshape(B, n)


def block_mask(keep, n, image_shape, max_block):
    """Randomized block partition: per sample, a grid of B x B blocks with B ~ U{1, ..., max_block}."""
    C, H, W = image_shape
    batch = keep.shape[0]
    keep = keep.view(batch, 1, 1, 1)
    sizes = torch.randint(1, max_block + 1, (batch,), device=keep.device).view(batch, 1, 1, 1)
    mask = torch.zeros((batch, 1, H, W), device=keep.device, dtype=torch.bool)
    for size in range(1, max_block + 1):
        grid = torch.rand((batch, 1, -(-H // size), -(-W // size)), device=keep.device)
        grid = grid.repeat_interleave(size, dim=2).repeat_interleave(size, dim=3)[:, :, :H, :W]
        mask = torch.where(sizes == size, grid > keep, mask)
    return mask.expand(batch, C, H, W).reshape(batch, n)


def square_mask(keep, n, image_shape):
    """One contiguous square per image covering a fraction `1 - keep` of the pixels."""
    C, H, W = image_shape
    B = keep.shape[0]
    ratio = (1.0 - keep).clamp(0.0, 1.0)
    side = torch.sqrt(ratio * H * W).round().long()
    side = torch.where(ratio > 0, side.clamp(1, min(H, W)), side.clamp(0))
    top = (torch.rand(B, device=keep.device) * (H - side + 1).float()).long().view(B, 1, 1, 1)
    left = (torch.rand(B, device=keep.device) * (W - side + 1).float()).long().view(B, 1, 1, 1)
    side = side.view(B, 1, 1, 1)
    rows = torch.arange(H, device=keep.device).view(1, 1, H, 1)
    cols = torch.arange(W, device=keep.device).view(1, 1, 1, W)
    mask = (rows >= top) & (rows < top + side) & (cols >= left) & (cols < left + side)
    return mask.expand(B, C, H, W).reshape(B, n)


def group_mask(keep, group_ids):
    """Coordinates with the same non-negative group id (e.g. the word pieces of a word) share a mask."""
    B, n = group_ids.shape
    draws = torch.rand((B, n), device=keep.device).gather(1, group_ids.clamp(0, n - 1))
    return (draws > keep.view(B, 1)) & group_ids.ge(0)


def sample_mask(partition, keep, n, image_shape=None, max_block=1, group_ids=None):
    if partition == "coordinate":
        return coordinate_mask(keep, n, image_shape)
    if partition == "block":
        return block_mask(keep, n, image_shape, max_block)
    if partition == "square":
        return square_mask(keep, n, image_shape)
    if partition == "group":
        return group_mask(keep, group_ids)
    raise ValueError(f"Unknown partition: {partition} (use: coordinate | block | square | group)")
