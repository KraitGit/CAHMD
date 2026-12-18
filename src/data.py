"""In-memory containers for incomplete data."""

import torch

from src import distributed


class ImputationDataset:
    """Incomplete dataset with continuous and discrete coordinates.

    x_cont:    (N, n_cont) float32 values (n_cont may be 0)
    x_disc:    (N, n_disc) int64 tokens   (n_disc may be 0)
    miss_cont, miss_disc: bool masks, True = missing
    group_ids: optional (N, n_disc) int64 ids of jointly masked discrete
               coordinates (negative = not maskable)

    Values at missing entries are the ground truth; they are only read for evaluation.
    """

    def __init__(self, x_cont=None, x_disc=None, miss_cont=None, miss_disc=None, group_ids=None):
        n = len(x_cont if x_cont is not None else x_disc)
        self.x_cont = torch.zeros((n, 0)) if x_cont is None else torch.as_tensor(x_cont, dtype=torch.float32)
        self.x_disc = torch.zeros((n, 0), dtype=torch.long) if x_disc is None else torch.as_tensor(x_disc, dtype=torch.long)
        self.miss_cont = self._mask(miss_cont, self.x_cont)
        self.miss_disc = self._mask(miss_disc, self.x_disc)
        self.group_ids = None if group_ids is None else torch.as_tensor(group_ids, dtype=torch.long)

    @staticmethod
    def _mask(mask, like):
        if mask is None:
            return torch.zeros(like.shape, dtype=torch.bool)
        return torch.as_tensor(mask, dtype=torch.bool)

    def __len__(self):
        return self.x_cont.shape[0]

    def tensors(self):
        out = {"x_cont": self.x_cont, "x_disc": self.x_disc, "miss_cont": self.miss_cont, "miss_disc": self.miss_disc}
        if self.group_ids is not None:
            out["group_ids"] = self.group_ids
        return out

    def __getitem__(self, index):
        return {name: tensor[index] for name, tensor in self.tensors().items()}


class BatchLoader:
    """Shuffled mini-batches over in-memory tensors; the last incomplete batch is dropped.

    Data that fits in `max_device_bytes` is moved to `device`, so batches are
    gathered on the GPU. Under DDP, `batch_size` is the global batch size
    and each rank draws its share from a permutation common to all ranks.
    """

    def __init__(self, tensors, batch_size, seed=0, device=None, max_device_bytes=4 << 30):
        nbytes = sum(tensor.numel() * tensor.element_size() for tensor in tensors.values())
        if device is not None and device.type == "cuda" and nbytes <= max_device_bytes:
            tensors = {name: tensor.to(device) for name, tensor in tensors.items()}
        self.tensors = tensors
        self.n = len(next(iter(tensors.values())))
        self.seed = int(seed)
        world = distributed.world_size()
        self.batch_size = max(1, min(int(batch_size), self.n) // world)
        self.steps = (self.n // world) // self.batch_size

    def __len__(self):
        return self.steps

    def epoch(self, epoch):
        generator = torch.Generator().manual_seed(self.seed + int(epoch))
        order = torch.randperm(self.n, generator=generator)[distributed.rank() :: distributed.world_size()]
        order = order.to(next(iter(self.tensors.values())).device)
        for step in range(self.steps):
            index = order[step * self.batch_size : (step + 1) * self.batch_size]
            yield {name: tensor[index] for name, tensor in self.tensors.items()}
