"""Perceptual metrics (FID, LPIPS) and qualitative figures for imputed images."""

import torch


def to_rgb(x_flat, image_shape):
    """(N, C * H * W) in [-1, 1] -> (N, 3, H, W) in [0, 1]."""
    C = image_shape[0]
    x = x_flat.view(-1, *image_shape).float().add(1.0).div(2.0).clamp(0.0, 1.0)
    if C == 1:
        return x.repeat(1, 3, 1, 1)
    if C == 2:
        return torch.stack([x[:, 0], x[:, 1], x[:, 0]], dim=1)
    return x[:, :3]


@torch.no_grad()
def perceptual_metrics(imputed, truth, image_shape, device, fid=True, lpips=True, max_samples=50000, batch_size=512):
    """FID and LPIPS between imputed images and their ground truth."""
    from torchmetrics.image.fid import FrechetInceptionDistance
    from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

    local = dict(sync_on_compute=False, dist_sync_on_step=False)  # all images are on this process
    fid_metric = lpips_metric = None
    if fid:
        fid_metric = FrechetInceptionDistance(feature=2048, normalize=True, **local).to(device)
        fid_metric.set_dtype(torch.float64)
    if lpips:
        lpips_metric = LearnedPerceptualImagePatchSimilarity(net_type="vgg", reduction="mean", normalize=True, **local).to(device)

    for start in range(0, min(len(truth), max_samples), batch_size):
        stop = min(start + batch_size, max_samples)
        real = to_rgb(truth[start:stop].to(device), image_shape)
        fake = to_rgb(imputed[start:stop].to(device), image_shape)
        if fid_metric is not None:
            fid_metric.update(real, real=True)
            fid_metric.update(fake, real=False)
        if lpips_metric is not None:
            lpips_metric.update(fake, real)

    metrics = {}
    if fid_metric is not None:
        metrics["fid"] = float(fid_metric.compute())
    if lpips_metric is not None:
        metrics["lpips"] = float(lpips_metric.compute())
    return metrics


def _tiles(x_flat, image_shape):
    """(n, C * H * W) -> (n, H, W', 3) for display: RGB as is, other channels side by side in gray."""
    x = x_flat.view(-1, *image_shape).float()
    if image_shape[0] != 3:
        x = torch.cat(x.unbind(dim=1), dim=-1).unsqueeze(1).repeat(1, 3, 1, 1)
    return x.permute(0, 2, 3, 1)


def save_grid(path, truth, imputed, missing, image_shape, n=10):
    """Save rows of original / missing (red) / imputed images."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = min(n, len(truth))
    original = _tiles(truth[:n], image_shape).add(1.0).div(2.0).clamp(0.0, 1.0)
    completed = _tiles(imputed[:n], image_shape).add(1.0).div(2.0).clamp(0.0, 1.0)
    holes = _tiles(missing[:n], image_shape).any(dim=-1)
    corrupted = torch.where(holes.unsqueeze(-1), torch.tensor([1.0, 0.0, 0.0]), original)

    height, width = original.shape[1:3]
    fig, axes = plt.subplots(3, n, figsize=(2.0 * n * width / height, 6.0), squeeze=False)
    for row, (label, images) in enumerate((("Original", original), ("Missing", corrupted), ("Imputed", completed))):
        for j in range(n):
            axes[row, j].imshow(images[j].numpy())
            axes[row, j].set_xticks([])
            axes[row, j].set_yticks([])
        axes[row, 0].set_ylabel(label)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
