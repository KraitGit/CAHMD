"""Conditional imputation with the CAHMD backward process (Algorithm 2)."""

import math

import torch

from src import distributed


def _lowest_scores(scores, mask, ratio):
    """Select the ceil(ratio * #masked) masked entries with the lowest score in each row."""
    count = (mask.sum(dim=-1, keepdim=True).float() * ratio).ceil().long()
    scores = scores.masked_fill(~mask, float("inf"))
    kth = (count - 1).clamp(0, scores.shape[-1] - 1)
    threshold = torch.sort(scores, dim=-1).values.gather(-1, kth)
    return (scores <= threshold) & mask & (count > 0)


def _group_scores(scores, mask, group_ids):
    """Mean score of the masked members of each group, indexed by group id."""
    safe_ids = group_ids.clamp(0, scores.shape[-1] - 1)
    valid = mask & group_ids.ge(0)
    total = torch.zeros_like(scores).scatter_add_(1, safe_ids, torch.where(valid, scores, torch.zeros_like(scores)))
    count = torch.zeros_like(scores).scatter_add_(1, safe_ids, valid.to(scores.dtype))
    return total / count.clamp_min(1.0), count > 0, safe_ids, valid


def _reveal_cont(model, mask, prob, scores):
    """Continuous coordinates to reveal; all channels of an image pixel are revealed together."""
    batch = mask.shape[0]
    if model.image_shape is None:
        if scores is None:
            return (torch.rand(mask.shape, device=mask.device) < prob) & mask
        return _lowest_scores(scores, mask, prob)
    C, H, W = model.image_shape
    if scores is None:
        pixels = torch.rand((batch, 1, H, W), device=mask.device) < prob
    else:
        pixel_scores = scores.view(batch, C, H, W).sum(dim=1).view(batch, -1)
        pixel_mask = mask.view(batch, C, H, W).any(dim=1).view(batch, -1)
        pixels = _lowest_scores(pixel_scores, pixel_mask, prob).view(batch, 1, H, W)
    return pixels.repeat(1, C, 1, 1).reshape(batch, -1) & mask


def _reveal_disc(mask, prob, scores, group_ids):
    """Discrete coordinates to reveal; members of a group are revealed together."""
    if group_ids is None:
        if scores is None:
            return (torch.rand(mask.shape, device=mask.device) < prob) & mask
        return _lowest_scores(scores, mask, prob)
    if scores is None:
        safe_ids = group_ids.clamp(0, mask.shape[-1] - 1)
        groups = torch.rand(mask.shape, device=mask.device) < prob
        return groups.gather(1, safe_ids) & mask & group_ids.ge(0)
    scores, active, safe_ids, valid = _group_scores(scores, mask, group_ids)
    return _lowest_scores(scores, active, prob).gather(1, safe_ids) & valid


def _token_probs(logits, allowed):
    """Categorical probabilities restricted to the tokens that may be sampled."""
    probs = torch.softmax(logits, dim=-1) * allowed
    total = probs.sum(dim=-1, keepdim=True)
    uniform = allowed / allowed.sum(dim=-1, keepdim=True).clamp_min(1.0)
    return torch.where(total > 0, probs / total.clamp_min(1e-4), uniform)


def _residual(z_t, z0, gamma):
    """Squared residual of z_t under the forward marginal centred at z0, in units of its variance."""
    error = (z_t - torch.sqrt(gamma) * z0).square()
    if error.dim() == 3:  # vector latents of discrete coordinates: average over the latent dimension
        return error.sum(dim=-1) / (1.0 - gamma).clamp_min(1e-9) / error.shape[-1]
    return error / (1.0 - gamma).clamp_min(1e-9)


@torch.no_grad()
def sample(model, x_cont, x_disc, miss_cont, miss_disc, group_ids=None, order="random", reveal_after=1.0, bf16=False):
    """One conditional backward pass from t = T to 0.

    Observed coordinates (miss = False) are never modified. Masked coordinates
    refine their latent z_t and are revealed with the schedule's reveal
    probability, either at random or lowest-residual first (`order`).
    Reveals are delayed until t <= reveal_after * T. With `bf16`, the predictor
    runs under bfloat16 autocast; the sampler arithmetic stays in float32.

    Returns the completed (x_cont, x_disc) and the categorical probabilities
    each discrete coordinate had when it was revealed.
    """
    sched = model.schedules
    batch, device = x_cont.shape[0], x_cont.device
    has_cont, has_disc = model.n_cont > 0, model.n_disc > 0
    if order not in {"random", "confidence"}:
        raise ValueError(f"Unknown sampler.order: {order} (use: random | confidence)")
    confidence = order == "confidence"

    mask_cont, mask_disc = miss_cont.clone(), miss_disc.clone()
    x_cont = torch.where(mask_cont, 0.0, x_cont)
    z_cont = torch.where(mask_cont, torch.randn_like(x_cont), x_cont)
    x_disc = torch.where(mask_disc, model.mask_tokens, x_disc)
    z_disc = torch.randn((batch, model.n_disc, model.latent_dim), device=device)
    z_disc = torch.where(mask_disc.unsqueeze(-1), z_disc, model.embed_tokens(x_disc))
    reveal_probs = None

    # Algorithm 2 can yield unstable FID across seeds on image MNAR.
    # The following 'fixed-context inference' was more stable on MNAR task.
    # To try it, uncomment this assignment and use the two alternatives below.
    # observed_cont, observed_disc = x_cont, x_disc

    first_reveal = max(1.0, float(reveal_after) * sched.T)
    for step in range(sched.T, 0, -1):
        t = torch.full((batch,), step, device=device, dtype=torch.long)
        prob = float(sched.reveal_keep(t)[0][0]) if step <= first_reveal else 0.0
        gamma = sched.gamma_bar[step]

        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
            pred_cont, logits = model.denoise(x_cont, z_cont, mask_cont, x_disc, z_disc, mask_disc, t)
            # Fixed-context alternative:
            # pred_cont, logits = model.denoise(observed_cont, z_cont, miss_cont, observed_disc, z_disc, miss_disc, t)
        pred_cont = pred_cont.float()
        if has_disc:
            # Ban special report tokens only during sampling, never in smoothed cross-entropy.
            if model.image_shape is not None:
                logits = logits.masked_fill(~model.allowed_tokens, torch.finfo(logits.dtype).min)
            probs = _token_probs(logits.float(), model.allowed_tokens)
            pred_latent = model.embed_tokens(probs.argmax(dim=-1))
            if reveal_probs is None:
                reveal_probs = torch.zeros_like(probs)

        if prob > 0.0 and has_cont:
            scores = _residual(z_cont, pred_cont, gamma) if confidence else None
            reveal = _reveal_cont(model, mask_cont, prob, scores)
            x_cont = torch.where(reveal, pred_cont, x_cont)
            mask_cont = mask_cont & ~reveal

        if prob > 0.0 and has_disc:
            scores = _residual(z_disc, pred_latent, gamma) if confidence else None
            reveal = _reveal_disc(mask_disc, prob, scores, group_ids)
            tokens = torch.multinomial(probs.view(-1, probs.shape[-1]), 1).view(batch, -1)
            x_disc = torch.where(reveal, tokens, x_disc)
            reveal_probs[reveal] = probs[reveal]
            mask_disc = mask_disc & ~reveal

        if has_cont:
            mean, var = sched.latent_posterior(z_cont, pred_cont, t)
            noise = torch.sqrt(var).view(batch, 1) * torch.randn_like(z_cont)
            # Revealed continuous coordinates have the identity embedding (Eq. 2).
            z_cont = torch.where(mask_cont, mean + noise, x_cont)
        if has_disc:
            mean, var = sched.latent_posterior(z_disc, pred_latent, t)
            noise = torch.sqrt(var).view(batch, 1, 1) * torch.randn_like(z_disc)
            z_disc = torch.where(mask_disc.unsqueeze(-1), mean + noise, z_disc)
            # Fixed-context alternative:
            # z_disc = torch.where(mask_disc.unsqueeze(-1), mean + noise, model.embed_tokens(x_disc))

    return x_cont, x_disc, reveal_probs


@torch.no_grad()
def impute(model, dataset, device, num_samples=1, batch_size=1024, order="random", reveal_after=1.0, bf16=False):
    """Impute every row of `dataset` and return the completed (x_cont, x_disc) on the CPU.

    `num_samples` backward passes are aggregated per row: continuous values by
    their mean, discrete values by the argmax of the mean reveal-time
    probabilities. Under DDP each rank imputes its own shard and the shards
    are merged, so every rank returns the full result.
    """
    model.eval()
    x_cont = torch.zeros_like(dataset.x_cont)
    x_disc = torch.zeros_like(dataset.x_disc)
    rows = distributed.shard(len(dataset))

    for start in range(0, len(rows), batch_size):
        index = rows[start : start + batch_size]
        batch = {k: v.to(device, non_blocking=True) for k, v in dataset[index].items()}
        miss_cont, miss_disc = batch["miss_cont"], batch["miss_disc"]
        sum_cont = sum_probs = None
        for _ in range(num_samples):
            sample_cont, _, probs = sample(
                model,
                batch["x_cont"],
                batch["x_disc"],
                miss_cont,
                miss_disc,
                batch.get("group_ids"),
                order=order,
                reveal_after=reveal_after,
                bf16=bf16,
            )
            sum_cont = sample_cont if sum_cont is None else sum_cont + sample_cont
            if probs is not None:
                sum_probs = probs if sum_probs is None else sum_probs + probs
        x_cont[index] = torch.where(miss_cont, sum_cont / num_samples, batch["x_cont"]).cpu()
        if sum_probs is not None:
            x_disc[index] = torch.where(miss_disc, sum_probs.argmax(dim=-1), batch["x_disc"]).cpu()

    return distributed.merge_shards(x_cont, device), distributed.merge_shards(x_disc, device)


def imputation_errors(x_cont, x_disc, dataset, cont_scale=1.0, chunk=4096):
    """MAE / RMSE over missing continuous entries and accuracy over missing discrete entries."""
    abs_sum = sq_sum = 0.0
    n_cont = n_disc = correct = 0
    for start in range(0, len(dataset), chunk):
        rows = slice(start, start + chunk)
        diff = (x_cont[rows] - dataset.x_cont[rows])[dataset.miss_cont[rows]].double() * cont_scale
        abs_sum += float(diff.abs().sum())
        sq_sum += float(diff.square().sum())
        n_cont += diff.numel()
        hits = (x_disc[rows] == dataset.x_disc[rows])[dataset.miss_disc[rows]]
        correct += int(hits.sum())
        n_disc += hits.numel()
    metrics = {}
    if n_cont > 0:
        metrics["mae"] = abs_sum / n_cont
        metrics["rmse"] = math.sqrt(sq_sum / n_cont)
    if n_disc > 0:
        metrics["acc"] = correct / n_disc
    return metrics
