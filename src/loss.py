"""Hybrid path-matching training loss."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def _masked_mean(values, mask):
    return (values * mask).sum() / mask.sum().clamp_min(1)


class PathMatchingLoss(nn.Module):
    """Weighted MSE on masked continuous coordinates plus cross-entropy on masked discrete ones.

    weighting:
      path - time-dependent continuous weight Lambda_t (default)
      unit - plain MSE
    dimension_weighted:
      False - loss = cont_weight * MSE + disc_weight * CE
      True  - the two terms are averaged with weights proportional to the
              number of continuous / discrete coordinates (and doubled)
    """

    def __init__(
        self,
        schedules,
        weighting="path",
        cont_weight=1.0,
        disc_weight=1.0,
        label_smoothing=0.0,
        dimension_weighted=False,
    ):
        super().__init__()
        if weighting not in {"path", "unit"}:
            raise ValueError("loss.weighting must be 'path' or 'unit'")
        self.schedules = schedules
        self.weighting = weighting
        self.cont_weight = float(cont_weight)
        self.disc_weight = float(disc_weight)
        self.label_smoothing = float(label_smoothing)
        self.dimension_weighted = bool(dimension_weighted)

    def forward(self, out):
        n_cont, n_disc = out.target_cont.shape[1], out.target_disc.shape[1]
        cont = disc = out.pred_cont.new_zeros(())

        if n_cont > 0:
            error = (out.target_cont - out.pred_cont).pow(2)
            if self.weighting == "path":
                error = self.schedules.path_weight(out.t).to(error.dtype).view(-1, 1) * error
            cont = self.cont_weight * _masked_mean(error, out.loss_mask_cont)

        if n_disc > 0:
            ce = F.cross_entropy(
                out.logits_disc.transpose(1, 2),
                out.target_disc,
                reduction="none",
                label_smoothing=self.label_smoothing,
            )
            disc = self.disc_weight * _masked_mean(ce, out.loss_mask_disc)

        if self.dimension_weighted:
            total = 2.0 * (cont * n_cont + disc * n_disc) / max(1, n_cont + n_disc)
        else:
            total = cont + disc
        return total, {"cont": cont.detach(), "disc": disc.detach()}
