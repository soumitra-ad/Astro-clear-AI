"""Self-supervised Neighbor2Neighbor loss with star-peak & sky preservation."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def generate_neighbor_pair(x_5ch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Subsample a (B, 5, H, W) tensor into two adjacent (B, 5, H/2, W/2) views.

    Randomly chooses diagonal or orthogonal 2x2 cell neighbor pairs per batch,
    keeping channel 4 (noise conditioning) aligned with both subsampled views.
    """
    b, c, h, w = x_5ch.shape
    h2, w2 = (h // 2) * 2, (w // 2) * 2
    x = x_5ch[:, :, :h2, :w2]

    # Sample one of two symmetric neighbor pairs in each 2x2 block
    cells = x.view(b, c, h2 // 2, 2, w2 // 2, 2)
    # Deterministic random selection per forward call using torch.randint
    idx = torch.randint(0, 2, (b, 1, h2 // 2, 1, w2 // 2, 1), device=x.device)
    # Pair A: (0,0) vs (1,1), or (0,1) vs (1,0)
    diag = int(torch.randint(0, 2, (1,)).item())
    if diag == 0:
        cand0 = cells[:, :, :, 0, :, 0]
        cand1 = cells[:, :, :, 1, :, 1]
    else:
        cand0 = cells[:, :, :, 0, :, 1]
        cand1 = cells[:, :, :, 1, :, 0]

    idx_s = idx.squeeze(-1).squeeze(3)  # (B, 1, H/2, W/2)
    g1 = torch.where(idx_s == 0, cand0, cand1)
    g2 = torch.where(idx_s == 0, cand1, cand0)
    return g1, g2, diag


def _apply_same_subsampler(x_4ch: torch.Tensor, g1_ref_idx: int, diag: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Helper used via fixed index masks in Neighbor2Neighbor regularizer."""
    b, c, h, w = x_4ch.shape
    h2, w2 = (h // 2) * 2, (w // 2) * 2
    cells = x_4ch[:, :, :h2, :w2].view(b, c, h2 // 2, 2, w2 // 2, 2)
    if diag == 0:
        return cells[:, :, :, 0, :, 0], cells[:, :, :, 1, :, 1]
    return cells[:, :, :, 0, :, 1], cells[:, :, :, 1, :, 0]


def neighbor2neighbor_loss(
    model: nn.Module,
    x_5ch: torch.Tensor,
    gamma: float = 2.0,
    star_weight: float = 0.35,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute self-supervised Neighbor2Neighbor + star-flux preservation loss.

    1. Reconstruction loss between f(g1) and independent noisy neighbor g2.
    2. Regularizer matching (f(g1) - g2) with (f_sg(x)_sub1 - f_sg(x)_sub2) so
       sharp stars and structures are not smeared across the 1-px neighbor offset.
    3. Bright-star fidelity penalty on high-SNR pixels (|z| > 2.5) to prevent
       peak attenuation or FWHM widening.
    """
    b, _, h, w = x_5ch.shape
    h2, w2 = (h // 2) * 2, (w // 2) * 2
    x = x_5ch[:, :, :h2, :w2]

    diag = int(torch.randint(0, 2, (1,)).item())
    swap = torch.randint(0, 2, (b, 1, h2 // 2, w2 // 2), device=x.device)

    cells = x.view(b, 5, h2 // 2, 2, w2 // 2, 2)
    if diag == 0:
        c0 = cells[:, :, :, 0, :, 0]
        c1 = cells[:, :, :, 1, :, 1]
    else:
        c0 = cells[:, :, :, 0, :, 1]
        c1 = cells[:, :, :, 1, :, 0]

    g1 = torch.where(swap == 0, c0, c1)
    g2 = torch.where(swap == 0, c1, c0)

    pred_g1 = model(g1)
    target_g2 = g2[:, :4]

    with torch.no_grad():
        full_pred = model(x)
        fp_cells = full_pred.view(b, 4, h2 // 2, 2, w2 // 2, 2)
        if diag == 0:
            f0 = fp_cells[:, :, :, 0, :, 0]
            f1 = fp_cells[:, :, :, 1, :, 1]
        else:
            f0 = fp_cells[:, :, :, 0, :, 1]
            f1 = fp_cells[:, :, :, 1, :, 0]
        exp1 = torch.where(swap == 0, f0, f1)
        exp2 = torch.where(swap == 0, f1, f0)

    # Charbonnier L1 reconstruction loss
    diff_rec = pred_g1 - target_g2
    loss_rec = torch.mean(torch.sqrt(diff_rec * diff_rec + 1e-6))

    # Neighbor2Neighbor structural regularizer
    diff_reg = (pred_g1 - target_g2) - (exp1 - exp2)
    loss_reg = gamma * torch.mean(diff_reg * diff_reg)

    # Bright-star preservation: discourage flux drop on high-SNR pixels (z > 2.5)
    star_mask = (g1[:, :4] > 2.5).float()
    loss_star = star_weight * torch.mean(star_mask * torch.abs(pred_g1 - g1[:, :4]))

    total = loss_rec + loss_reg + loss_star
    metrics = {
        "total": float(total.item()),
        "rec": float(loss_rec.item()),
        "reg": float(loss_reg.item()),
        "star": float(loss_star.item()),
    }
    return total, metrics
