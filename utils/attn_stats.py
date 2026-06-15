"""
attn_stats.py
=============
Diagnostics for the channel-attention matrix.

We track two quantities per epoch and (optionally) every N iters:

  * **Stable rank** ``s(A) = ||A||_F^2 / ||A||_2^2``
        A smooth, differentiable surrogate for the matrix rank. Bounded above
        by ``min(rows, cols)``. Less noisy than the integer numerical rank
        when the matrix is small (C = 7 on ETTh1) and more informative than
        a hard SVD cutoff because it weights all singular values.

  * **Normalized row entropy** ``H_norm = -∑_j p_ij log p_ij  /  log(C)``
        Each row of the attention matrix is a probability distribution
        (softmax output) over the C channels. Entropy 1.0 means uniform
        (no information), 0.0 means one-hot. SAM's central empirical claim
        in the SAMformer paper is that it *keeps this number high*; if you
        see it collapse to ~0 your run has hit attention-entropy collapse
        and SAM/σReparam are not doing their job.

Both quantities are averaged over batch dim and over heads (when present).
"""

from __future__ import annotations

from typing import Dict

import torch


@torch.no_grad()
def compute_attn_stats(attn: torch.Tensor) -> Dict[str, float]:
    """Compute stable rank and normalised entropy.

    Args:
        attn: attention matrix tensor. Accepted shapes:
              ``[B, C, C]``           (single head)
              ``[B, H, C, C]``        (multi-head)

    Returns:
        dict with keys ``stable_rank`` and ``entropy`` (both float in nats).
    """
    if attn.dim() == 3:
        attn = attn.unsqueeze(1)  # [B, 1, C, C]
    assert attn.dim() == 4, f"Expected [B, (H,) C, C], got shape {tuple(attn.shape)}"

    B, H, C, _ = attn.shape
    a = attn.float()  # double precision sometimes overflows on long sequences; float is fine for C<=hundreds

    # ---------------- Stable rank --------------------------------------- #
    # ||A||_F^2 — sum of squared entries
    fro_sq = (a * a).sum(dim=(-2, -1))                  # [B, H]
    # ||A||_2 — largest singular value; use svdvals (more stable than full svd)
    # svdvals expects a batched matrix input
    a_flat = a.reshape(B * H, C, C)
    s = torch.linalg.svdvals(a_flat)                    # [B*H, C]
    s_max_sq = (s[:, 0] ** 2).reshape(B, H)             # [B, H]
    stable_rank = (fro_sq / (s_max_sq + 1e-12)).mean().item()

    # ---------------- Normalized entropy -------------------------------- #
    # Each row sums to 1 (softmax output). Numerically safe against zeros.
    p = a.clamp(min=1e-12)
    row_entropy = -(p * p.log()).sum(dim=-1)            # [B, H, C]
    norm_entropy = (row_entropy / (torch.log(torch.tensor(float(C))) + 1e-12)).mean().item()

    return {"stable_rank": stable_rank, "entropy": norm_entropy}


def get_attention_module(model: torch.nn.Module):
    """Return the channel-attention sub-module from a (possibly DP-wrapped) model.

    PatchTST wraps the backbone as ``model.model`` (a PatchTST_backbone /
    PatchSAMformer_backbone instance), inside which we attach the channel
    attention as ``.channel_attn``. If channel attention is disabled
    (``use_attention=False``) this returns None.
    """
    m = model.module if hasattr(model, "module") else model    # strip DataParallel
    backbone = getattr(m, "model", None)
    if backbone is None:
        return None
    return getattr(backbone, "channel_attn", None)
