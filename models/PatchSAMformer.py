"""
PatchSAMformer.py
=================

Thin model wrapper matching the calling convention of PatchTST's exp_main:
``forward(self, x)`` where x is ``[B, L, C]`` and the return is ``[B, H, C]``.

All real work happens inside ``layers.PatchSAMformer_backbone.PatchSAMformer_backbone``.

The ``configs`` namespace (an ``argparse.Namespace`` from run_longExp_sam.py)
is expected to carry, in addition to the standard PatchTST fields:

    use_attention   (bool)   on/off switch for the channel-attention block
    use_ffn         (bool)   on/off switch for the per-token FFN
    sigma_reparam   (bool)   σReparam on Q,K of channel-attention
    n_heads_attn    (int)    number of attention heads (default 1)
    store_attn      (bool)   stash last attention matrix for monitoring
"""

from __future__ import annotations

import torch
import torch.nn as nn

from layers.PatchSAMformer_backbone import PatchSAMformer_backbone


class Model(nn.Module):
    def __init__(self, configs, **kwargs):
        super().__init__()

        c_in = configs.enc_in
        context_window = configs.seq_len
        target_window = configs.pred_len

        # --- PatchTST-style required hyperparameters ------------------- #
        patch_len = configs.patch_len
        stride = configs.stride
        d_model = configs.d_model
        d_ff = configs.d_ff
        dropout = configs.dropout
        attn_dropout = getattr(configs, "attn_dropout", 0.0)
        fc_dropout = configs.fc_dropout
        head_dropout = configs.head_dropout
        padding_patch = getattr(configs, "padding_patch", "end")
        individual = bool(configs.individual)
        revin = bool(getattr(configs, "revin", 1))
        affine = bool(getattr(configs, "affine", 0))
        subtract_last = bool(getattr(configs, "subtract_last", 0))

        # --- PatchSAMformer additions ---------------------------------- #
        use_attention = bool(getattr(configs, "use_attention", 1))
        use_ffn = bool(getattr(configs, "use_ffn", 1))
        sigma_reparam = bool(getattr(configs, "sigma_reparam", 1))
        n_heads_attn = int(getattr(configs, "n_heads_attn", 1))
        store_attn = bool(getattr(configs, "store_attn", 1))

        self.model = PatchSAMformer_backbone(
            c_in=c_in,
            context_window=context_window,
            target_window=target_window,
            patch_len=patch_len,
            stride=stride,
            d_model=d_model,
            n_heads_attn=n_heads_attn,
            d_ff=d_ff,
            use_attention=use_attention,
            use_ffn=use_ffn,
            sigma_reparam=sigma_reparam,
            attn_dropout=attn_dropout,
            dropout=dropout,
            fc_dropout=fc_dropout,
            head_dropout=head_dropout,
            padding_patch=padding_patch,
            revin=revin,
            affine=affine,
            subtract_last=subtract_last,
            individual=individual,
            pe="zeros",
            learn_pe=True,
            store_attn=store_attn,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, C]
        x = x.permute(0, 2, 1)           # [B, C, L]
        x = self.model(x)                # [B, C, H]
        x = x.permute(0, 2, 1)           # [B, H, C]
        return x
