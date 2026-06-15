"""
PatchSAMformer_backbone.py
==========================

A SAMformer / PatchTST hybrid. Pipeline:

    x: [B, C, L]
        |
        |  RevIN(norm)                                  (PatchTST's RevIN)
        |  replication padding (optional, end of seq)
        |  unfold(P, S)                       -> [B, C, N, P]
        |  Linear(P -> d) + learned PE        -> [B, C, N, d]
        |  flatten patches                     -> [B, C, N*d]   (T := N*d)
        |
        |  if use_attention:
        |     z <- z + Dropout(ChannelAttn(LN(z)))
        |     -- σReparam on Q, K
        |     -- attention matrix shape [B, (H,) C, C]
        |     -- stashed in self.channel_attn.last_attn for monitoring
        |
        |  if use_ffn:
        |     reshape z -> [B, C, N, d]
        |     z <- z + Dropout(FFN(LN_d(z)))           # per-token FFN on `d`
        |     reshape back to [B, C, T]
        |
        |  per-channel Linear(N*d -> H)   (individual = True/False)
        |
        v
    [B, C, H]   --(Model wrapper permutes)-->   [B, H, C] + RevIN(denorm)

Design choices (justified in chat):
  * channel attention sits *after* the patch embedding so each channel's
    token is a flattened sequence of N patch embeddings of width d. This
    keeps SAMformer's "C x (Nd)" attention shape (rather than per-patch
    C x C blocks).
  * FFN is **per-token on d** — same weights applied to every (b, c, n)
    triple. Tiny parameter count (d ~ 16, d_ff ~ 128), keeps the model
    far from the overfitting regime on ETTh1.
  * Pre-norm everywhere; LayerNorm only (no BatchNorm) — BN interacts
    badly with SAM's two-pass step unless you suppress running stats.
  * σReparam wraps W_Q and W_K only, not W_V or output projection — this
    matches SAMformer's recipe and apple/ml-sigma-reparam's intent (prevent
    the *attention logits* from exploding).
  * Both attention and FFN are independently switchable so the model
    degenerates gracefully:
        use_attention=F, use_ffn=F  ->  patch-flatten-linear baseline
        use_attention=T, use_ffn=F  ->  pure SAMformer-on-patches
        use_attention=F, use_ffn=T  ->  patch MLP (no channel mixing)
        use_attention=T, use_ffn=T  ->  full PatchSAMformer
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

# These two imports come from the original PatchTST_supervised/layers/
from layers.RevIN import RevIN
from layers.PatchTST_layers import positional_encoding

from layers.sigma_reparam import SigmaReparamLinear


# ============================================================================
#  Channel-wise attention block
# ============================================================================

class ChannelAttention(nn.Module):
    """SAMformer-style channel attention on flattened-patch tokens.

    Each of the C channels has a token of width T = N*d. Attention is computed
    *across channels*: A_ij is the score between channel i and channel j based
    on their full patch sequences. Multi-head is supported but defaults to
    single-head (C is small on most benchmarks, e.g. 7 on ETTh1, so MHA gains
    little here).

    Q, K projections use σReparam (spectral-norm + learnable γ); V and output
    are plain ``nn.Linear``. Pre-norm LayerNorm over T.
    """

    def __init__(
        self,
        token_dim: int,                 # T = N * d
        n_heads: int = 1,
        attn_dropout: float = 0.0,
        proj_dropout: float = 0.0,
        sigma_reparam: bool = True,
        store_attn: bool = True,
    ):
        super().__init__()
        assert token_dim % n_heads == 0, (
            f"token_dim ({token_dim}) must be divisible by n_heads ({n_heads})"
        )

        self.token_dim = token_dim
        self.n_heads = n_heads
        self.d_k = token_dim // n_heads
        self.store_attn = store_attn

        self.norm = nn.LayerNorm(token_dim)

        # Q, K with σReparam; V plain
        QK = SigmaReparamLinear if sigma_reparam else nn.Linear
        self.W_Q = QK(token_dim, token_dim, bias=True)
        self.W_K = QK(token_dim, token_dim, bias=True)
        self.W_V = nn.Linear(token_dim, token_dim, bias=True)

        self.attn_drop = nn.Dropout(attn_dropout)

        self.to_out = nn.Sequential(
            nn.Linear(token_dim, token_dim),
            nn.Dropout(proj_dropout),
        )

        # Diagnostics — last attention matrix, [B, H, C, C]
        self.last_attn: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, C, T]
        Returns:
            [B, C, T]
        """
        B, C, T = x.shape
        h = self.n_heads

        z = self.norm(x)

        # Project Q, K, V then split into heads.
        # Resulting shapes: [B, h, C, d_k]
        q = self.W_Q(z).view(B, C, h, self.d_k).transpose(1, 2)
        k = self.W_K(z).view(B, C, h, self.d_k).transpose(1, 2)
        v = self.W_V(z).view(B, C, h, self.d_k).transpose(1, 2)

        # Scaled dot-product attention along the channel axis
        scale = 1.0 / (self.d_k ** 0.5)
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale     # [B, h, C, C]
        attn = F.softmax(scores, dim=-1)                          # [B, h, C, C]
        attn_d = self.attn_drop(attn)

        if self.store_attn:
            # Keep a detached copy on the same device for cheap inspection.
            # We don't want gradients flowing through this buffer.
            self.last_attn = attn.detach()

        out = torch.matmul(attn_d, v)                             # [B, h, C, d_k]
        out = out.transpose(1, 2).contiguous().view(B, C, T)      # [B, C, T]
        out = self.to_out(out)
        return out


# ============================================================================
#  Per-token FFN on `d`
# ============================================================================

class PerTokenFFN(nn.Module):
    """Position-wise FFN applied to every (b, c, n) patch embedding.

    The MLP weights are shared across all channels and all patch positions —
    exactly the FFN of a vanilla Transformer block, just with the "token"
    being (channel, patch). Pre-norm LN over `d`, then Linear(d -> d_ff) ->
    GELU -> Dropout -> Linear(d_ff -> d) -> Dropout.
    """

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff, bias=True),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model, bias=True),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, C, N, d]
        Returns:
            [B, C, N, d]
        """
        return self.ff(self.norm(x))


# ============================================================================
#  Flatten head (per-channel or shared)  — same idea as PatchTST's Flatten_Head
# ============================================================================

class FlattenHead(nn.Module):
    def __init__(self, individual: bool, n_vars: int, nf: int, target_window: int,
                 head_dropout: float = 0.0):
        super().__init__()
        self.individual = individual
        self.n_vars = n_vars

        if individual:
            self.linears = nn.ModuleList(
                [nn.Linear(nf, target_window) for _ in range(n_vars)]
            )
            self.dropouts = nn.ModuleList(
                [nn.Dropout(head_dropout) for _ in range(n_vars)]
            )
            self.flatten = nn.Flatten(start_dim=-2)
        else:
            self.flatten = nn.Flatten(start_dim=-2)
            self.linear = nn.Linear(nf, target_window)
            self.dropout = nn.Dropout(head_dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, C, d, N]   (PatchTST's convention — `d` is feature dim,
               flattened over the last two dims into N*d)
        Returns:
            [B, C, target_window]
        """
        if self.individual:
            outs = []
            for i in range(self.n_vars):
                z = self.flatten(x[:, i, :, :])         # [B, d*N]
                z = self.linears[i](z)
                z = self.dropouts[i](z)
                outs.append(z)
            return torch.stack(outs, dim=1)             # [B, C, target_window]
        else:
            z = self.flatten(x)                          # [B, C, d*N]
            z = self.linear(z)
            z = self.dropout(z)
            return z


# ============================================================================
#  Full backbone
# ============================================================================

class PatchSAMformer_backbone(nn.Module):
    """
    Args:
        c_in: number of channels (e.g. 7 for ETTh1, features='M')
        context_window: lookback length L (e.g. 336)
        target_window: forecast horizon H (e.g. 96)
        patch_len: P (e.g. 16)
        stride: S (e.g. 8)
        d_model: per-patch embedding dim d
        n_heads_attn: number of heads in channel attention (default 1)
        d_ff: hidden dim of the per-token FFN (e.g. 128)
        use_attention: turn channel-attention block on/off
        use_ffn: turn per-token FFN block on/off
        sigma_reparam: σReparam on Q,K (recommended True)
        attn_dropout / dropout / fc_dropout / head_dropout: PatchTST-style
            dropouts. ``dropout`` is the residual / embedding dropout,
            ``fc_dropout`` is unused here (kept for arg compatibility),
            ``head_dropout`` goes into the flatten head.
        padding_patch: 'end' or None (PatchTST's replication-pad).
        revin / affine / subtract_last: RevIN config.
        individual: per-channel head (True) vs shared (False).
        pe / learn_pe: positional encoding type. See PatchTST_layers.
        store_attn: store the last attention matrix for rank/entropy monitoring.
    """

    def __init__(
        self,
        c_in: int,
        context_window: int,
        target_window: int,
        patch_len: int,
        stride: int,
        d_model: int = 16,
        n_heads_attn: int = 1,
        d_ff: int = 128,
        use_attention: bool = True,
        use_ffn: bool = True,
        sigma_reparam: bool = True,
        attn_dropout: float = 0.0,
        dropout: float = 0.0,
        fc_dropout: float = 0.0,
        head_dropout: float = 0.0,
        padding_patch: str = "end",
        revin: bool = True,
        affine: bool = True,
        subtract_last: bool = False,
        individual: bool = False,
        pe: str = "zeros",
        learn_pe: bool = True,
        store_attn: bool = True,
    ):
        super().__init__()

        # ---- RevIN ----------------------------------------------------- #
        self.revin = revin
        if self.revin:
            self.revin_layer = RevIN(c_in, affine=affine, subtract_last=subtract_last)

        # ---- Patching -------------------------------------------------- #
        self.patch_len = patch_len
        self.stride = stride
        self.padding_patch = padding_patch
        patch_num = int((context_window - patch_len) / stride + 1)
        if padding_patch == "end":
            self.padding_patch_layer = nn.ReplicationPad1d((0, stride))
            patch_num += 1
        self.patch_num = patch_num
        self.d_model = d_model
        self.n_vars = c_in
        self.token_dim = patch_num * d_model           # T = N * d

        # ---- Patch embedding + PE  (PatchTST recipe) ------------------- #
        self.W_P = nn.Linear(patch_len, d_model)
        self.W_pos = positional_encoding(pe, learn_pe, patch_num, d_model)
        self.embed_dropout = nn.Dropout(dropout)

        # ---- Channel attention (optional) ------------------------------ #
        self.use_attention = use_attention
        if use_attention:
            self.channel_attn = ChannelAttention(
                token_dim=self.token_dim,
                n_heads=n_heads_attn,
                attn_dropout=attn_dropout,
                proj_dropout=dropout,
                sigma_reparam=sigma_reparam,
                store_attn=store_attn,
            )
            self.attn_residual_drop = nn.Dropout(dropout)

        # ---- Per-token FFN on `d` (optional) --------------------------- #
        self.use_ffn = use_ffn
        if use_ffn:
            self.ffn = PerTokenFFN(d_model=d_model, d_ff=d_ff, dropout=dropout)
            self.ffn_residual_drop = nn.Dropout(dropout)

        # ---- Flatten head --------------------------------------------- #
        self.head = FlattenHead(
            individual=individual,
            n_vars=c_in,
            nf=self.token_dim,
            target_window=target_window,
            head_dropout=head_dropout,
        )

    # ------------------------------------------------------------------ #
    # Forward
    # ------------------------------------------------------------------ #
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z: [B, C, L]
        Returns:
            [B, C, H]
        """
        # ------- RevIN norm -------
        if self.revin:
            z = z.permute(0, 2, 1)                  # [B, L, C]
            z = self.revin_layer(z, "norm")
            z = z.permute(0, 2, 1)                  # [B, C, L]

        # ------- Patching ---------
        if self.padding_patch == "end":
            z = self.padding_patch_layer(z)         # [B, C, L+S]
        # unfold returns [B, C, patch_num, patch_len]
        z = z.unfold(dimension=-1, size=self.patch_len, step=self.stride)

        # ------- Embedding + PE ---
        # Linear over patch_len -> d_model
        z = self.W_P(z)                              # [B, C, N, d]
        # Add positional encoding (broadcast over batch and channels)
        z = self.embed_dropout(z + self.W_pos)       # [B, C, N, d]

        B, C, N, d = z.shape
        assert N == self.patch_num and d == self.d_model

        # ------- Channel-attention block (over flattened tokens) ------
        # Flatten patches: [B, C, T] with T = N*d
        z_flat = z.reshape(B, C, N * d)

        if self.use_attention:
            attn_out = self.channel_attn(z_flat)             # pre-norm inside
            z_flat = z_flat + self.attn_residual_drop(attn_out)

        # ------- Per-token FFN on `d` (optional) ----------------------
        if self.use_ffn:
            z_2d = z_flat.reshape(B, C, N, d)
            ffn_out = self.ffn(z_2d)                          # pre-norm inside
            z_2d = z_2d + self.ffn_residual_drop(ffn_out)
            z_flat = z_2d.reshape(B, C, N * d)

        # ------- Flatten head -----------------------------------------
        # The head expects [B, C, d, N] to match PatchTST's Flatten_Head idiom.
        z_for_head = z_flat.reshape(B, C, N, d).permute(0, 1, 3, 2)   # [B,C,d,N]
        out = self.head(z_for_head)                                    # [B, C, H]

        # ------- RevIN denorm -----------------------------------------
        if self.revin:
            out = out.permute(0, 2, 1)              # [B, H, C]
            out = self.revin_layer(out, "denorm")
            out = out.permute(0, 2, 1)              # [B, C, H]

        return out
