"""
sam.py
======
Sharpness-Aware Minimization (Foret et al., ICLR 2021), PyTorch implementation.

This is a faithful port of davda54/sam (MIT). Two changes:

  1. We expose ``disable_running_stats`` / ``enable_running_stats`` helpers
     for BatchNorm safety (no-op in our PatchSAMformer since we use LayerNorm,
     but kept so the training loop is BN-safe by construction).

  2. ``rho`` is allowed to be per-parameter-group, matching davda54's API.

Two flavors of SAM live here:

  * SAM       — vanilla, ε* = ρ * g / ||g||_2
  * SAM(adaptive=True)  — ASAM (Kwon et al.), ε* = ρ * |w| * g / || |w| * g ||_2

Usage:

    base_opt = torch.optim.Adam
    optimizer = SAM(model.parameters(), base_opt, rho=0.5, adaptive=False, lr=1e-4)

    # First pass
    disable_running_stats(model)        # BN safety (no-op for LN-only models)
    loss = criterion(model(x), y)
    loss.backward()
    optimizer.first_step(zero_grad=True)

    # Second pass (perturbed weights)
    enable_running_stats(model)
    loss2 = criterion(model(x), y)
    loss2.backward()
    optimizer.second_step(zero_grad=True)
"""

from __future__ import annotations

from typing import Iterable

import torch
import torch.nn as nn


class SAM(torch.optim.Optimizer):
    """Sharpness-Aware Minimization optimizer wrapping a base optimizer."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        base_optimizer,
        rho: float = 0.05,
        adaptive: bool = False,
        **kwargs,
    ):
        assert rho >= 0.0, f"rho must be non-negative, got {rho}"

        defaults = dict(rho=rho, adaptive=adaptive, **kwargs)
        super().__init__(params, defaults)

        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
        # Keep both groups in sync — base_optimizer's groups become this one's
        self.param_groups = self.base_optimizer.param_groups
        self.defaults.update(self.base_optimizer.defaults)

    # ------------------------------------------------------------------ #
    # SAM steps
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def first_step(self, zero_grad: bool = False) -> None:
        """Move weights to w + ε*(w) where ε maximizes loss in ρ-ball.

        Must be called after the first backward pass.
        """
        grad_norm = self._grad_norm()
        for group in self.param_groups:
            scale = group["rho"] / (grad_norm + 1e-12)
            for p in group["params"]:
                if p.grad is None:
                    continue
                # Remember w; we will restore it in second_step.
                self.state[p]["old_p"] = p.data.clone()
                if group["adaptive"]:
                    e_w = (torch.pow(p, 2)) * p.grad * scale.to(p)
                else:
                    e_w = p.grad * scale.to(p)
                p.add_(e_w)

        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def second_step(self, zero_grad: bool = False) -> None:
        """Restore w (from before first_step) and apply the base optimizer step.

        Must be called after the second backward pass at the perturbed weights.
        """
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None or "old_p" not in self.state[p]:
                    continue
                p.data = self.state[p]["old_p"]  # restore w

        self.base_optimizer.step()  # apply gradient (computed at w + ε*) to w

        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def step(self, closure=None):
        """Closure-based one-call step (LBFGS-style API).

        Closure must be a callable that re-evaluates the model and returns the loss.
        The closure is invoked twice; the second time uses the perturbed weights.
        """
        assert closure is not None, "SAM.step requires a closure"
        closure = torch.enable_grad()(closure)  # backward needs grad enabled
        loss = closure()
        self.first_step(zero_grad=True)
        closure()
        self.second_step()
        return loss

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #

    def _grad_norm(self) -> torch.Tensor:
        # Use the device of the first param with a grad. Multi-device models
        # may have grads on different devices; we move them to a shared device
        # before stacking (matches davda54's reference impl).
        shared_device = self.param_groups[0]["params"][0].device
        norm = torch.norm(
            torch.stack(
                [
                    (
                        (torch.abs(p) if group["adaptive"] else 1.0) * p.grad
                    ).norm(p=2).to(shared_device)
                    for group in self.param_groups
                    for p in group["params"]
                    if p.grad is not None
                ]
            ),
            p=2,
        )
        return norm

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        # Keep groups synced after loading
        self.base_optimizer.param_groups = self.param_groups


# ---------------------------------------------------------------------- #
# BatchNorm safety helpers (no-op for LayerNorm-only models, but kept so
# the training loop is robust if a BN module sneaks in later).
# ---------------------------------------------------------------------- #

def disable_running_stats(model: nn.Module) -> None:
    """Set BN momentum to 0 so the perturbation pass does not update buffers."""
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.backup_momentum = m.momentum  # type: ignore[attr-defined]
            m.momentum = 0.0


def enable_running_stats(model: nn.Module) -> None:
    """Restore BN momentum that was zeroed by ``disable_running_stats``."""
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm) and hasattr(m, "backup_momentum"):
            m.momentum = m.backup_momentum  # type: ignore[attr-defined]
