"""
Unconditional Koopman-inspired prior for TS-JEPA, visible-token mode.

Assumptions:
    tokens:    [B, V, D], online encoder outputs
    positions: [B, V], original patch indices corresponding to tokens
    prior:     [B, N, D], generated independently of input content

The statistical branch uses a fixed shared projection and float32.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .utils.modules import Block


def _sincos_embedding(num_patches, embed_dim):
    """Same sin/cos ordering as the original TS-JEPA encoder."""
    if embed_dim % 2 != 0:
        raise ValueError("embed_dim must be even for sin/cos position embeddings")

    half = embed_dim // 2
    omega = torch.arange(half, dtype=torch.float32) / float(half)
    omega = 1.0 / (10000.0 ** omega)

    positions = torch.arange(num_patches, dtype=torch.float32)
    angles = positions[:, None] * omega[None, :]

    return torch.cat([angles.sin(), angles.cos()], dim=-1).unsqueeze(0)


class KoopmanPrior(nn.Module):
    """
    Unconditional prior:
        Gaussian noise + positional encoding -> Transformer -> LayerNorm.

    It receives no input patches or encoder outputs.
    """

    def __init__(
        self,
        num_patches,
        embed_dim,
        nhead,
        num_layers,
        stat_dim=32,
        projection_seed=2025,
    ):
        super().__init__()

        if num_patches < 2:
            raise ValueError("num_patches must be at least 2")
        if embed_dim % nhead != 0:
            raise ValueError("embed_dim must be divisible by nhead")
        if stat_dim < 0 or stat_dim > embed_dim:
            raise ValueError("stat_dim must be in [0, embed_dim]")

        self.num_patches = num_patches
        self.embed_dim = embed_dim
        self.stat_dim = embed_dim if stat_dim == 0 else stat_dim

        self.register_buffer(
            "pos_embed",
            _sincos_embedding(num_patches, embed_dim),
        )

        self.blocks = nn.ModuleList([
            Block(
                dim=embed_dim,
                num_heads=nhead,
                mlp_ratio=4.0,
                qkv_bias=True,
                qk_scale=None,
                drop=0.0,
                attn_drop=0.0,
                act_layer=nn.GELU,
                norm_layer=nn.LayerNorm,
            )
            for _ in range(num_layers)
        ])

        self.norm = nn.LayerNorm(embed_dim)

        # 0 means no projection. Otherwise generate once on CPU using
        # a dedicated RNG, then save it as part of state_dict().
        if stat_dim == 0:
            projection = torch.eye(embed_dim, dtype=torch.float32)
        else:
            generator = torch.Generator(device="cpu")
            generator.manual_seed(projection_seed)
            random_matrix = torch.randn(
                embed_dim,
                stat_dim,
                generator=generator,
                dtype=torch.float32,
            )
            projection = torch.linalg.qr(
                random_matrix,
                mode="reduced",
            ).Q

        self.register_buffer("projection", projection)

    def forward(self, batch_size, num_patches):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if not 2 <= num_patches <= self.num_patches:
            raise ValueError("num_patches outside prior's supported range")

        # The module's device and dtype determine where noise is generated.
        noise = torch.randn(
            batch_size,
            num_patches,
            self.embed_dim,
            device=self.pos_embed.device,
            dtype=self.pos_embed.dtype,
        )

        x = noise + self.pos_embed[:, :num_patches]
        for block in self.blocks:
            x = block(x, mask=None)

        return self.norm(x)

    def project_for_stats(self, x):
        """
        Parameter-free feature normalization followed by fixed projection.
        Does not modify the tensors used by original JEPA loss.
        """
        x = x.float()
        x = F.layer_norm(x, (x.size(-1),))
        return x @ self.projection.float()


def _moments(all_tokens, past, future):
    """Uncentered second moments; no transition moments if there are no pairs."""
    dim = all_tokens.size(-1)
    flat = all_tokens.reshape(-1, dim)

    if flat.size(0) == 0:
        raise ValueError("At least one visible token is required")

    c_all = (flat.T @ flat) / flat.size(0)

    if past.size(0) == 0:
        return c_all, None, None

    c00 = (past.T @ past) / past.size(0)
    c01 = (past.T @ future) / past.size(0)
    return c_all, c00, c01


def matched_visible_moments(online, prior, positions):
    """
    Match online and prior statistics using identical original positions.

    Args:
        online:    [B, V, d]
        prior:     [B, N, d]
        positions: [B, V], dtype long

    Returns:
        online moments, prior moments, number of valid adjacent pairs.
    """
    if online.ndim != 3 or prior.ndim != 3 or positions.ndim != 2:
        raise ValueError("Expected online/prior [B, *, d] and positions [B, V]")
    if online.shape[:2] != positions.shape:
        raise ValueError("online token positions do not match positions shape")
    if online.size(0) != prior.size(0) or online.size(-1) != prior.size(-1):
        raise ValueError("online and prior batch/feature dimensions must match")
    if positions.dtype != torch.long:
        raise ValueError("positions must have dtype torch.long")
    if positions.size(1) < 1:
        raise ValueError("At least one visible token is required")

    # Sort both the positions and corresponding online tokens.
    sorted_positions, order = positions.sort(dim=1)
    online_sorted = online.gather(
        1,
        order.unsqueeze(-1).expand(-1, -1, online.size(-1)),
    )

    if bool((sorted_positions < 0).any()) or bool(
        (sorted_positions >= prior.size(1)).any()
    ):
        raise ValueError("positions outside the prior time axis")

    if sorted_positions.size(1) > 1 and bool(
        (sorted_positions[:, 1:] == sorted_positions[:, :-1]).any()
    ):
        raise ValueError("duplicate visible positions in a sample")

    prior_selected = prior.gather(
        1,
        sorted_positions.unsqueeze(-1).expand(-1, -1, prior.size(-1)),
    )

    valid = (sorted_positions[:, 1:] - sorted_positions[:, :-1]) == 1

    online_past = online_sorted[:, :-1][valid]
    online_future = online_sorted[:, 1:][valid]
    prior_past = prior_selected[:, :-1][valid]
    prior_future = prior_selected[:, 1:][valid]

    online_moments = _moments(online_sorted, online_past, online_future)
    prior_moments = _moments(prior_selected, prior_past, prior_future)

    return online_moments, prior_moments, int(valid.sum().item())


def moment_distance(online_moments, prior_moments, detach_side):
    """
    detach_side='prior': update online path only.
    detach_side='online': update prior path only.

    Uses an element-wise mean for each moment matrix.
    """
    if detach_side not in ("prior", "online"):
        raise ValueError("detach_side must be 'prior' or 'online'")

    result = None

    for online_moment, prior_moment in zip(online_moments, prior_moments):
        if online_moment is None:
            if prior_moment is not None:
                raise ValueError("Moment availability differs between sides")
            continue

        if prior_moment is None:
            raise ValueError("Moment availability differs between sides")

        if detach_side == "prior":
            prior_moment = prior_moment.detach()
        else:
            online_moment = online_moment.detach()

        term = (online_moment - prior_moment).square().mean()
        result = term if result is None else result + term

    return result


def _fit_operator(past, future, ridge):
    """Ridge regression using mean, rather than summed, second moments."""
    if ridge <= 0:
        raise ValueError("ridge must be positive")
    if past.size(0) == 0:
        raise ValueError("Cannot fit an operator without transitions")

    dim = past.size(-1)
    c00 = (past.T @ past) / past.size(0)
    c01 = (past.T @ future) / past.size(0)

    identity = torch.eye(dim, device=past.device, dtype=past.dtype)
    return torch.linalg.solve(c00 + ridge * identity, c01)


def prior_dynamics_loss(projected_prior, ridge=1e-2, eps=1e-8):
    """
    Fit and evaluate K on the same batch of prior transitions.

    K remains differentiable through torch.linalg.solve.
    The loss is relative squared prediction error.
    """
    if projected_prior.ndim != 3 or projected_prior.size(1) < 2:
        raise ValueError("projected_prior must have shape [B, N>=2, d]")

    z = projected_prior.float()
    dim = z.size(-1)

    past = z[:, :-1].reshape(-1, dim)
    future = z[:, 1:].reshape(-1, dim)

    operator = _fit_operator(past, future, ridge)
    prediction = past @ operator

    loss = (prediction - future).square().sum()
    loss = loss / (future.square().sum() + eps)

    return loss, operator


@torch.no_grad()
def heldout_prior_error(projected_prior, ridge=1e-2, eps=1e-8):
    """
    Diagnostic only: fit K on the first half of prior samples, evaluate
    on the remaining samples. Returns None if B < 2.
    """
    z = projected_prior.detach().float()
    batch_size, _, dim = z.shape

    if batch_size < 2:
        return None

    split = batch_size // 2
    fit = z[:split]
    test = z[split:]

    fit_past = fit[:, :-1].reshape(-1, dim)
    fit_future = fit[:, 1:].reshape(-1, dim)

    test_past = test[:, :-1].reshape(-1, dim)
    test_future = test[:, 1:].reshape(-1, dim)

    operator = _fit_operator(fit_past, fit_future, ridge)
    prediction = test_past @ operator

    error = (prediction - test_future).square().sum()
    return error / (test_future.square().sum() + eps)