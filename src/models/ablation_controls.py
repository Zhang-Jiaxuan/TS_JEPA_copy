"""
Small ablation controls for the existing Koopman prior.

- original: unchanged matched_visible_moments path
- no-lag: retain only the all-visible second moment c_all
- shuffled-time: cyclically reassign visible online tokens to visible
  positions within each sample, only for moment matching
- IIDPrior: independent per-position Gaussian samples with shared
  trainable LayerNorm and the original fixed statistical projection
"""

import torch
import torch.nn as nn

from .koopman_prior import KoopmanPrior, matched_visible_moments


class IIDPrior(KoopmanPrior):
    """
    IID across batch and time before shared per-token LayerNorm.

    The inherited position buffer is retained for checkpoint compatibility
    and device tracking, but it is not added to the noise. Transformer
    blocks are removed. The inherited fixed projection is unchanged.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.blocks = nn.ModuleList()

    def forward(self, batch_size, num_patches):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if not 2 <= num_patches <= self.num_patches:
            raise ValueError("num_patches outside prior's supported range")

        noise = torch.randn(
            batch_size,
            num_patches,
            self.embed_dim,
            device=self.pos_embed.device,
            dtype=self.pos_embed.dtype,
        )
        return self.norm(noise)


def shuffle_online_time(online, positions, seed):
    """
    Reassign visible token vectors to visible positions within each sample.

    The same nonzero cyclic shift is applied across a sample's visible
    slots. The original positions and the prior remain unchanged.

    Returns:
        shuffled: [B, V, d]
        stats: counts for monitoring actual shuffled adjacent pairs

    A dedicated generator avoids consuming the training RNG. A nonzero
    shift guarantees token reassignment for V >= 2, but does not guarantee
    that every original adjacent relation is destroyed.
    """
    if online.ndim != 3 or positions.ndim != 2:
        raise ValueError("Expected online [B,V,d] and positions [B,V]")
    if online.shape[:2] != positions.shape:
        raise ValueError("online and positions shapes do not match")
    if positions.dtype != torch.long:
        raise ValueError("positions must have dtype torch.long")

    batch_size, visible, dim = online.shape
    if visible < 2:
        raise ValueError(
            "shuffled-time requires at least two visible tokens per sample"
        )

    generator = torch.Generator(device=online.device)
    generator.manual_seed(int(seed))

    shifts = torch.randint(
        1,
        visible,
        (batch_size, 1),
        device=online.device,
        generator=generator,
    )
    slots = torch.arange(visible, device=online.device).unsqueeze(0)
    permutation = (slots + shifts) % visible

    shuffled = online.gather(
        1, permutation.unsqueeze(-1).expand(-1, -1, dim)
    )

    # Which original position supplied each reassigned token?
    assigned_positions = positions.gather(1, permutation)

    # matched_visible_moments sorts positions before selecting pairs.
    sorted_positions, order = positions.sort(dim=1)
    assigned_sorted = assigned_positions.gather(1, order)

    valid = (sorted_positions[:, 1:] - sorted_positions[:, :-1]) == 1
    assigned_delta = assigned_sorted[:, 1:] - assigned_sorted[:, :-1]

    # A relation survives if the reassigned tokens were themselves
    # originally consecutive in the same forward direction.
    surviving = valid & (assigned_delta == 1)

    return shuffled, {
        "valid_pairs": int(valid.sum().item()),
        "surviving_forward_pairs": int(surviving.sum().item()),
        "visible_tokens": batch_size * visible,
        # Nonzero cyclic shift guarantees no slot maps to itself.
        "reassigned_tokens": batch_size * visible,
    }


def ablated_visible_moments(online, prior, positions, ablation, seed):
    """
    Return moments, valid-pair count, and shuffle-monitoring counts.

    original and iid-prior both use the original moment implementation.
    no-lag removes both pair-conditioned c00 and cross-time c01.
    shuffled-time changes only the online input to moment matching.
    """
    if ablation not in ("none", "no-lag", "shuffled-time", "iid-prior"):
        raise ValueError(f"Unknown ablation: {ablation}")

    stats = {
        "valid_pairs": 0,
        "surviving_forward_pairs": 0,
        "visible_tokens": 0,
        "reassigned_tokens": 0,
    }

    if ablation == "shuffled-time":
        online, stats = shuffle_online_time(online, positions, seed)

    online_moments, prior_moments, num_pairs = matched_visible_moments(
        online, prior, positions
    )

    if ablation == "no-lag":
        online_moments = (online_moments[0], None, None)
        prior_moments = (prior_moments[0], None, None)

    if ablation == "shuffled-time":
        if stats["valid_pairs"] != num_pairs:
            raise RuntimeError("Shuffle pair count differs from moment pair count")

    return online_moments, prior_moments, num_pairs, stats