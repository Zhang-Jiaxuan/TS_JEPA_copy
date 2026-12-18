"""Ablations for frozen TS-JEPA last-patch forecasting.

Modes:
  baseline: original summed-encoder linear head
  local:    baseline + last raw patch and frozen tokenizer token
  mlp:      baseline + unconstrained latent dynamics + local residual
  koopman:  baseline + spectral Koopman dynamics + local residual

Validation selects the epoch. Test is evaluated only after selection.
"""
import argparse
import copy
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from config.config_downstream import config
from main.utils import prepare_args
from src.data_loaders.data_loader import get_evaluation_loaders
from src.models.encoder import Encoder
from src.models.decoder import LinearDecoder


class SpectralKoopman(nn.Module):
    def __init__(self, dim):
        super().__init__()
        if dim < 4 or dim % 4:
            raise ValueError("Embedding dimension must be divisible by 4.")
        self.dim = dim
        self.slow_dim = dim // 2
        self.fast_pairs = (dim - self.slow_dim) // 2

        self.basis = nn.Parameter(torch.eye(dim))
        self.slow_logit = nn.Parameter(torch.zeros(self.slow_dim))
        self.fast_logit = nn.Parameter(torch.zeros(self.fast_pairs))
        self.angle_logit = nn.Parameter(
            torch.full((self.fast_pairs,), -2.0)
        )

    def forward(self, embeddings, steps=1):
        q, _ = torch.linalg.qr(self.basis)
        z = embeddings @ q
        slow = z[..., :self.slow_dim]
        fast = z[..., self.slow_dim:]

        slow_radius = 0.98 + 0.02 * torch.sigmoid(self.slow_logit)
        fast_radius = 0.80 + 0.199 * torch.sigmoid(self.fast_logit)
        angle = torch.pi * torch.sigmoid(self.angle_logit)

        slow_next = slow * slow_radius.pow(steps)
        pairs = fast.reshape(*fast.shape[:-1], self.fast_pairs, 2)
        a, b = pairs.unbind(dim=-1)
        c = torch.cos(steps * angle)
        s = torch.sin(steps * angle)
        scale = fast_radius.pow(steps)
        fast_next = torch.stack(
            (scale * (c * a - s * b), scale * (s * a + c * b)),
            dim=-1,
        ).flatten(start_dim=-2)

        return torch.cat((slow_next, fast_next), dim=-1) @ q.T


class MLPDynamics(nn.Module):
    """128->64->128 has approximately as many parameters as a 128x128 basis."""

    def __init__(self, dim):
        super().__init__()
        hidden = max(4, dim // 2)
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, embeddings, steps=1):
        for _ in range(steps):
            embeddings = self.net(embeddings)
        return embeddings


class ForecastHead(nn.Module):
    def __init__(self, dim, patch_size, mode):
        super().__init__()
        self.mode = mode
        self.baseline = LinearDecoder(
            emb_dim=dim, patch_size=patch_size
        )

        if mode in ("mlp", "koopman"):
            self.dynamics = (
                MLPDynamics(dim) if mode == "mlp"
                else SpectralKoopman(dim)
            )
        else:
            self.dynamics = None

        if mode != "baseline":
            self.local_residual = nn.Linear(
                dim + patch_size, patch_size
            )
            # All modes start from the same baseline-head form.
            nn.init.zeros_(self.local_residual.weight)
            nn.init.zeros_(self.local_residual.bias)

    def forward(self, encoded, tokens, context):
        prediction = self.baseline(encoded.sum(dim=1))
        if self.mode == "baseline":
            return prediction

        local_token = tokens[:, -1]
        if self.dynamics is not None:
            local_token = self.dynamics(local_token, steps=1)

        local_input = torch.cat(
            (local_token, context[:, -1]), dim=-1
        )
        return prediction + self.local_residual(local_input)

    def dynamics_loss(self, tokens):
        if self.dynamics is None:
            return tokens.new_zeros(())

        losses = []
        for steps in (1, 2):
            predicted = self.dynamics(
                tokens[:, :-steps], steps=steps
            )
            target = tokens[:, steps:]
            losses.append(F.mse_loss(predicted, target))
        return sum(losses) / len(losses)


def checkpoint_path(cfg):
    name = (
        f"lr_{cfg['lr_pretrain']}"
        f"_ema_momentum_{cfg['ema_pretrain']}"
        f"_mask_ratio_{cfg['mask_ratio']}"
        f"_ratio_patches_{cfg['ratio_patches']}"
        f"_encoder_{cfg['pretrain_encoder_embed_dim']}"
        f"_{cfg['pretrain_encoder_nhead']}"
        f"_{cfg['pretrain_encoder_num_layers']}"
        f"_predictor_{cfg['pretrain_decoder_embed_dim']}"
        f"_{cfg['pretrain_decoder_nhead']}"
        f"_{cfg['pretrain_decoder_num_layers']}"
        f"_epoch_{cfg['checkpoint_to_use']}.pt"
    )
    return Path(cfg["path_save"]) / name


@torch.no_grad()
def evaluate(encoder, head, series, context_size,
             patch_size, device, stride):
    encoder.eval()
    head.eval()
    history = context_size * patch_size
    if len(series) < history + patch_size:
        raise ValueError(
            f"Segment of length {len(series)} is too short; "
            f"need at least {history + patch_size}."
        )

    squared_error = 0.0
    absolute_error = 0.0
    persistence_squared_error = 0.0
    persistence_absolute_error = 0.0
    count = 0

    for start in range(
        0, len(series) - history - patch_size + 1, stride
    ):
        context = series[start:start + history].reshape(
            1, context_size, patch_size
        ).to(device)
        target = series[
            start + history:start + history + patch_size
        ].reshape(1, patch_size).to(device)

        encoded = encoder(context)
        tokens = encoder.tokenizer(context)
        prediction = head(encoded, tokens, context)
        persistence = context[:, -1]

        squared_error += (prediction - target).square().sum().item()
        absolute_error += (prediction - target).abs().sum().item()
        persistence_squared_error += (
            persistence - target
        ).square().sum().item()
        persistence_absolute_error += (
            persistence - target
        ).abs().sum().item()
        count += target.numel()

    return {
        "mse": squared_error / count,
        "mae": absolute_error / count,
        "persistence_mse": persistence_squared_error / count,
        "persistence_mae": persistence_absolute_error / count,
    }


def main():
    # Strip our options before the repository's prepare_args().
    extra = argparse.ArgumentParser(add_help=False)
    extra.add_argument(
        "--mode",
        choices=["baseline", "local", "mlp", "koopman"],
        default="baseline",
    )
    extra.add_argument(
        "--koopman", action="store_true",
        help="Backward-compatible alias for --mode koopman",
    )
    extra.add_argument("--epochs", type=int, default=100)
    extra.add_argument("--dyn_weight", type=float, default=0.1)
    extra.add_argument("--eval_stride", type=int, default=32)
    extra.add_argument("--eval_every", type=int, default=5)
    extra.add_argument("--seed", type=int, default=42)
    ours, remaining = extra.parse_known_args()
    sys.argv = [sys.argv[0], *remaining]
    cfg = prepare_args(config)

    if ours.koopman:
        ours.mode = "koopman"
    if ours.epochs < 1 or ours.eval_stride < 1:
        raise ValueError("epochs and eval_stride must be >= 1")
    if ours.eval_every < 1 or ours.dyn_weight < 0:
        raise ValueError("eval_every must be >= 1; dyn_weight >= 0")

    random.seed(ours.seed)
    np.random.seed(ours.seed)
    torch.manual_seed(ours.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(ours.seed)
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    data_path = f"./data/{cfg['data']}/{cfg['data']}.csv"
    loader = get_evaluation_loaders(
        data_path, cfg["batch_size"],
        cfg["ratio_patches"], cfg["mask_ratio"],
    )
    sample_context, sample_target = loader.dataset[0]
    context_size, patch_size = sample_context.shape
    if sample_target.numel() != patch_size:
        raise ValueError("Expected one next patch as the target.")

    dim = cfg["pretrain_encoder_embed_dim"]
    encoder = Encoder(
        num_patches=context_size,
        dim_in=patch_size,
        kernel_size=cfg["pretrain_encoder_kernel_size"],
        embed_dim=dim,
        embed_bias=cfg["pretrain_encoder_embed_bias"],
        nhead=cfg["pretrain_encoder_nhead"],
        num_layers=cfg["pretrain_encoder_num_layers"],
        jepa=True,
    ).to(device)

    path = checkpoint_path(cfg)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    checkpoint = torch.load(
        path, map_location="cpu", weights_only=False
    )
    encoder.load_state_dict(checkpoint["encoder"])
    encoder.eval()
    encoder.requires_grad_(False)

    head = ForecastHead(dim, patch_size, ours.mode).to(device)
    optimizer = torch.optim.AdamW(
        head.parameters(), lr=cfg["lr"]
    )
    print(
        f"mode={ours.mode} trainable_parameters="
        f"{sum(p.numel() for p in head.parameters())}"
    )

    best_val = float("inf")
    best_epoch = None
    best_state = None

    for epoch in range(1, ours.epochs + 1):
        head.train()
        forecast_total = 0.0
        dynamics_total = 0.0
        examples = 0

        for context, target in loader:
            context = context.to(device)
            target = target.to(device)
            with torch.no_grad():
                encoded = encoder(context)
                tokens = encoder.tokenizer(context)

            prediction = head(encoded, tokens, context)
            forecast_loss = F.mse_loss(prediction, target)
            dynamics_loss = head.dynamics_loss(tokens)
            loss = forecast_loss + (
                ours.dyn_weight * dynamics_loss
            )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            batch_size = context.size(0)
            forecast_total += forecast_loss.item() * batch_size
            dynamics_total += dynamics_loss.item() * batch_size
            examples += batch_size

        if epoch % ours.eval_every == 0 or epoch == ours.epochs:
            val = evaluate(
                encoder, head, loader.dataset.val_df,
                context_size, patch_size,
                device, ours.eval_stride,
            )
            if val["mse"] < best_val:
                best_val = val["mse"]
                best_epoch = epoch
                best_state = copy.deepcopy(head.state_dict())

            print(
                f"epoch={epoch} "
                f"train_forecast_mse={forecast_total/examples:.6f} "
                f"train_dynamics_mse={dynamics_total/examples:.6f} "
                f"val_mse={val['mse']:.6f} "
                f"val_mae={val['mae']:.6f}"
            )

    head.load_state_dict(best_state)
    test = evaluate(
        encoder, head, loader.dataset.test_df,
        context_size, patch_size,
        device, ours.eval_stride,
    )
    print(
        f"mode={ours.mode} best_epoch={best_epoch} "
        f"best_val_mse={best_val:.6f} "
        f"test_mse={test['mse']:.6f} "
        f"test_mae={test['mae']:.6f} "
        f"persistence_mse={test['persistence_mse']:.6f} "
        f"persistence_mae={test['persistence_mae']:.6f}"
    )


if __name__ == "__main__":
    main()