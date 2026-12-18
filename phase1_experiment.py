"""
Phase 1: mask-fixed TS-JEPA baseline vs V-mode Koopman prior.

Run from the repository root.

Important:
  * This script does not modify pretrain.py or the original evaluation script.
  * The short-horizon evaluation protocol is explicitly implemented below and
    is not guaranteed to reproduce eval_forecast_last_pred.py exactly.
  * Checkpoints are final-state snapshots, not resumable training checkpoints.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import shutil
import statistics
import subprocess
import sys
import time
import traceback
from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from main.utils import init_weights
from src.data_loaders.data_loader import get_jepa_loaders, get_evaluation_loaders
from src.models.encoder import Encoder
from src.models.predictor import Predictor
from src.models.decoder import LinearDecoder
from src.models.utils.mask_utils import apply_mask
from src.models.koopman_prior import (
    KoopmanPrior,
    heldout_prior_error,
    matched_visible_moments,
    moment_distance,
    prior_dynamics_loss,
)
from src.models.ablation_controls import IIDPrior, ablated_visible_moments


ROOT = Path(__file__).resolve().parent


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@contextmanager
def isolated_torch_rng(seed, device):
    """
    Keep prior initialization/sampling from consuming the global torch RNG
    used by the data loader. Python random is not used by the prior.
    """
    devices = []
    if device.type == "cuda":
        devices = [device.index if device.index is not None else torch.cuda.current_device()]

    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed(seed)
        yield


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def json_write(path, data):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    os.replace(tmp, path)


def append_jsonl(path, data):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n")


def finite_float(tensor, name):
    value = float(tensor.detach().cpu().item())
    if not math.isfinite(value):
        raise RuntimeError(f"Non-finite value for {name}: {value}")
    return value


def git_info():
    def run(*args):
        try:
            return subprocess.check_output(
                ["git", *args],
                cwd=ROOT,
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        except Exception:
            return None

    return {
        "commit": run("rev-parse", "HEAD"),
        "status": run("status", "--short"),
        "diff": run("diff"),
    }


def preflight(data_paths):
    # Confirm the exact mask bug fixed in the user's local repository.
    x = torch.tensor([
        [[0.0], [1.0], [2.0]],
        [[10.0], [11.0], [12.0]],
    ])
    indices = torch.tensor([[0, 2], [1, 2]], dtype=torch.long)
    expected = torch.tensor([
        [[0.0], [2.0]],
        [[11.0], [12.0]],
    ])
    actual = apply_mask(x, indices)
    if not torch.equal(actual, expected):
        raise RuntimeError(
            "Mask preflight failed: apply_mask(x, [B,K] tensor) "
            "does not index each batch sample correctly."
        )

    for name, path in data_paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"{name} CSV not found: {path}")
        columns = pd.read_csv(path, nrows=0).columns
        missing = {"date", "OT"} - set(columns)
        if missing:
            raise ValueError(f"{path}: missing required columns: {sorted(missing)}")

    print("[preflight] mask and dataset columns OK", flush=True)


def loss_pred(pred, target):
    # Equivalent to original loss_pred for the current tensor output:
    # each batch element has the same shape.
    return F.l1_loss(pred, target, reduction="mean")


def sample_variance_floor(tokens, target_std=0.1, eps=1e-4):
    """
    tokens: [B, T, D]

    对每个样本，先在 token 维度求平均，再计算各特征维度
    的跨样本标准差，并对低于目标的部分施加惩罚。

    每个 token 先做无参数 LayerNorm，减轻纯幅值变化的影响。
    不使用 prior 的固定投影，因此作用于完整 D 维空间。

    注意：
      - 只约束“样本平均表示”的跨样本变化；
      - 不保证每个时间位置或每个方向都不坍塌；
      - prior 是无条件噪声模型，这个约束可能鼓励保留噪声，
        不等同于鼓励有意义的动力学。
    """
    if tokens.ndim != 3:
        raise ValueError("Expected tokens with shape [B, T, D]")

    if tokens.size(0) < 2:
        # 最后一个 batch 可能只有一个样本，无法估计跨样本方差。
        return tokens.new_zeros(())

    normalized = F.layer_norm(
        tokens.float(),
        (tokens.size(-1),),
    )

    sample_repr = normalized.mean(dim=1)  # [B, D]
    variance = sample_repr.var(dim=0, unbiased=False)
    std = torch.sqrt(variance + eps)

    return F.relu(target_std - std).mean()


def grad_diagnostics(loss1, weighted_loss2, encoder):
    params = [p for p in encoder.parameters() if p.requires_grad]

    g1 = torch.autograd.grad(
        loss1, params, retain_graph=True, allow_unused=True
    )
    g2 = torch.autograd.grad(
        weighted_loss2, params, retain_graph=True, allow_unused=True
    )

    # Accumulate in float64 for a stable scalar diagnostic.
    norm1_sq = 0.0
    norm2_sq = 0.0
    dot = 0.0

    for a, b in zip(g1, g2):
        if a is not None:
            a64 = a.detach().double()
            norm1_sq += float((a64 * a64).sum().cpu())
        if b is not None:
            b64 = b.detach().double()
            norm2_sq += float((b64 * b64).sum().cpu())
        if a is not None and b is not None:
            dot += float((a.detach().double() * b.detach().double()).sum().cpu())

    n1 = math.sqrt(norm1_sq)
    n2 = math.sqrt(norm2_sq)

    return {
        "grad_loss1": n1,
        "grad_loss2_weighted": n2,
        "grad_ratio": n2 / n1 if n1 > 1e-12 else None,
        "grad_cosine": dot / (n1 * n2) if n1 > 1e-12 and n2 > 1e-12 else None,
    }


def build_models(args, loader, device):
    sample = loader.dataset[0][0]
    num_patches = len(sample)
    input_dim = len(sample[0])

    encoder = Encoder(
        num_patches=num_patches,
        dim_in=input_dim,
        kernel_size=args.encoder_kernel_size,
        embed_dim=args.embed_dim,
        embed_bias=True,
        nhead=args.encoder_nhead,
        num_layers=args.encoder_layers,
        jepa=True,
    )

    predictor = Predictor(
        num_patches=num_patches,
        encoder_embed_dim=args.embed_dim,
        predictor_embed_dim=args.predictor_embed,
        nhead=args.predictor_nhead,
        num_layers=args.predictor_layers,
    )

    for module in encoder.modules():
        init_weights(module)
    for module in predictor.modules():
        init_weights(module)

    return encoder.to(device), predictor.to(device), num_patches, input_dim


def train_one(args, dataset, mode, seed, run_dir, device, data_path):
    seed_everything(seed)

    loader = get_jepa_loaders(
        str(data_path),
        args.batch_size,
        args.ratio_patches,
        args.mask_ratio,
    )
    if len(loader) == 0:
        raise RuntimeError("Pretraining loader has zero batches")

    encoder, predictor, num_patches, input_dim = build_models(args, loader, device)

    import copy
    encoder_ema = copy.deepcopy(encoder)
    for p in encoder_ema.parameters():
        p.requires_grad_(False)

    prior = None
    groups = [
        {"params": encoder.parameters()},
        {"params": predictor.parameters()},
    ]

    if mode == "v":
        # Isolate prior initialization from the training/data RNG.
        # with isolated_torch_rng(seed + 1_000_000, device):
        #     prior = KoopmanPrior(
        with isolated_torch_rng(seed + 1_000_000, device):
            prior_class = IIDPrior if args.ablation == "iid-prior" else KoopmanPrior
            prior = prior_class(
                num_patches=num_patches,
                embed_dim=args.embed_dim,
                nhead=args.prior_nhead,
                num_layers=args.prior_layers,
                stat_dim=args.stat_dim,
                projection_seed=args.projection_seed,
            ).to(device)
        groups.append({"params": prior.parameters()})

    optimizer = torch.optim.AdamW(groups, lr=args.pretrain_lr)
    scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=1.0,
        end_factor=0.5,
        total_iters=args.epochs,
    )

    metrics_path = run_dir / "train.jsonl"
    global_step = 0

    for epoch in range(args.epochs):
        # Matches the ordering in the supplied pretrain.py.
        scheduler.step()

        # Matches the original per-epoch EMA scheduler formula.
        momentum = (
            args.ema_momentum
            + epoch * (1.0 - args.ema_momentum)
            / (args.epochs * args.ipe_scale)
        )

        encoder.train()
        predictor.train()
        if prior is not None:
            prior.train()

        sums = defaultdict(float)
        batch_count = 0
        zero_pair_batches = 0
        diagnostic = None

        for patches, masks, non_masks in loader:
            patches = patches.to(device)
            masks = masks.to(device)
            non_masks = non_masks.to(device)
            optimizer.zero_grad(set_to_none=True)

            with torch.no_grad():
                target = encoder_ema(patches)
                target = F.layer_norm(target, (target.size(-1),))
                target = apply_mask(target, masks)

            tokens = encoder(patches, mask=non_masks)
            pred = predictor(tokens, mask=masks, non_masks=non_masks)
            loss1 = loss_pred(pred, target)

            loss = loss1
            losses = {"loss1": loss1}
            num_pairs = None

            if prior is not None:
                # Prior RNG is isolated for each batch. This keeps model
                # sampling from advancing the loader's global torch RNG.
                with isolated_torch_rng(seed + 2_000_000 + global_step, device):
                    p = prior(patches.size(0), patches.size(1))

                h_stat = prior.project_for_stats(tokens)
                p_stat = prior.project_for_stats(p)

                # h_moments, p_moments, num_pairs = matched_visible_moments(
                #     h_stat, p_stat, non_masks
                # )
                h_moments, p_moments, num_pairs, shuffle_stats = (
                    ablated_visible_moments(
                        h_stat,
                        p_stat,
                        non_masks,
                        ablation=args.ablation,
                        seed=seed + 3_000_000 + global_step,
                    )
                )

                if args.ablation == "shuffled-time":
                    sums["shuffle_valid_pairs"] += shuffle_stats["valid_pairs"]
                    sums["shuffle_surviving_pairs"] += (
                        shuffle_stats["surviving_forward_pairs"]
                    )
                    sums["shuffle_visible_tokens"] += shuffle_stats["visible_tokens"]
                    sums["shuffle_reassigned_tokens"] += (
                        shuffle_stats["reassigned_tokens"]
                    )


                loss2 = moment_distance(
                    h_moments, p_moments, detach_side="prior"
                )
                loss_pm = moment_distance(
                    h_moments, p_moments, detach_side="online"
                )
                loss3, _ = prior_dynamics_loss(
                    p_stat, ridge=args.ridge
                )

                factor = (
                    1.0 if args.warmup_epochs <= 0
                    else min(1.0, (epoch + 1) / args.warmup_epochs)
                )
                weighted_loss2 = args.loss2_weight * factor * loss2
                # loss = (
                #     loss1
                #     + weighted_loss2
                #     + args.pm_weight * loss_pm
                #     + args.loss3_weight * loss3
                # )
                # losses.update({
                #     "loss2": loss2,
                #     "loss_pm": loss_pm,
                #     "loss3": loss3,
                # })

                # 两项分别控制，默认权重为 0，因此默认不改变原 V 版目标。
                var_encoder = sample_variance_floor(
                    tokens,
                    target_std=args.var_target_std,
                )
                var_prior = sample_variance_floor(
                    p,
                    target_std=args.var_target_std,
                )

                loss = (
                    loss1
                    + weighted_loss2
                    + args.pm_weight * loss_pm
                    + args.loss3_weight * loss3
                    + args.var_encoder_weight * var_encoder
                    + args.var_prior_weight * var_prior
                )

                losses.update({
                    "loss2": loss2,
                    "loss_pm": loss_pm,
                    "loss3": loss3,
                    "var_encoder": var_encoder,
                    "var_prior": var_prior,
                })






                if num_pairs == 0:
                    zero_pair_batches += 1
                sums["pairs"] += num_pairs

                # Diagnostic batch sampled at a fixed epoch interval.
                if (
                    batch_count == 0
                    and (epoch % args.diag_every == 0 or epoch == args.epochs - 1)
                ):
                    diagnostic = grad_diagnostics(loss1, weighted_loss2, encoder)
                    if args.var_encoder_weight > 0:
                        var_diag = grad_diagnostics(
                            loss1,
                            args.var_encoder_weight * var_encoder,
                            encoder,
                        )
                        diagnostic["grad_var_encoder_weighted"] = (
                            var_diag["grad_loss2_weighted"]
                        )
                        diagnostic["grad_var_encoder_ratio"] = var_diag["grad_ratio"]
                        diagnostic["grad_var_encoder_cosine"] = var_diag["grad_cosine"]

                    with torch.no_grad():
                        holdout = heldout_prior_error(p_stat, ridge=args.ridge)
                        diagnostic["prior_holdout"] = (
                            None if holdout is None
                            else finite_float(holdout, "prior_holdout")
                        )
                        # Across samples at each visible slot; mask positions
                        # differ across samples, so this is only a proxy.
                        diagnostic["online_slot_batch_var"] = finite_float(
                            h_stat.var(dim=0, unbiased=False).mean(),
                            "online_slot_batch_var",
                        )
                        diagnostic["prior_batch_var"] = finite_float(
                            p_stat.var(dim=0, unbiased=False).mean(),
                            "prior_batch_var",
                        )
                        diagnostic["prior_time_var"] = finite_float(
                            p_stat.var(dim=1, unbiased=False).mean(),
                            "prior_time_var",
                        )
                        diagnostic["loss2_weight_effective"] = (
                            args.loss2_weight * factor
                        )

            # Stop a failed run rather than saving a meaningless checkpoint.
            for name, value in losses.items():
                sums[name] += finite_float(value, name)
            sums["total"] += finite_float(loss, "total")

            loss.backward()
            optimizer.step()

            with torch.no_grad():
                for p_online, p_ema in zip(
                    encoder.parameters(), encoder_ema.parameters()
                ):
                    p_ema.mul_(momentum).add_(
                        p_online, alpha=1.0 - momentum
                    )

            batch_count += 1
            global_step += 1

        row = {
            "epoch": epoch,
            "batches": batch_count,
            "lr": optimizer.param_groups[0]["lr"],
            "ema_momentum": momentum,
            "loss1_mean": sums["loss1"] / batch_count,
            "total_mean": sums["total"] / batch_count,
        }

        if prior is not None:
            row.update({
                "loss2_mean": sums["loss2"] / batch_count,
                "loss_pm_mean": sums["loss_pm"] / batch_count,
                "loss3_mean": sums["loss3"] / batch_count,
                "var_encoder_mean": sums["var_encoder"] / batch_count,
                "var_prior_mean": sums["var_prior"] / batch_count,
                "pairs_mean_per_batch": sums["pairs"] / batch_count,
                "zero_pair_batch_fraction": zero_pair_batches / batch_count,
            })
            if diagnostic is not None:
                row.update(diagnostic)

        append_jsonl(metrics_path, row)

        if epoch % args.print_every == 0 or epoch == args.epochs - 1:
            print(
                f"[{dataset}/{mode}/seed={seed}] "
                + json.dumps(row, ensure_ascii=False),
                flush=True,
            )

    checkpoint = {
        "encoder": encoder.state_dict(),
        "predictor": predictor.state_dict(),
        "encoder_ema": encoder_ema.state_dict(),
        "epoch": args.epochs - 1,
        "completed_epochs": args.epochs,
        "dataset": dataset,
        "mode": mode,
        "seed": seed,
        "num_patches": num_patches,
        "input_dim": input_dim,
        "args": vars(args),
    }
    if prior is not None:
        checkpoint["koopman_prior"] = prior.state_dict()

    checkpoint_path = run_dir / "final.pt"
    torch.save(checkpoint, checkpoint_path)
    return encoder, checkpoint_path


def evaluate_one(args, encoder, dataset, seed, run_dir, device, data_path):
    """
    Explicit evaluation protocol:
      train: original get_evaluation_loaders() training split and windows;
      test: observed 320-point history -> next 32-point patch;
            score only the last value of that patch;
      stride: 32 time points.

    This is NOT asserted to be identical to the original eval script.
    """
    eval_seed = seed + 10_000_000
    seed_everything(eval_seed)

    loader = get_evaluation_loaders(
        str(data_path),
        args.batch_size,
        args.ratio_patches,
        args.mask_ratio,
    )
    if len(loader) == 0:
        raise RuntimeError("Evaluation training loader has zero batches")

    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad_(False)

    decoder = LinearDecoder(
        emb_dim=args.embed_dim,
        patch_size=32,
    ).to(device)
    optimizer = torch.optim.AdamW(decoder.parameters(), lr=args.eval_lr)

    for epoch in range(args.eval_epochs):
        decoder.train()
        total = 0.0
        count = 0

        for context_patches, target_patch in loader:
            context_patches = context_patches.to(device)
            target_patch = target_patch.to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                encoded = encoder(context_patches)

            predicted = decoder(encoded.sum(dim=1))
            if predicted.shape != target_patch.shape:
                raise RuntimeError(
                    f"Decoder/target shape mismatch: "
                    f"{tuple(predicted.shape)} vs {tuple(target_patch.shape)}"
                )

            loss = F.mse_loss(predicted, target_patch)
            finite_float(loss, "eval_train_loss")
            loss.backward()
            optimizer.step()

            total += loss.item()
            count += 1

        if epoch % args.print_every == 0 or epoch == args.eval_epochs - 1:
            print(
                f"[eval/{dataset}/seed={seed}] "
                f"epoch={epoch} train_mse={total / count:.8f}",
                flush=True,
            )

    # test = loader.dataset.test_df.detach().cpu().reshape(-1)
    if args.eval_split == "val":
        if not hasattr(loader.dataset, "val_df"):
            raise AttributeError(
                "EvaluationDataLoader has no val_df. "
                "Please check src/data_loaders/data_class.py."
            )
        selected_split = loader.dataset.val_df
    else:
        selected_split = loader.dataset.test_df

    # 变量名保留为 test，避免改动下面的窗口循环；
    # 实际取的是 args.eval_split 指定的数据。
    test = selected_split.detach().cpu().reshape(-1)

    context_length = 320
    horizon = 32
    stride = 32

    if len(test) < context_length + horizon:
        raise RuntimeError(
            f"Test split too short: {len(test)} values; "
            f"need at least {context_length + horizon}"
        )

    predictions = []
    targets = []

    decoder.eval()
    with torch.no_grad():
        for start in range(
            0, len(test) - context_length - horizon + 1, stride
        ):
            context = test[start:start + context_length]
            target = test[start + context_length + horizon - 1]

            context = context.reshape(1, 10, 32).to(device)
            encoded = encoder(context)
            predicted_patch = decoder(encoded.sum(dim=1))

            predictions.append(float(predicted_patch[0, -1].cpu()))
            targets.append(float(target))

    pred = np.asarray(predictions, dtype=np.float64)
    true = np.asarray(targets, dtype=np.float64)

    mse = float(np.mean((pred - true) ** 2))
    mae = float(np.mean(np.abs(pred - true)))

    if not math.isfinite(mse) or not math.isfinite(mae):
        raise RuntimeError("Non-finite evaluation metric")

    result = {
        "dataset": dataset,
        "seed": seed,
        "eval_seed": eval_seed,
        "mse": mse,
        "mae": mae,
        "test_windows": len(targets),
        "eval_split": args.eval_split,
        "context_points": context_length,
        "forecast_patch_points": horizon,
        "scored_value": "last point of next patch",
        "test_stride": stride,
        "encoder_frozen": True,
        "normalization": "statistics fitted on training split only",
    }

    torch.save(
        {"decoder": decoder.state_dict(), "result": result},
        run_dir / "decoder.pt",
    )
    json_write(run_dir / "eval.json", result)
    return result


def mean_std(values):
    if not values:
        return "N/A"
    mean = statistics.mean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return f"{mean:.6f} ± {std:.6f} (n={len(values)})"


def write_reports(output_dir, results, failures, args):
    csv_path = output_dir / "results.csv"
    fields = [
        "dataset", "mode", "seed", "mse", "mae",
        "test_windows", "checkpoint",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in results:
            writer.writerow({key: row[key] for key in fields})

    json_write(output_dir / "failures.json", failures)

    lines = [
        "# Phase 1 experiment summary",
        "",
        "Protocol: frozen encoder, train linear next-patch decoder, "
        "score last value of next 32-point patch.",
        "",
        "These scores are not claimed to reproduce the original evaluation script.",
        "",
        "Values: mean ± sample standard deviation; paired differences use "
        "only matching successful seeds.",
        "",
        "| Dataset | Mode | MSE | MAE |",
        "|---|---|---:|---:|",
    ]

    for dataset in args.datasets:
        # for mode in ("baseline", "v"):
        for mode in args.modes:
            rows = [
                r for r in results
                if r["dataset"] == dataset and r["mode"] == mode
            ]
            lines.append(
                f"| {dataset} | {mode} | "
                f"{mean_std([r['mse'] for r in rows])} | "
                f"{mean_std([r['mae'] for r in rows])} |"
            )

    lines += [
        "",
        "## Paired differences: V minus baseline",
        "",
        "| Dataset | MSE difference | MAE difference |",
        "|---|---:|---:|",
    ]

    for dataset in args.datasets:
        base = {
            r["seed"]: r for r in results
            if r["dataset"] == dataset and r["mode"] == "baseline"
        }
        v = {
            r["seed"]: r for r in results
            if r["dataset"] == dataset and r["mode"] == "v"
        }
        common = sorted(set(base) & set(v))
        dmse = [v[s]["mse"] - base[s]["mse"] for s in common]
        dmae = [v[s]["mae"] - base[s]["mae"] for s in common]

        lines.append(
            f"| {dataset} | {mean_std(dmse)} | {mean_std(dmae)} |"
        )

    lines += [
        "",
        f"Successful runs: {len(results)}",
        f"Failed runs: {len(failures)}",
        "",
        "Inspect each V run's train.jsonl for loss, pair count, "
        "prior holdout error and sampled gradient diagnostics.",
        "",
        "Do not select hyperparameters on the test split; "
        "this report is a fixed-configuration comparison.",
    ]

    if failures:
        lines += ["", "## Failures", ""]
        for failure in failures:
            lines.append(
                f"- {failure['dataset']}/{failure['mode']}/"
                f"seed={failure['seed']}: {failure['error']}"
            )

    (output_dir / "summary.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--datasets", nargs="+", default=["weather", "ETTh1", "ETTm1"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2025])
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:0")
    parser.add_argument("--fail-fast", action="store_true")

    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--eval-epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--pretrain-lr", type=float, default=1e-7)
    parser.add_argument("--eval-lr", type=float, default=1e-4)
    parser.add_argument("--ema-momentum", type=float, default=0.998)
    parser.add_argument("--ipe-scale", type=float, default=1.25)
    parser.add_argument("--ratio-patches", type=int, default=10)
    parser.add_argument("--mask-ratio", type=float, default=0.7)

    parser.add_argument("--embed-dim", type=int, default=128)
    parser.add_argument("--encoder-nhead", type=int, default=2)
    parser.add_argument("--encoder-layers", type=int, default=1)
    parser.add_argument("--encoder-kernel-size", type=int, default=3)
    parser.add_argument("--predictor-embed", type=int, default=128)
    parser.add_argument("--predictor-nhead", type=int, default=2)
    parser.add_argument("--predictor-layers", type=int, default=1)

    parser.add_argument("--prior-nhead", type=int, default=2)
    parser.add_argument("--prior-layers", type=int, default=1)
    parser.add_argument("--stat-dim", type=int, default=32)
    parser.add_argument("--projection-seed", type=int, default=2025)
    parser.add_argument("--ridge", type=float, default=0.01)
    parser.add_argument("--loss2-weight", type=float, default=1.0)
    parser.add_argument("--pm-weight", type=float, default=1.0)
    parser.add_argument("--loss3-weight", type=float, default=0.01)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    # 只运行指定模型，避免每个 V 消融重复训练 baseline。
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=["baseline", "v"],
        default=["baseline", "v"],
    )

    # 本轮消融只用验证集选配置；默认仍保留原来的 test 行为。
    parser.add_argument(
        "--eval-split",
        choices=["val", "test"],
        default="test",
    )

    # 分开控制 encoder 和 prior 的方差约束。
    parser.add_argument("--var-encoder-weight", type=float, default=0.0)
    parser.add_argument("--var-prior-weight", type=float, default=0.0)
    parser.add_argument("--var-target-std", type=float, default=0.1)

    parser.add_argument("--diag-every", type=int, default=100)
    parser.add_argument("--print-every", type=int, default=10)
    parser.add_argument(
        "--ablation",
        choices=["none", "no-lag", "shuffled-time", "iid-prior"],
        default="none",
        help="V-mode ablation; default preserves the original V path.",
    )

    
    args = parser.parse_args()

    if args.epochs < 1 or args.eval_epochs < 1:
        parser.error("--epochs and --eval-epochs must be positive")
    if args.batch_size < 1 or args.diag_every < 1 or args.print_every < 1:
        parser.error("batch size and logging intervals must be positive")
    if not 0 < args.mask_ratio < 1:
        parser.error("--mask-ratio must be between 0 and 1")
    if args.ipe_scale <= 0 or args.ridge <= 0:
        parser.error("--ipe-scale and --ridge must be positive")
    if args.embed_dim % args.encoder_nhead or args.embed_dim % args.prior_nhead:
        parser.error("embed-dim must be divisible by encoder/prior heads")
    if args.predictor_embed % args.predictor_nhead:
        parser.error("predictor-embed must be divisible by predictor heads")
    if args.stat_dim < 0 or args.stat_dim > args.embed_dim:
        parser.error("stat-dim must be 0 or between 1 and embed-dim")
    if len(set(args.datasets)) != len(args.datasets):
        parser.error("datasets must not contain duplicates")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("seeds must not contain duplicates")
    if len(set(args.modes)) != len(args.modes):
        parser.error("modes must not contain duplicates")

    if args.var_encoder_weight < 0 or args.var_prior_weight < 0:
        parser.error("variance weights must be non-negative")

    if args.var_target_std <= 0:
        parser.error("--var-target-std must be positive")

    if args.ablation == "iid-prior" and args.loss3_weight != 0:
        parser.error(
            "--ablation iid-prior requires --loss3-weight 0; "
            "compare it primarily with the original prior at loss3-weight=0"
        )

    return args


def main():
    os.chdir(ROOT)
    args = parse_args()

    if args.device == "auto":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    data_paths = {
        name: ROOT / "data" / name / f"{name}.csv"
        for name in args.datasets
    }
    preflight(data_paths)

    # Never reuse an existing output directory or silently overwrite results.
    output_dir = Path(args.output).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=False)

    snapshot = output_dir / "code_snapshot"
    snapshot.mkdir()

    source_files = [
        "phase1_experiment.py",
        "src/models/koopman_prior.py",
        "src/models/encoder.py",
        "src/models/predictor.py",
        "src/models/decoder.py",
        "src/models/tokenizer.py",
        "src/models/utils/mask_utils.py",
        "src/models/utils/modules.py",
        "src/models/ablation_controls.py",
        "src/data_loaders/data_loader.py",
        "src/data_loaders/data_class.py",
        "main/utils.py",
    ]
    source_hashes = {}
    for relative in source_files:
        src = ROOT / relative
        if not src.is_file():
            raise FileNotFoundError(f"Required source file missing: {src}")
        dst = snapshot / relative
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        source_hashes[relative] = file_sha256(src)

    manifest = {
        "created_at": datetime.now().isoformat(),
        "command": sys.argv,
        "args": vars(args),
        "device": str(device),
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "cuda_runtime": torch.version.cuda,
        "gpu": (
            torch.cuda.get_device_name(device)
            if device.type == "cuda" else None
        ),
        "git": git_info(),
        "data": {
            name: {"path": str(path), "sha256": file_sha256(path)}
            for name, path in data_paths.items()
        },
        "source_sha256": source_hashes,
        "notes": [
            "Normalization statistics are fitted on the training split only",
            "Test protocol is explicitly implemented in this script.",
            "Prior sampling uses an isolated Torch RNG.",
            "Checkpoint is final state, not a complete resume checkpoint.",
        ],
    }
    json_write(output_dir / "manifest.json", manifest)

    results = []
    failures = []
    write_reports(output_dir, results, failures, args)

    for dataset in args.datasets:
        for seed in args.seeds:
            for mode in args.modes:
                run_dir = output_dir / dataset / f"seed_{seed}" / mode
                run_dir.mkdir(parents=True, exist_ok=False)

                run_config = {
                    "dataset": dataset,
                    "mode": mode,
                    "seed": seed,
                    "data_path": str(data_paths[dataset]),
                    "args": vars(args),
                }
                json_write(run_dir / "config.json", run_config)

                started = time.time()
                print(
                    f"\n=== START {dataset}/{mode}/seed={seed} ===",
                    flush=True,
                )

                try:
                    encoder, checkpoint = train_one(
                        args, dataset, mode, seed, run_dir, device,
                        data_paths[dataset],
                    )

                    eval_result = evaluate_one(
                        args, encoder, dataset, seed, run_dir, device,
                        data_paths[dataset],
                    )

                    row = {
                        "dataset": dataset,
                        "mode": mode,
                        "seed": seed,
                        "mse": eval_result["mse"],
                        "mae": eval_result["mae"],
                        "test_windows": eval_result["test_windows"],
                        "checkpoint": str(checkpoint),
                    }
                    results.append(row)

                    json_write(run_dir / "status.json", {
                        "status": "success",
                        "seconds": time.time() - started,
                        "checkpoint_sha256": file_sha256(checkpoint),
                        "metrics": eval_result,
                    })
                    print(f"=== SUCCESS {row} ===", flush=True)

                except Exception as exc:
                    failure = {
                        "dataset": dataset,
                        "mode": mode,
                        "seed": seed,
                        "error": repr(exc),
                        "traceback": traceback.format_exc(),
                    }
                    failures.append(failure)
                    json_write(run_dir / "status.json", {
                        "status": "failed",
                        "seconds": time.time() - started,
                        "error": repr(exc),
                        "traceback": failure["traceback"],
                    })
                    print(failure["traceback"], file=sys.stderr, flush=True)

                finally:
                    # Reports remain available even if later runs fail.
                    write_reports(output_dir, results, failures, args)
                    if device.type == "cuda":
                        torch.cuda.empty_cache()

                if failures and args.fail_fast:
                    return 1

    print(f"\nReports saved to: {output_dir}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())