"""
    Script to pretrain a TS-JEPA before using it on the forecasting downstream.
"""
import os

from src.models.koopman_prior import (
    KoopmanPrior,
    heldout_prior_error,
    matched_visible_moments,
    moment_distance,
    prior_dynamics_loss,
)

import warnings

warnings.filterwarnings("ignore")

import time
import copy
import torch
import torch.nn.functional as F
import torch.optim.lr_scheduler as lr_scheduler

from main.utils import prepare_args_pretrain, init_weights, grad_logger

from src.models.encoder import Encoder
from src.models.predictor import Predictor

from src.models.utils.mask_utils import apply_mask
from src.data_loaders.data_loader import get_jepa_loaders

from config.config_pretrain import config


def loss_pred(pred, target_ema):
    loss = 0.0
    for pred_i, target_ema_i in zip(pred, target_ema):
        loss = loss + torch.mean(torch.abs(pred_i - target_ema_i))
    loss /= len(pred)
    return loss


def save_model(model, epoch):
    # save_dict = {"encoder": model.state_dict(), "epoch": epoch}
    save_dict = {
        "encoder": model.state_dict(),
        "epoch": epoch,
    }

    if koopman_prior is not None:
        save_dict["koopman_prior"] = koopman_prior.state_dict()
        save_dict["koopman_options"] = dict(koopman_options)

    try:
        path_name = path_save + "_epoch_" + str(epoch) + ".pt"
        torch.save(save_dict, path_name)
    except:
        print("Problem saving checkpoint")


# Define the custom learning rate schedule
def lr_lambda(epoch):
    start_lr = config["lr"]
    end_lr = config["end_lr"]
    if epoch < config["num_epochs"]:
        return start_lr + (end_lr - start_lr) * (epoch / (config["num_epochs"] - 1))
    else:
        return end_lr


if __name__ == "__main__":
    # Load device
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Init config and args
    config = prepare_args_pretrain(config)


    # 不启用时，不创建 prior、不采样 prior 噪声。
    use_koopman = os.getenv("TSJEPA_USE_KOOPMAN", "0") == "1"

    koopman_options = {
        "stat_dim": int(os.getenv("TSJEPA_KOOPMAN_STAT_DIM", "32")),
        "prior_nhead": int(os.getenv("TSJEPA_KOOPMAN_NHEAD", "2")),
        "prior_num_layers": int(os.getenv("TSJEPA_KOOPMAN_LAYERS", "1")),
        "projection_seed": int(os.getenv("TSJEPA_KOOPMAN_PROJECTION_SEED", "2025")),
        "ridge": float(os.getenv("TSJEPA_KOOPMAN_RIDGE", "0.01")),

        # 以下只是让首版能够运行的实验起点，不代表已验证最优。
        "loss2_weight": float(os.getenv("TSJEPA_KOOPMAN_LOSS2", "1.0")),
        "prior_match_weight": float(os.getenv("TSJEPA_KOOPMAN_PM", "1.0")),
        "loss3_weight": float(os.getenv("TSJEPA_KOOPMAN_LOSS3", "0.01")),

        # 前 warmup_epochs 个 epoch 线性增加 loss2 权重。
        "warmup_epochs": int(os.getenv("TSJEPA_KOOPMAN_WARMUP_EPOCHS", "5")),
    }

    if use_koopman:
        print("[Koopman] visible mode enabled")
        print("[Koopman] options:", koopman_options)



    # Load Data
    loader = get_jepa_loaders(
        config["path_data"],
        config["batch_size"],
        config["ratio_patches"],
        config["mask_ratio"],
    )

    input_dim = len(loader.dataset[0][0][0])

    # Load Encoder
    encoder = Encoder(
        num_patches=len(loader.dataset[0][0]),
        dim_in=input_dim,
        kernel_size=config["encoder_kernel_size"],
        embed_dim=config["encoder_embed_dim"],
        embed_bias=config["encoder_embed_bias"],
        nhead=config["encoder_nhead"],
        num_layers=config["encoder_num_layers"],
        jepa=True,
    )

    # Load Predictor
    predictor = Predictor(
        num_patches=len(loader.dataset[0][0]),
        encoder_embed_dim=config["encoder_embed_dim"],
        predictor_embed_dim=config["predictor_embed"],
        nhead=config["predictor_nhead"],
        num_layers=config["predictor_num_layers"],
    )

    # Init weights -- Similar to VJEPA
    for m in encoder.modules():
        init_weights(m)

    for m in predictor.modules():
        init_weights(m)
    '''
    param_groups = [
        {"params": (p for n, p in encoder.named_parameters())},
        {"params": (p for n, p in predictor.named_parameters())},
    ]

    optimizer = torch.optim.AdamW(param_groups, lr=config["lr"])
    '''

    param_groups = [
        {"params": (p for n, p in encoder.named_parameters())},
        {"params": (p for n, p in predictor.named_parameters())},
    ]

    koopman_prior = None

    if use_koopman:
        koopman_prior = KoopmanPrior(
            num_patches=encoder.num_patches,
            embed_dim=encoder.embed_dim,
            nhead=koopman_options["prior_nhead"],
            num_layers=koopman_options["prior_num_layers"],
            stat_dim=koopman_options["stat_dim"],
            projection_seed=koopman_options["projection_seed"],
        ).to(device)

        param_groups.append(
            {"params": koopman_prior.parameters()}
        )

    optimizer = torch.optim.AdamW(param_groups, lr=config["lr"])



    # Initialize the scheduler
    scheduler = lr_scheduler.LinearLR(
        optimizer, start_factor=1.0, end_factor=0.5, total_iters=config["num_epochs"]
    )

    encoder = encoder.to(device)
    predictor = predictor.to(device)

    # Initialize the EMA-Encoder
    encoder_ema = copy.deepcopy(encoder)

    # Stop-gradient step in the EMA
    for p in encoder_ema.parameters():
        p.requires_grad = False

    checkpoint_save = config["checkpoint_save"]
    checkpoint_print = config["checkpoint_print"]
    path_save = config["path_save"]
    clip_grad = config["clip_grad"]
    warmup = config["warmup_ratio"] * config["num_epochs"]

    # Initialize the EMA Scheduler (parameter m in the paper)
    ema_scheduler = (
        config["ema_momentum"]
        + i
        * (1 - config["ema_momentum"])
        / (config["num_epochs"] * config["ipe_scale"])
        for i in range(int(config["num_epochs"] * config["ipe_scale"]) + 1)
    )

    num_batches = len(loader)

    total_loss, total_var_encoder, total_var_decoder = 0.0, 0.0, 0.0

    # Save Initial Model -- Useful to compare when evaluating
    save_model(encoder, 0)

    # Training loop
    for epoch in range(config["num_epochs"]):
        _koopman_logged_epoch = False
         
        scheduler.step()
        m = next(ema_scheduler)
        encoder.train()
        predictor.train()
        if koopman_prior is not None:
            koopman_prior.train()
        for patches, masks, non_masks in loader:
            optimizer.zero_grad()
            patches = patches.to(device)
            masks = masks.to(device)
            non_masks = non_masks.to(device)
            # Predict targets
            with torch.no_grad():
                target_ema = encoder_ema(patches)
                target_ema = F.layer_norm(
                    target_ema, (target_ema.size(-1),)
                )  # normalize over feature-dim  [B, N, D]
                target_ema = apply_mask(target_ema, masks)

            # Encode and Predict the masked tokens
            tokens = encoder(patches, mask=non_masks)

            pred = predictor(tokens, mask=masks, non_masks=non_masks)

            '''
            # Compute the loss
            loss = loss_pred(pred, target_ema)

            # Backward and optimizer step
            loss.backward()
            optimizer.step()
            '''
            # 原始 JEPA loss：保持原有函数。
            loss1 = loss_pred(pred, target_ema)

            if not use_koopman:
                # 关闭 Koopman 时保留原始训练路径。
                loss = loss1
                loss.backward()

            else:
                batch_size = patches.size(0)
                num_patches = patches.size(1)

                if tokens.size(0) != batch_size:
                    raise RuntimeError(
                        "V mode expects one online view per input sample"
                    )

                if tokens.shape[:2] != non_masks.shape:
                    raise RuntimeError(
                        "tokens and non_masks have incompatible batch/visible dimensions"
                    )

                # 先验只使用 batch 大小和 patch 数，不读取 patches 内容。
                prior = koopman_prior(batch_size, num_patches)

                # 只对统计分支做归一化和固定投影，不改变 loss1 的输入。
                online_stat = koopman_prior.project_for_stats(tokens)
                prior_stat = koopman_prior.project_for_stats(prior)

                # 两侧使用完全相同的原始时间位置和相邻位置对。
                online_moments, prior_moments, num_pairs = matched_visible_moments(
                    online=online_stat,
                    prior=prior_stat,
                    positions=non_masks,
                )

                # prior 停梯度：只更新 online encoder 路径。
                loss2 = moment_distance(
                    online_moments,
                    prior_moments,
                    detach_side="prior",
                )

                # online 停梯度：只更新 prior。
                loss_pm = moment_distance(
                    online_moments,
                    prior_moments,
                    detach_side="online",
                )

                # 完整 prior 轨迹上的动力学误差。
                loss3, _ = prior_dynamics_loss(
                    prior_stat,
                    ridge=koopman_options["ridge"],
                )

                warmup_epochs = koopman_options["warmup_epochs"]
                if warmup_epochs <= 0:
                    warmup_factor = 1.0
                else:
                    warmup_factor = min(1.0, (epoch + 1) / warmup_epochs)

                effective_loss2_weight = (
                    koopman_options["loss2_weight"] * warmup_factor
                )

                loss = (
                    loss1
                    + effective_loss2_weight * loss2
                    + koopman_options["prior_match_weight"] * loss_pm
                    + koopman_options["loss3_weight"] * loss3
                )

                loss.backward()

                # 仅作为首版诊断：每个 epoch 输出一次。
                # _koopman_logged_epoch 在外层 epoch 循环开始时重置，
                # 见下面的步骤 3.5。
                if not _koopman_logged_epoch:
                    with torch.no_grad():
                        holdout = heldout_prior_error(
                            prior_stat,
                            ridge=koopman_options["ridge"],
                        )

                        online_sample_var = online_stat.detach().reshape(
                            -1, online_stat.size(-1)
                        ).var(dim=0, unbiased=False).mean()

                        prior_sample_var = prior_stat.detach().reshape(
                            -1, prior_stat.size(-1)
                        ).var(dim=0, unbiased=False).mean()

                    holdout_text = (
                        "N/A" if holdout is None else f"{holdout.item():.6f}"
                    )

                    print(
                        f"[Koopman] epoch={epoch} "
                        f"loss1={loss1.item():.6f} "
                        f"loss2={loss2.item():.6f} "
                        f"loss_pm={loss_pm.item():.6f} "
                        f"loss3={loss3.item():.6f} "
                        f"loss2_weight={effective_loss2_weight:.6f} "
                        f"pairs={num_pairs} "
                        f"online_var={online_sample_var.item():.6f} "
                        f"prior_var={prior_sample_var.item():.6f} "
                        f"prior_holdout={holdout_text}"
                    )

                    _koopman_logged_epoch = True

            optimizer.step()

            # Update the EMA
            with torch.no_grad():
                for param_q, param_k in zip(
                    encoder.parameters(), encoder_ema.parameters()
                ):
                    param_k.data.mul_(m).add_((1.0 - m) * param_q.detach().data)

            total_loss += loss

        total_loss = total_loss / num_batches

        if epoch % 10 == 0:
            print(
                f"Epoch {epoch}, lr: {optimizer.param_groups[0]['lr']:.3g} - JEPA Loss: {total_loss:.4f},"
            )

        # Save model's checkpoint
        if epoch % checkpoint_save == 0 and epoch != 0:
            save_model(encoder, epoch)
