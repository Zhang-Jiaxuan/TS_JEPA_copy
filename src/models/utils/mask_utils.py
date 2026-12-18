"""
    Script containing utility functions related to the masking.

    ---
        - Contains the Apply mask function that is used for masking in the
          Encoder and the Predictor
"""

import torch

# def apply_mask(x, masks, concat=True, masked=True):
#     """
#     :param x: tensor of shape [B (batch-size), N (num-patches), D (feature-dim)]
#     :param masks: list of tensors of shape [B, K] containing indices of K patches in [N] to keep
#     """
    
#     all_x = []
#     for m in masks:
#         mask_keep = m.unsqueeze(-1).repeat(1, 1, x.size(-1))
#         all_x += [torch.gather(x, dim=1, index=mask_keep)]
#     if not concat:
#         return all_x
#     return torch.cat(all_x, dim=0)

def apply_mask(x, masks, concat=True, masked=True):
    """
    按样本和 patch 位置提取 token。

    Args:
        x: Tensor，形状 [B, N, D]。
        masks:
            - Tensor，形状 [B, K]；或
            - list[Tensor]，每个元素形状为 [B, K]。
        concat:
            True：将多个 mask 视图沿 batch 维拼接；
            False：返回各视图结果组成的列表。
        masked:
            为兼容原函数签名保留；当前函数中未使用。

    Returns:
        concat=True:
            Tensor，单视图时形状为 [B, K, D]。
        concat=False:
            list[Tensor]。
    """
    # 训练循环传入的是 [B, K] 张量。
    # 将其包装为单视图列表，避免逐行迭代时反复索引第 0 个样本。
    if isinstance(masks, torch.Tensor):
        masks = [masks]

    all_x = []
    for m in masks:
        mask_keep = m.unsqueeze(-1).repeat(1, 1, x.size(-1))
        all_x.append(torch.gather(x, dim=1, index=mask_keep))

    if not concat:
        return all_x

    return torch.cat(all_x, dim=0)
