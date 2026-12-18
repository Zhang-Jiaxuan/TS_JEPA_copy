import torch
from src.models.utils.mask_utils import apply_mask

# 两个样本：
# 第 0 个样本的值是 0, 1, 2
# 第 1 个样本的值是 10, 11, 12
x = torch.tensor([
    [[0.0], [1.0], [2.0]],
    [[10.0], [11.0], [12.0]],
])

indices = torch.tensor([
    [0, 2],
    [1, 2],
])

print("二维张量直接传入：")
print(apply_mask(x, indices).squeeze(-1))

print("按 apply_mask 文档传入列表：")
print(apply_mask(x, [indices]).squeeze(-1))
