import unittest

import torch

from src.models.utils.mask_utils import apply_mask


class TestApplyMask(unittest.TestCase):
    def setUp(self):
        # 每个样本使用不同数值，便于发现跨样本索引错误。
        self.x = torch.tensor([
            [[0.0], [1.0], [2.0]],
            [[10.0], [11.0], [12.0]],
        ])

        self.indices = torch.tensor([
            [0, 2],
            [1, 2],
        ])

        self.expected = torch.tensor([
            [[0.0], [2.0]],
            [[11.0], [12.0]],
        ])

    def test_tensor_mask_indexes_each_sample(self):
        """二维索引张量应按 batch 中各样本分别取值。"""
        actual = apply_mask(self.x, self.indices)

        torch.testing.assert_close(actual, self.expected)

    def test_tensor_and_single_view_list_are_equivalent(self):
        """二维张量与包装为单视图列表应产生相同结果。"""
        from_tensor = apply_mask(self.x, self.indices)
        from_list = apply_mask(self.x, [self.indices])

        torch.testing.assert_close(from_tensor, from_list)
        torch.testing.assert_close(from_list, self.expected)

    def test_multiple_views_are_concatenated_in_order(self):
        """多个 mask 视图应按原有行为沿 batch 维拼接。"""
        second_indices = torch.tensor([
            [1, 0],
            [2, 0],
        ])

        expected_second = torch.tensor([
            [[1.0], [0.0]],
            [[12.0], [10.0]],
        ])

        actual = apply_mask(
            self.x,
            [self.indices, second_indices],
        )

        expected = torch.cat(
            [self.expected, expected_second],
            dim=0,
        )

        torch.testing.assert_close(actual, expected)

    def test_concat_false_returns_list(self):
        """concat=False 时，二维张量也应返回单元素列表。"""
        actual = apply_mask(
            self.x,
            self.indices,
            concat=False,
        )

        self.assertIsInstance(actual, list)
        self.assertEqual(len(actual), 1)
        torch.testing.assert_close(actual[0], self.expected)

    def test_gradient_flows_to_selected_sample_positions(self):
        """梯度只应传到各样本各自被选中的位置。"""
        x = self.x.clone().requires_grad_(True)

        selected = apply_mask(x, self.indices)
        selected.sum().backward()

        expected_grad = torch.tensor([
            [[1.0], [0.0], [1.0]],
            [[0.0], [1.0], [1.0]],
        ])

        torch.testing.assert_close(x.grad, expected_grad)


if __name__ == "__main__":
    unittest.main()
