import unittest

import torch

from src.models.koopman_prior import (
    KoopmanPrior,
    heldout_prior_error,
    matched_visible_moments,
    moment_distance,
    prior_dynamics_loss,
)


class TestKoopmanPrior(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)

        self.prior_model = KoopmanPrior(
            num_patches=5,
            embed_dim=8,
            nhead=2,
            num_layers=1,
            stat_dim=4,
            projection_seed=123,
        )

        self.tokens = torch.randn(
            2, 3, 8,
            requires_grad=True,
        )

        # 第 0 个样本有 1→2；第 1 个样本有 3→4。
        # 故意让第 0 行未排序，验证 token 和位置一起排序。
        self.positions = torch.tensor([
            [2, 0, 1],
            [0, 3, 4],
        ], dtype=torch.long)

    def _build_losses(self):
        prior = self.prior_model(batch_size=2, num_patches=5)

        online_stat = self.prior_model.project_for_stats(self.tokens)
        prior_stat = self.prior_model.project_for_stats(prior)

        online_moments, prior_moments, num_pairs = matched_visible_moments(
            online_stat,
            prior_stat,
            self.positions,
        )

        loss2 = moment_distance(
            online_moments,
            prior_moments,
            detach_side="prior",
        )

        loss_pm = moment_distance(
            online_moments,
            prior_moments,
            detach_side="online",
        )

        loss3, operator = prior_dynamics_loss(
            prior_stat,
            ridge=0.01,
        )

        return loss2, loss_pm, loss3, operator, num_pairs, prior_stat

    def test_pair_count_and_finite_losses(self):
        loss2, loss_pm, loss3, operator, num_pairs, prior_stat = (
            self._build_losses()
        )

        # 第 0 行排序后 [0,1,2] 有两对，
        # 第 1 行 [0,3,4] 有一对。
        self.assertEqual(num_pairs, 3)

        for value in (loss2, loss_pm, loss3):
            self.assertTrue(torch.isfinite(value).item())

        self.assertEqual(tuple(operator.shape), (4, 4))
        self.assertTrue(torch.isfinite(operator).all().item())

        holdout = heldout_prior_error(prior_stat, ridge=0.01)
        self.assertIsNotNone(holdout)
        self.assertTrue(torch.isfinite(holdout).item())

    def test_loss2_only_updates_online_tokens(self):
        loss2, _, _, _, _, _ = self._build_losses()

        parameters = tuple(self.prior_model.parameters())

        grads = torch.autograd.grad(
            loss2,
            (self.tokens,) + parameters,
            allow_unused=True,
        )

        token_grad = grads[0]
        prior_grads = grads[1:]

        self.assertIsNotNone(token_grad)
        self.assertTrue(torch.isfinite(token_grad).all().item())
        self.assertGreater(token_grad.abs().sum().item(), 0.0)
        self.assertTrue(all(g is None for g in prior_grads))

    def test_loss_pm_only_updates_prior(self):
        _, loss_pm, _, _, _, _ = self._build_losses()

        parameters = tuple(self.prior_model.parameters())

        grads = torch.autograd.grad(
            loss_pm,
            (self.tokens,) + parameters,
            allow_unused=True,
        )

        self.assertIsNone(grads[0])

        prior_grads = [g for g in grads[1:] if g is not None]
        self.assertTrue(prior_grads)
        self.assertTrue(all(torch.isfinite(g).all().item() for g in prior_grads))
        self.assertGreater(
            sum(g.abs().sum().item() for g in prior_grads),
            0.0,
        )

    def test_loss3_only_updates_prior(self):
        _, _, loss3, _, _, _ = self._build_losses()

        parameters = tuple(self.prior_model.parameters())

        grads = torch.autograd.grad(
            loss3,
            (self.tokens,) + parameters,
            allow_unused=True,
        )

        self.assertIsNone(grads[0])

        prior_grads = [g for g in grads[1:] if g is not None]
        self.assertTrue(prior_grads)
        self.assertTrue(all(torch.isfinite(g).all().item() for g in prior_grads))
        self.assertGreater(
            sum(g.abs().sum().item() for g in prior_grads),
            0.0,
        )

    def test_no_adjacent_pairs(self):
        online = torch.randn(2, 2, 4, requires_grad=True)
        prior = torch.randn(2, 5, 4, requires_grad=True)

        positions = torch.tensor([
            [0, 2],
            [1, 3],
        ], dtype=torch.long)

        online_moments, prior_moments, num_pairs = matched_visible_moments(
            online,
            prior,
            positions,
        )

        self.assertEqual(num_pairs, 0)
        self.assertIsNone(online_moments[1])
        self.assertIsNone(online_moments[2])

        loss2 = moment_distance(
            online_moments,
            prior_moments,
            detach_side="prior",
        )

        loss2.backward()
        self.assertIsNotNone(online.grad)
        self.assertIsNone(prior.grad)

    def test_projection_saved_in_state_dict(self):
        state = self.prior_model.state_dict()
        self.assertIn("projection", state)
        self.assertIn("pos_embed", state)


if __name__ == "__main__":
    unittest.main()
