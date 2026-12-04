import unittest
import torch
from .stability import StableVonMisesNLLLoss


class VonMisesStability(unittest.TestCase):
    def test_value_and_gradient_across_concentrations(self):
        concentrations = torch.logspace(-6, 3, 200, dtype=torch.float64)
        pred = torch.stack([torch.linspace(-3., 3., 200, dtype=torch.float64), concentrations], -1)
        pred.requires_grad_()
        target = torch.zeros(200, 1, dtype=torch.float64)
        loss = StableVonMisesNLLLoss()(pred, target).squeeze(-1)
        reference = -torch.distributions.VonMises(pred[:, 0], pred[:, 1]).log_prob(target[:, 0])
        torch.testing.assert_close(loss, reference, rtol=1e-6, atol=1e-6)
        loss.sum().backward()
        self.assertTrue(torch.isfinite(pred.grad).all())
        self.assertGreater(float(pred.grad.abs().sum()), 0)


if __name__ == '__main__':
    unittest.main()
