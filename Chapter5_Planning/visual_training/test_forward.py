"""CPU shape and gradient check with synthetic inputs. Source env.sh first."""
import unittest
import torch
from feature_model import MODALITIES, VisualJointModel


class ForwardTest(unittest.TestCase):
    def test_modalities(self):
        torch.manual_seed(17)
        for modality in MODALITIES:
            with self.subTest(modality=modality):
                model = VisualJointModel(modality, width=16)
                box = torch.tensor([[2., 1., 0., 0., 0.]])
                result = model(torch.randn(1, 1, 6, 6), torch.randn(1, 11),
                               torch.randn(1, 3, 5, 2), box[:, None], box,
                               vision=torch.randn(1, 5, 16),
                               world_candidates=torch.randn(1, 3, 5, 16))
                scores = result['scores']
                self.assertEqual(tuple(scores.shape), (1, 3))
                self.assertTrue(torch.isfinite(scores).all())
                scores.sum().backward()
                self.assertTrue(any(p.grad is not None for p in model.parameters()))


if __name__ == '__main__':
    unittest.main()
