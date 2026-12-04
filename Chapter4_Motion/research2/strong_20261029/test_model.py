import copy
import unittest
import torch
from .model import JointRefiner


def fixture():
    torch.manual_seed(13)
    n = 3
    p0 = torch.tensor([[[-10., 0.], [0., -10.], [3., 4.]]])
    v = torch.tensor([[[2., 0.], [0., 2.], [0., 0.]]])
    times = torch.arange(1, 61).float() * .1
    future = p0[:, :, None] + v[:, :, None] * times[None, None, :, None]
    base = future[:, :, None].repeat(1, 1, 6, 1, 1) + torch.randn(1, n, 6, 60, 2) * .1
    return {'hist': torch.randn(1, n, 50, 10), 'p0': p0, 'v0': v, 'base': base,
            'base_logits': torch.randn(1, n, 6), 'road': torch.randn(1, n, 12, 7),
            'road_valid': torch.ones(1, n, 12, dtype=torch.bool), 'future': future,
            'valid': torch.ones(1, n, 60, dtype=torch.bool), 'label': torch.tensor([[1, 1, 0]]),
            'agents': torch.ones(1, n, dtype=torch.bool)}


class StrongProtocol(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.model = JointRefiner(hidden=32, layers=2)
        self.batch = fixture()

    def test_future_and_labels_do_not_affect_predictions(self):
        self.model.eval()
        with torch.no_grad():
            a = self.model(self.batch)
            b = copy.deepcopy(self.batch)
            b['future'].fill_(99999)
            b['valid'].fill_(False)
            b['label'].fill_(5)
            z = self.model(b)
        torch.testing.assert_close(a['xy'], z['xy'], rtol=0, atol=0)
        torch.testing.assert_close(a['score'], z['score'], rtol=0, atol=0)

    def test_finite_gradients_and_joint_outputs(self):
        out = self.model(self.batch)
        self.assertEqual(tuple(out['xy'].shape), (1, 6, 60, 3, 2))
        loss, _ = self.model.loss(self.batch, out)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for name in ['history', 'map_encoder', 'proposal_encoder', 'router', 'blocks', 'relation', 'refine', 'score', 'intent', 'quality']:
            grads = [p.grad for n, p in self.model.named_parameters() if n.startswith(name) and p.grad is not None]
            self.assertTrue(grads, name)
            self.assertTrue(all(torch.isfinite(g).all() for g in grads), name)
            self.assertGreater(sum(float(g.abs().sum()) for g in grads), 0, name)

    def test_actor_permutation_equivariance(self):
        self.model.eval()
        order = torch.tensor([2, 0, 1])
        b = {k: v[:, order] for k, v in self.batch.items()}
        with torch.no_grad():
            a = self.model(self.batch)
            z = self.model(b)
        torch.testing.assert_close(a['xy'][:, :, :, order], z['xy'], rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(a['score'], z['score'], rtol=1e-4, atol=1e-4)


if __name__ == '__main__':
    unittest.main()
