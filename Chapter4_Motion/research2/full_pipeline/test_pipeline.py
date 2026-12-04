"""Behavioral invariants for the full pipeline, including real gradient paths."""
import copy
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from .config import ModelConfig
from .model import FullWorldModel
from .relations import conflict_anchors, relation_targets, soft_relations, SWAP_RELATION
from .evaluate import trajectory_metrics, load_checkpoint


def fixture(batch=2):
    p0 = torch.tensor([[[-10., 0.], [0., -12.], [0., 0.]]]).repeat(batch, 1, 1)
    v0 = torch.tensor([[[2., 0.], [0., 3.], [0., 0.]]]).repeat(batch, 1, 1)
    angle = torch.tensor([[0., np.pi / 2, 0.]]).repeat(batch, 1)
    agents = torch.tensor([[True, True, False]]).repeat(batch, 1)
    times = torch.arange(1, 13).float() * .5
    future = p0[:, None] + times[None, :, None, None] * v0[:, None]
    hist = torch.zeros(batch, 3, 10, 9)
    previous = torch.arange(-9, 1).float() * .5
    hist[..., :2] = previous[None, None, :, None] * v0[:, :, None] / 10
    hist[..., 2:4] = v0[:, :, None] / 10
    hist[..., 4] = angle.sin()[..., None]
    hist[..., 5] = angle.cos()[..., None]
    hist[..., 7:9] = (p0[:, :, None] + previous[None, None, :, None] * v0[:, :, None]) / 20
    intent = torch.zeros(batch, 3, 6)
    intent[..., 1] = 1
    return {'hist': hist, 'p0': p0, 'v0': v0, 'angle': angle, 'agents': agents,
            'intent': intent, 'future': future,
            'valid': agents[:, None].expand(-1, 12, -1).clone(),
            'label': torch.tensor([[1, 1, -1]]).repeat(batch, 1)}


class PipelineProtocol(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(21)
        # Covers straight directions, stationary and recovery moves.
        grid = torch.cartesian_prod(torch.linspace(-2, 2, 8), torch.linspace(-2, 2, 8))
        self.model = FullWorldModel(grid, ModelConfig(hidden=32))
        self.b = fixture()

    def test_inference_cannot_read_future_or_labels(self):
        self.model.eval()
        before = self.model.predict(self.b)
        altered = copy.deepcopy(self.b)
        altered['future'].fill_(1e6)
        altered['valid'].fill_(False)
        altered['label'].fill_(5)
        after = self.model.predict(altered)
        for key in ['xy', 'score_logits', 'quality', 'relation_logits', 'edge_strength']:
            torch.testing.assert_close(before[key], after[key], rtol=0, atol=0)

    def test_both_training_stages_reach_all_main_modules(self):
        for stage in ['bc', 'catk']:
            self.model.zero_grad()
            output = self.model(self.b, stage=stage, teacher_future=self.b['future'], teacher_valid=self.b['valid'])
            loss, _ = self.model.loss(self.b, output)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            for name, parameter in self.model.named_parameters():
                if parameter.grad is not None:
                    self.assertTrue(torch.isfinite(parameter.grad).all(), name)
            for prefix in ['encoder', 'quality_head', 'router.edge_gate', 'mode_attention',
                           'relation_head', 'decoder', 'token_head', 'residual_head']:
                magnitude = sum(float(p.grad.abs().sum()) for n, p in self.model.named_parameters()
                                if n.startswith(prefix) and p.grad is not None)
                self.assertGreater(magnitude, 0, prefix)

    def test_quality_zero_blocks_intent_changes(self):
        self.model.eval()
        quality = torch.zeros_like(self.b['label'], dtype=torch.float)
        first = self.model(self.b, quality_override=quality)
        altered = copy.deepcopy(self.b)
        altered['intent'] = torch.roll(altered['intent'], 2, -1)
        second = self.model(altered, quality_override=quality)
        torch.testing.assert_close(first['xy'], second['xy'], rtol=0, atol=0)
        self.assertEqual(float(second['edge_strength'].abs().sum()), 0)

    def test_agent_permutation_equivariance(self):
        self.model.eval()
        before = self.model.predict(self.b)
        permutation = [1, 0, 2]
        changed = {key: value[:, :, permutation] if key in {'future', 'valid'} else value[:, permutation]
                   for key, value in self.b.items()}
        after = self.model.predict(changed)
        torch.testing.assert_close(before['xy'][:, :, :, permutation], after['xy'], atol=1e-4, rtol=1e-5)
        torch.testing.assert_close(before['score_logits'], after['score_logits'], atol=1e-5, rtol=1e-5)

    def test_padding_has_no_effect_on_real_actors(self):
        self.model.eval()
        original = self.model.predict(self.b)
        b = copy.deepcopy(self.b)
        for key in ['hist', 'p0', 'v0', 'angle', 'intent']:
            b[key][:, 2] = torch.randn_like(b[key][:, 2]) * 30
        altered = self.model.predict(b)
        torch.testing.assert_close(original['xy'][:, :, :, :2], altered['xy'][:, :, :, :2], atol=1e-4, rtol=1e-5)

    def test_empty_neighborhood_and_missing_intents_are_finite(self):
        b = copy.deepcopy(self.b)
        b['agents'][:, 1:] = False
        b['intent'].zero_()
        output = self.model.predict(b)
        for key in ['xy', 'quality', 'route_weights', 'edge_strength']:
            self.assertTrue(torch.isfinite(output[key]).all(), key)
        self.assertEqual(float(output['quality'].sum()), 0)

    def test_geometric_precedence_and_missing_future(self):
        c = self.model.config
        g = conflict_anchors(self.b['p0'], self.b['v0'], self.b['agents'], 6)
        self.assertTrue(g['candidate'][:, 0, 1].all())
        labels, mask = relation_targets(self.b['future'], self.b['valid'], self.b['p0'], g, c)
        self.assertTrue((labels[:, 0, 1] == 2).all())  # sender arrives at 4s; receiver at 5s
        self.assertTrue((labels[:, 1, 0] == 1).all())
        self.assertTrue(mask[:, 0, 1].all())
        valid = self.b['valid'].clone()
        valid[:, -1, 1] = False
        _, unknown = relation_targets(self.b['future'], valid, self.b['p0'], g, c)
        self.assertFalse(unknown.any())
        soft = soft_relations(self.b['future'][:, None], self.b['p0'], g, c)
        torch.testing.assert_close(soft, soft.transpose(2, 3)[..., SWAP_RELATION])

    def test_relation_hypotheses_and_feedback_contract(self):
        output = self.model.predict(self.b)
        logits = output['relation_logits']
        torch.testing.assert_close(logits, logits.transpose(2, 3)[..., SWAP_RELATION])
        self.assertTrue((output['feedback'] > 0).all())
        self.assertTrue((output['feedback'] <= 1).all())
        unknown = ~output['geometry']['candidate'][:, None].expand_as(output['feedback'])
        self.assertTrue((output['feedback'][unknown] == 1).all())
        self.assertGreater(float((output['xy'] - output['coarse_xy']).abs().sum()), 0)

    def test_joint_metrics_never_mix_actor_modes(self):
        b = fixture(batch=1)
        arr = {k: v.numpy() for k, v in b.items()}
        arr['future'][:] = 0
        pred = np.zeros((1, 2, 12, 3, 2))
        pred[:, 0, :, 0, 0] = 10
        pred[:, 1, :, 1, 0] = 10
        summary, _, _ = trajectory_metrics(pred, np.array([[.5, .5]]), arr)
        self.assertAlmostEqual(summary['joint_minADE6_m'], 5)

    def test_checkpoint_roundtrip(self):
        self.model.eval()
        expected = self.model.predict(self.b)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'checkpoint.pt'
            torch.save({'model': self.model.state_dict(), 'model_config': self.model.config.to_dict()}, path)
            reloaded, _ = load_checkpoint(path)
            actual = reloaded.predict(self.b)
        torch.testing.assert_close(expected['xy'], actual['xy'], rtol=0, atol=0)
        torch.testing.assert_close(expected['score_logits'], actual['score_logits'], rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
