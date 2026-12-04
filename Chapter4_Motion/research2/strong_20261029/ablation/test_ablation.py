"""Check causal removal of each ablated path, rather than only output shapes."""
import unittest
import torch
from research2.strong_20261029.model import JointRefiner
from research2.strong_20261029.test_model import fixture


class AblationChecks(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.batch = fixture()

    def test_removed_paths_cannot_change_predictions(self):
        paths = {'no_intent_router': ('intent', 'quality', 'router'),
                 'no_joint_attention': ('blocks.0.social', 'blocks.0.modes', 'blocks.1.social', 'blocks.1.modes'),
                 'no_consistency_feedback': ('relation',)}
        for variant, prefixes in paths.items():
            with self.subTest(variant=variant), torch.no_grad():
                model = JointRefiner(32, 2, variant).eval()
                a = model(self.batch)
                for name, p in model.named_parameters():
                    if name.startswith(prefixes):
                        p.normal_(0, 2)
                b = model(self.batch)
                torch.testing.assert_close(a['xy'], b['xy'], rtol=0, atol=0)
                torch.testing.assert_close(a['score'], b['score'], rtol=0, atol=0)

    def test_variants_train_and_ignore_future_inputs(self):
        for variant in ('full', 'no_intent_router', 'no_joint_attention', 'no_consistency_feedback'):
            with self.subTest(variant=variant):
                model = JointRefiner(32, 2, variant)
                out = model(self.batch)
                loss, _ = model.loss(self.batch, out)
                loss.backward()
                self.assertTrue(torch.isfinite(loss))
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
                model.eval()
                inputs = {k: v for k, v in self.batch.items() if k not in ('future', 'valid', 'label')}
                with torch.no_grad():
                    a, b = model(self.batch), model(inputs)
                torch.testing.assert_close(a['xy'], b['xy'], rtol=0, atol=0)
                torch.testing.assert_close(a['score'], b['score'], rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
