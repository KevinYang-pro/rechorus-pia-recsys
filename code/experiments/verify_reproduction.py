"""Independent numerical checks for the reproduction (no training required)."""
import ast
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'code/ReChorus/src'))
from helpers.EvalUtils import metrics_for_user, evaluate_full_sort
from models.general.VaeBase import VAECFBase
from models.general.MultiVAE import MultiVAE, PyroIAF


class NumericalChecks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.base = VAECFBase()
        self.base.latent_dim = 3
        self.base.anchors = torch.nn.Embedding(6, 3)
        self.z = torch.randn(4, 3, requires_grad=True)
        self.x = torch.tensor([[0,1,0,1,0,0], [0,0,1,0,1,0],
                               [0,0,0,1,0,1], [0,1,1,0,0,0.]], dtype=torch.float32)

    def test_paper_equation_and_gradients(self):
        actual = self.base.alignment_loss_paper(self.z, self.x)
        expected = torch.stack([torch.stack([
            (self.z[u] - self.base.anchors.weight[i]).square().sum()
            for i in self.x[u].nonzero().flatten()]).mean() for u in range(4)]).mean()
        torch.testing.assert_close(actual, expected)
        actual.backward()
        self.assertTrue(torch.isfinite(self.z.grad).all())

    def test_release_matches_author_function(self):
        # Compile only the downloaded author's function, avoiding unrelated imports.
        source = ROOT / 'code/reference/PIAVAE/train_utils.py'
        tree = ast.parse(source.read_text(encoding='utf-8'))
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'calc_distance')
        ns = {'torch': torch}
        exec(compile(ast.Module(body=[fn], type_ignores=[]), str(source), 'exec'), ns)
        seed = 47
        torch.manual_seed(seed)
        actual = self.base.alignment_loss_release(self.z, self.x)
        torch.manual_seed(seed)
        items = self.x.nonzero()[:, 1].unique()
        chosen = items[torch.randint(0, len(items), (4,))]
        incidence = self.x[:, chosen]
        self.assertEqual(incidence.shape, (4, 4))
        expected = ns['calc_distance'](self.z, self.base.anchors(chosen), incidence)
        torch.testing.assert_close(actual, expected)

    def test_alignment_warmup_detaches_only_users(self):
        self.base.alignment_loss_paper(self.z, self.x, detach=True).backward()
        self.assertIsNone(self.z.grad)
        self.assertGreater(float(self.base.anchors.weight.grad.abs().sum()), 0)

    def test_shuffled_targets_have_no_fixed_points(self):
        for b in [2, 3, 4, 17, 500]:
            for _ in range(20):
                perm = self.base._shuffle_perm(b, 'cpu')
                self.assertTrue(bool((perm != torch.arange(b)).all()))
                self.assertEqual(len(perm.unique()), b)

    def test_metrics_known_ranking_and_small_catalogue(self):
        scores = np.array([-np.inf, .9, .8, .7])
        result = metrics_for_user(scores, np.array([1, 3]), [2, 10], ['NDCG', 'RECALL', 'HR'])
        self.assertAlmostEqual(result['RECALL@2'], .5)
        self.assertAlmostEqual(result['NDCG@2'], 1/(1+1/np.log2(3)))
        self.assertAlmostEqual(result['RECALL@10'], 1)
        # Masked positives must never be counted as a recommendation.
        masked = metrics_for_user(np.array([-np.inf, .9, -np.inf]), np.array([2]), [10], ['RECALL'])
        self.assertEqual(masked['RECALL@10'], 0)

    def test_evaluation_masks_training_and_dev(self):
        import pandas as pd
        corpus = SimpleNamespace(n_items=5, train_clicked_set={1:{1}}, data_df={
            'dev':pd.DataFrame({'user_id':[1], 'item_id':[2]}),
            'test':pd.DataFrame({'user_id':[1], 'item_id':[3]})})
        def score(users): return np.array([[100, 90, 80, 70, 60.]])
        result, _ = evaluate_full_sort(corpus, 'test', [1], [1], ['RECALL'], score, 1)
        self.assertEqual(result['RECALL@1'], 1)

    def test_pyro_flow_logdet_matches_autograd(self):
        flow = PyroIAF(3).double()
        z = torch.randn(1, 3, dtype=torch.float64, requires_grad=True)
        out, logdet = flow(z)
        jac = torch.autograd.functional.jacobian(lambda v: flow(v)[0], z).reshape(3,3)
        torch.testing.assert_close(logdet[0], torch.linalg.slogdet(jac)[1])
        (out.square().sum() - logdet.sum()).backward()
        self.assertTrue(torch.isfinite(z.grad).all())


if __name__ == '__main__':
    unittest.main(verbosity=2)
