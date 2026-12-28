import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from graph_residual import build_graph, build_ridge_graph, binary_matrix, residual_scores, ResidualConfig, gate_weights

ROOT=Path(__file__).resolve().parents[1]
PROJECT=ROOT if (ROOT/'code/ReChorus/src').exists() else ROOT/'null-3/null-3'
sys.path.insert(0,str(PROJECT/'code/ReChorus/src'))
from helpers.EvalUtils import metrics_for_user


class GraphChecks(unittest.TestCase):
    def setUp(self):
        self.x=sparse.csr_matrix(np.array([[0,1,1,0,0],[0,1,1,1,0],[0,0,0,1,1]],dtype=np.float32))

    def test_graph_formula_and_no_self_loops(self):
        g=build_graph(self.x,k=4,shrink=10).toarray()
        self.assertAlmostEqual(g[1,2],(2/2)*(2/12),places=6)
        self.assertTrue(np.all(np.diag(g)==0));self.assertTrue(np.all(g[:,0]==0))
        self.assertTrue(np.all(g[0]==0))
        self.assertTrue((np.diff(build_graph(self.x,k=1).indptr)<=1).all())

    def test_zero_weight_exactly_restores_baseline(self):
        base=np.arange(15,dtype=np.float32).reshape(3,5)
        np.testing.assert_array_equal(residual_scores(base,self.x,build_graph(self.x),ResidualConfig()),base)

    def test_adaptive_gate_and_zero_evidence(self):
        gate=gate_weights([1,20,200],ResidualConfig(.4,20,'adaptive'))
        self.assertTrue(gate[0]>gate[1]>gate[2]>0)
        base=np.array([[0,1,2,3,4]]*3,dtype=np.float32)
        a=residual_scores(base,self.x,sparse.csr_matrix((5,5)),ResidualConfig(.4))
        self.assertTrue(np.isfinite(a).all())
        np.testing.assert_array_equal(np.argsort(base,axis=1),np.argsort(a,axis=1))

    def test_duplicate_interactions_are_binarized(self):
        data=pd.DataFrame({'user_id':[1,1,1],'item_id':[2,2,3]})
        self.assertEqual(binary_matrix(data,3,5)[1,2],1)

    def test_ridge_constrained_optimum(self):
        ridge=3.
        weights=build_ridge_graph(self.x,ridge)
        gram=(self.x.T@self.x).toarray()
        # Each column solves a constrained ridge regression excluding itself.
        for j in range(1,5):
            others=np.array([i for i in range(1,5) if i!=j])
            expected=np.linalg.solve(gram[np.ix_(others,others)]+ridge*np.eye(len(others)),gram[others,j])
            np.testing.assert_allclose(weights[others,j],expected,atol=2e-6)
        self.assertTrue((np.diag(weights)==0).all())


if __name__=='__main__':unittest.main(verbosity=2)
