"""Install in ReChorus src/models/general/ to expose the final course extension.

Supports both train-only residual estimators selected by validation. Original
RecVAE+PIA checkpoints load strictly because the new estimator has no trainable
torch parameters. Run --train 0 --load 1 with the selected graph arguments.
"""
import sys
from pathlib import Path
import torch
import numpy as np
from scipy import sparse
from models.general.RecVAE import RecVAE

_path=Path(__file__).resolve()
_project=_path.parents[5] if _path.parent.name=='general' else _path.parents[1]
if not (_project/'code').exists() and (_project/'null-3/null-3/code').exists():_project=_project/'null-3/null-3'
sys.path.insert(0,str(_project/'innovation'))
from graph_residual import build_graph,build_ridge_graph,binary_matrix,normalize_unseen,gate_weights,ResidualConfig


class CalibratedResidualRecVAE(RecVAE):
    @staticmethod
    def parse_model_args(parser):
        parser=RecVAE.parse_model_args(parser)
        parser.add_argument('--residual_family',choices=['cosine','ridge'],default='ridge')
        parser.add_argument('--residual_ridge',type=float,default=100)
        parser.add_argument('--residual_alpha',type=float,default=0)
        parser.add_argument('--residual_tau',type=float,default=20)
        parser.add_argument('--residual_gate',choices=['fixed','adaptive'],default='fixed')
        return parser

    def __init__(self,args,corpus):
        super().__init__(args,corpus)
        self.residual_config=ResidualConfig(args.residual_alpha,args.residual_tau,args.residual_gate)
        self.residual_family=args.residual_family
        history=binary_matrix(corpus.data_df['train'],corpus.n_users,corpus.n_items)
        self.residual_weights=(build_ridge_graph(history,args.residual_ridge) if args.residual_family=='ridge'
                               else build_graph(history,k=200,shrink=10,exponent=.5))

    @torch.no_grad()
    def inference(self,x):
        base=super().inference(x)
        if self.residual_config.alpha==0:return base
        history=sparse.csr_matrix(x.detach().cpu().numpy())
        local=history@self.residual_weights
        if sparse.issparse(local):local=local.toarray()
        if self.residual_family=='cosine':local=np.log1p(np.maximum(local,0))
        scores=normalize_unseen(base.cpu().numpy(),history)
        gate=gate_weights(history.sum(axis=1).A.ravel(),self.residual_config)
        scores+=gate[:,None]*normalize_unseen(local,history)
        return torch.from_numpy(scores).to(base.device)
