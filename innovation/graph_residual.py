"""Activity-adaptive item-graph residual for a ReChorus RecVAE checkpoint.

This is a course-project combination of established item-neighbour CF and VAE
prediction. It is not claimed to be a new literature-wide algorithm.
Only train.csv is used to construct the graph and user activity.
"""
from dataclasses import dataclass
import numpy as np
from scipy import sparse


@dataclass(frozen=True)
class ResidualConfig:
    alpha: float = 0.0
    tau: float = 20.0
    gate: str = 'adaptive'


def binary_matrix(train, n_users, n_items):
    matrix = sparse.csr_matrix((np.ones(len(train), dtype=np.float32),
                               (train.user_id.to_numpy(), train.item_id.to_numpy())),
                              shape=(n_users,n_items))
    matrix.sum_duplicates();matrix.data[:]=1
    return matrix


def build_graph(matrix, k=200, shrink=10.0, exponent=0.5):
    """Row-top-K shrinkage cosine graph; diagonal and placeholder are excluded.

    S_ij = C_ij/(n_i*n_j)^exponent * C_ij/(C_ij+shrink).
    Only training users and interactions enter C = X.T X.
    """
    if k < 1 or shrink < 0 or exponent < 0:raise ValueError('Invalid graph configuration')
    counts=np.asarray(matrix.sum(axis=0)).ravel()
    co=(matrix.T@matrix).tocsr().astype(np.float32)
    co.setdiag(0);co.eliminate_zeros()
    indptr=[0];indices=[];values=[]
    for i in range(matrix.shape[1]):
        start,end=co.indptr[i:i+2]
        js=co.indices[start:end];c=co.data[start:end]
        if i==0:indptr.append(len(values));continue
        valid=js!=0;js,c=js[valid],c[valid]
        weight=c/np.maximum(counts[i]*counts[js],1)**exponent
        if shrink:weight*=c/(c+shrink)
        if len(weight)>k:
            take=np.argpartition(-weight,k-1)[:k];js,weight=js[take],weight[take]
        order=np.argsort(js);indices.extend(js[order]);values.extend(weight[order]);indptr.append(len(values))
    return sparse.csr_matrix((np.asarray(values,dtype=np.float32),np.asarray(indices,dtype=np.int32),
                              np.asarray(indptr,dtype=np.int64)),shape=co.shape)


def build_ridge_graph(matrix,ridge=1000.0):
    """Established EASE closed-form item regression (Steck, WWW 2019).

    min ||X-XB||_F^2 + ridge*||B||_F^2, diag(B)=0.
    P=(X.T X + ridge I)^-1; B_ij=-P_ij/P_jj for i!=j.
    The course extension is activity-adaptive residual fusion with PIA, not EASE.
    """
    from scipy.linalg import cho_factor, cho_solve
    if ridge<=0:raise ValueError('ridge must be positive')
    gram=(matrix.T@matrix).toarray().astype(np.float32)
    gram.flat[::gram.shape[0]+1]+=ridge
    precision=cho_solve(cho_factor(gram,lower=True,check_finite=False),
                        np.eye(gram.shape[0],dtype=np.float32),check_finite=False)
    weights=-precision/np.diag(precision)[None,:]
    np.fill_diagonal(weights,0);weights[:,0]=0;weights[0,:]=0
    return weights


def gate_weights(activity,config):
    if config.alpha < 0 or config.tau <= 0:raise ValueError('Invalid residual configuration')
    if config.gate=='fixed':return np.full(len(activity),config.alpha,dtype=np.float32)
    if config.gate!='adaptive':raise ValueError(config.gate)
    return (config.alpha*np.sqrt(config.tau/(np.asarray(activity)+config.tau))).astype(np.float32)


def normalize_unseen(scores,history):
    """Standardise using TRAIN-unseen items only; never use dev/test labels."""
    scores=np.asarray(scores,dtype=np.float32)
    allowed=np.ones(scores.shape,dtype=bool);allowed[:,0]=False
    rr,cc=history.nonzero();allowed[rr,cc]=False
    n=allowed.sum(axis=1,keepdims=True).clip(min=1)
    total=np.where(allowed,scores,0).sum(axis=1,keepdims=True)/n
    var=np.where(allowed,(scores-total)**2,0).sum(axis=1,keepdims=True)/n
    return ((scores-total)/np.maximum(np.sqrt(var),1e-6)).astype(np.float32)


def residual_scores(base,history,graph,config):
    if config.alpha==0:return np.asarray(base).copy()
    local=(history@graph).toarray()
    # Compress a few very frequent co-occurrences before score calibration.
    local=np.log1p(np.maximum(local,0))
    activity=np.asarray(history.sum(axis=1)).ravel()
    return normalize_unseen(base,history)+gate_weights(activity,config)[:,None]*normalize_unseen(local,history)


def wrap_rechorus_model_class():
    """Return a real ReChorus model class without changing historical sources.

    Import this class into src/models/general/RecVAEGraph.py for main.py use.
    Existing RecVAE checkpoints remain compatible (graph is rebuilt from train).
    """
    from models.general.RecVAE import RecVAE
    import torch

    class RecVAEGraph(RecVAE):
        @staticmethod
        def parse_model_args(parser):
            parser=RecVAE.parse_model_args(parser)
            parser.add_argument('--graph_alpha',type=float,default=0)
            parser.add_argument('--graph_tau',type=float,default=20)
            parser.add_argument('--graph_gate',choices=['adaptive','fixed'],default='adaptive')
            parser.add_argument('--graph_k',type=int,default=200)
            return parser

        def __init__(self,args,corpus):
            super().__init__(args,corpus)
            self.residual_config=ResidualConfig(args.graph_alpha,args.graph_tau,args.graph_gate)
            train=binary_matrix(corpus.data_df['train'],corpus.n_users,corpus.n_items)
            self.item_graph=build_graph(train,k=args.graph_k)

        @torch.no_grad()
        def inference(self,x):
            base=super().inference(x)
            if self.residual_config.alpha==0:return base
            history=sparse.csr_matrix(x.detach().cpu().numpy())
            scores=residual_scores(base.cpu().numpy(),history,self.item_graph,self.residual_config)
            return torch.from_numpy(scores).to(base.device)

    return RecVAEGraph
