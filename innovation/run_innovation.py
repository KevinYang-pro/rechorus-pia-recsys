"""Train-only graph residual; validation-locked selection then test evaluation.

No new VAE training is needed: the three previously selected RecVAE+PIA
checkpoints are reused unchanged. Graph settings and grid are declared before
test evaluation; alpha=0 is an explicit fallback. No test metric selects a model.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import sparse
import torch

ROOT=Path(__file__).resolve().parents[1]
PROJECT=ROOT if (ROOT/'code/ReChorus/src').exists() else ROOT/'null-3/null-3'
sys.path.insert(0,str(PROJECT/'code/ReChorus/src'))
from models.general.RecVAE import RecVAE
from helpers.BaseReader import BaseReader
from helpers.EvalUtils import evaluate_full_sort, metrics_for_user
from graph_residual import build_graph,binary_matrix,normalize_unseen,gate_weights,ResidualConfig

DATASETS=['MovieLens_1M','Grocery_and_Gourmet_Food']
TOPKS=[20,50,100]
ALPHAS=[0,.05,.1,.2,.4,.8,1.6]
CANDIDATES=[ResidualConfig(0,20,'fixed')]+[
    ResidualConfig(a,t,g) for a in ALPHAS[1:] for g,t in [('fixed',20),('adaptive',20),('adaptive',100)]]


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def positive_matrix(corpus,phase):
    frame=corpus.data_df[phase]
    x=binary_matrix(frame,corpus.n_users,corpus.n_items)
    return x


def fast_metrics(scores,users,corpus,phase,pos_matrix,ks=TOPKS):
    scores=scores.copy();scores[:,0]=-np.inf
    for row,user in enumerate(users):
        scores[row,list(corpus.train_clicked_set[int(user)])]=-np.inf
        if phase=='test':
            # Explicitly mask dev positives without adding them to model inputs.
            dev=corpus._graph_dev_items.get(int(user),())
            if len(dev):scores[row,dev]=-np.inf
    kmax=max(ks)
    part=np.argpartition(-scores,kmax-1,axis=1)[:,:kmax]
    rank=np.argsort(-np.take_along_axis(scores,part,axis=1),axis=1,kind='stable')
    top=np.take_along_axis(part,rank,axis=1)
    relevant=pos_matrix[users[:,None],top]
    rel=(relevant.toarray() if sparse.issparse(relevant) else np.asarray(relevant)).astype(np.float64)
    counts=np.diff(pos_matrix.indptr)[users]
    hits=np.cumsum(rel,axis=1);dcg=np.cumsum(rel/np.log2(np.arange(2,kmax+2)),axis=1)
    ideal=np.r_[0,np.cumsum(1/np.log2(np.arange(2,kmax+2)))]
    vals={}
    for k in ks:
        vals[f'NDCG@{k}']=dcg[:,k-1]/ideal[np.minimum(counts,k)]
        vals[f'RECALL@{k}']=hits[:,k-1]/counts
        vals[f'HR@{k}']=(hits[:,k-1]>0).astype(float)
    return vals


def prepare(ds,out):
    corpus=BaseReader(SimpleNamespace(path=str(PROJECT/'data'),dataset=ds,sep='\t'))
    dev=corpus.data_df['dev'].groupby('user_id').item_id.apply(list).to_dict()
    corpus._graph_dev_items=dev
    x=binary_matrix(corpus.data_df['train'],corpus.n_users,corpus.n_items)
    graph=build_graph(x,k=200,shrink=10,exponent=.5)
    sparse.save_npz(out/(ds+'_graph.npz'),graph)
    local=np.lib.format.open_memmap(out/(ds+'_graph_scores.npy'),mode='w+',dtype='float32',shape=x.shape)
    for start in range(0,x.shape[0],256):
        local[start:start+256]=normalize_unseen(np.log1p(np.maximum((x[start:start+256]@graph).toarray(),0)),x[start:start+256])
    local.flush()
    return corpus,x,local


def checkpoint_scores(ds,seed,corpus,x,out):
    folder='verified_20261201' if seed==0 else 'verified_additional_seeds'
    tag=f'{ds}_RecVAE+PIA_s{seed}'
    command=json.loads((PROJECT/'results'/folder/'logs'/(tag+'.command.json')).read_text(encoding='utf-8'))
    parser=RecVAE.parse_model_args(argparse.ArgumentParser(add_help=False))
    args,_=parser.parse_known_args(command)
    args.device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=RecVAE(args,corpus).to(args.device).eval()
    path=PROJECT/'results'/folder/'models'/(tag+'.pt')
    model.load_state_dict(torch.load(path,map_location=args.device,weights_only=True))
    dest=out/(ds+f'_base_s{seed}.npy')
    scores=np.lib.format.open_memmap(dest,mode='w+',dtype='float32',shape=x.shape)
    with torch.no_grad():
        for start in range(0,x.shape[0],256):
            dense=torch.from_numpy(x[start:start+256].toarray()).to(args.device)
            scores[start:start+256]=model.inference(dense).cpu().numpy()
    scores.flush();del model
    return scores,{'seed':seed,'path':str(path.relative_to(PROJECT)),'sha256':sha(path)}


def evaluate(corpus,x,base,local,phase,configs,per_user=False):
    users=np.sort(corpus.data_df[phase].user_id.unique())
    positive=positive_matrix(corpus,phase)
    sums=[{} for _ in configs];user_rows=[]
    for start in range(0,len(users),256):
        batch=users[start:start+256];history=x[batch];raw=np.asarray(base[batch])
        norm=normalize_unseen(raw,history);loc=np.asarray(local[batch])
        activity=np.asarray(history.sum(axis=1)).ravel()
        for c,config in enumerate(configs):
            combined=raw if config.alpha==0 else norm+gate_weights(activity,config)[:,None]*loc
            values=fast_metrics(combined,batch,corpus,phase,positive)
            for name,v in values.items():sums[c][name]=sums[c].get(name,0)+float(v.sum())
            if per_user:
                for j,u in enumerate(batch):user_rows.append({'user_id':int(u),'n_train':int(activity[j]),
                                                             **{key:float(v[j]) for key,v in values.items()}})
    return [{k:v/len(users) for k,v in s.items()} for s in sums],user_rows


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage',choices=['validation','test'],required=True)
    p.add_argument('--output',default='results/innovation_20261202')
    p.add_argument('--datasets',default=','.join(DATASETS))
    args=p.parse_args();torch.set_num_threads(4)
    out=PROJECT/args.output;out.mkdir(parents=True,exist_ok=True)
    datasets=args.datasets.split(',')
    if args.stage=='validation':
        if (out/'selection.json').exists():raise FileExistsError('Selection already locked; choose a fresh directory')
        spec={'selection_metric':'mean dev NDCG@50 over seeds 0,1,2','candidates':[c.__dict__ for c in CANDIDATES],
              'graph':{'k':200,'shrink':10,'exponent':.5,'data':'train.csv only'},
              'no_training_or_test_tuning':True,'source_sha256':{p.name:sha(p) for p in Path(__file__).parent.glob('*.py')}}
        (out/'prespecified.json').write_text(json.dumps(spec,indent=2),encoding='utf-8')
        rows=[];locked={};checkpoints=[]
        for ds in datasets:
            print('BUILD GRAPH',ds,flush=True)
            corpus,x,local=prepare(ds,out)
            # Independent reference evaluator agreement for a nonzero residual.
            for seed in [0,1,2]:
                print('VALIDATION',ds,'seed',seed,flush=True)
                base,ck=checkpoint_scores(ds,seed,corpus,x,out);checkpoints.append({'dataset':ds,**ck})
                res,_=evaluate(corpus,x,base,local,'dev',CANDIDATES)
                for cfg,metrics in zip(CANDIDATES,res):rows.append({'dataset':ds,'seed':seed,**cfg.__dict__,**metrics})
                # Check raw checkpoint metrics against the stored baseline (4-decimal logs).
                old=pd.read_csv(PROJECT/'results/coursework_final/main_runs.csv')
                row=old[(old.dataset==ds)&(old.run=='RecVAE+PIA')&(old.seed==seed)].iloc[0]
                assert abs(res[0]['NDCG@50']-row['dev_NDCG@50'])<.000051
                if seed==0:
                    users=np.sort(corpus.data_df['dev'].user_id.unique())[:35]
                    cfg=CANDIDATES[7]
                    def score_fn(u):
                        h=x[u]
                        return normalize_unseen(np.asarray(base[u]),h)+gate_weights(np.asarray(h.sum(axis=1)).ravel(),cfg)[:,None]*np.asarray(local[u])
                    slow,_=evaluate_full_sort(corpus,'dev',users,[50],['NDCG','RECALL'],score_fn,32)
                    pos=positive_matrix(corpus,'dev')
                    fast=fast_metrics(score_fn(users),users,corpus,'dev',pos,[50])
                    assert abs(slow['NDCG@50']-np.mean(fast['NDCG@50']))<1e-10
            df=pd.DataFrame(rows);df.to_csv(out/'validation_grid.csv',index=False)
            dsdf=df[df.dataset==ds]
            average=dsdf.groupby(['alpha','tau','gate'],sort=False)['NDCG@50'].mean().reset_index()
            selected={}
            for name,subset in [('adaptive',average[average.gate=='adaptive']),('fixed',average[average.gate=='fixed'])]:
                # alpha=0 is always eligible, including as fallback for adaptive.
                subset=pd.concat([average[average.alpha==0],subset])
                best=subset.sort_values(['NDCG@50','alpha'],ascending=[False,True],kind='stable').iloc[0]
                selected[name]={'alpha':float(best.alpha),'tau':float(best.tau),'gate':str(best.gate),
                                'dev_ndcg50':float(best['NDCG@50'])}
            locked[ds]=selected
            print('LOCK',ds,selected,flush=True)
        selection={'datasets':locked,'checkpoints':checkpoints,'prespecified_sha256':sha(out/'prespecified.json'),
                   'selected_before_test':True,'locked_at':time.strftime('%Y-%m-%dT%H:%M:%S%z')}
        (out/'selection.json').write_text(json.dumps(selection,indent=2),encoding='utf-8')
    else:
        selection=json.loads((out/'selection.json').read_text(encoding='utf-8'))
        spec=json.loads((out/'prespecified.json').read_text(encoding='utf-8'))
        for name,value in spec['source_sha256'].items():assert sha(Path(__file__).parent/name)==value
        assert sha(out/'prespecified.json')==selection['prespecified_sha256']
        if (out/'test_results.csv').exists():raise FileExistsError('Test already evaluated')
        rows=[]
        for ds in datasets:
            corpus=BaseReader(SimpleNamespace(path=str(PROJECT/'data'),dataset=ds,sep='\t'))
            corpus._graph_dev_items=corpus.data_df['dev'].groupby('user_id').item_id.apply(list).to_dict()
            x=binary_matrix(corpus.data_df['train'],corpus.n_users,corpus.n_items)
            local=np.load(out/(ds+'_graph_scores.npy'),mmap_mode='r')
            selected=selection['datasets'][ds]
            configs=[ResidualConfig(0),ResidualConfig(**{k:selected['fixed'][k] for k in ['alpha','tau','gate']}),
                     ResidualConfig(**{k:selected['adaptive'][k] for k in ['alpha','tau','gate']})]
            for seed in [0,1,2]:
                print('FROZEN TEST',ds,seed,flush=True)
                base=np.load(out/(ds+f'_base_s{seed}.npy'),mmap_mode='r')
                for name,cfg in zip(['RecVAE+PIA','FixedGraph','AdaptiveGraph'],configs):
                    res,users=evaluate(corpus,x,base,local,'test',[cfg],per_user=True)
                    rows.append({'dataset':ds,'seed':seed,'run':name,**cfg.__dict__,**res[0]})
                    pd.DataFrame(users).to_csv(out/f'{ds}_{name}_s{seed}.users.csv',index=False)
                pd.DataFrame(rows).to_csv(out/'test_results.csv',index=False)
        df=pd.DataFrame(rows)
        df.groupby(['dataset','run'])[[f'{m}@{k}' for k in TOPKS for m in ['NDCG','RECALL','HR']]].agg(['mean','std']).to_csv(out/'summary.csv')
        (out/'completed.json').write_text(json.dumps({'test_runs':len(df),'selection_sha256':sha(out/'selection.json'),
                                                    'reference_evaluator_agreement':True,'completed_at':time.strftime('%Y-%m-%dT%H:%M:%S%z')},indent=2),encoding='utf-8')
        print(df.groupby(['dataset','run'])[['NDCG@50','RECALL@50']].mean().to_string(),flush=True)


if __name__=='__main__':main()
