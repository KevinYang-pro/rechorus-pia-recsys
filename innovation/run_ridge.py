"""Validation-only extension: ridge item residual + activity-adaptive fusion.

Reuses prior checkpoints and cached inference, selects ridge/alpha/tau on dev.
Calls test only after selection.json has been written in a separate invocation.
"""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
from types import SimpleNamespace
from graph_residual import build_ridge_graph, binary_matrix, normalize_unseen, ResidualConfig
import run_innovation as common

PROJECT=common.PROJECT
OUT=PROJECT/'results/innovation_ridge_20261202'
CACHE=PROJECT/'results/innovation_20261202'
RIDGES=[100.0,1000.0]
CONFIGS=common.CANDIDATES


def corpus_and_matrix(ds):
    corpus=common.BaseReader(SimpleNamespace(path=str(PROJECT/'data'),dataset=ds,sep='\t'))
    corpus._graph_dev_items=corpus.data_df['dev'].groupby('user_id').item_id.apply(list).to_dict()
    x=binary_matrix(corpus.data_df['train'],corpus.n_users,corpus.n_items)
    return corpus,x


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['validation','test'],required=True)
    args=parser.parse_args();torch.set_num_threads(4);OUT.mkdir(parents=True,exist_ok=True)
    if args.stage=='validation':
        if (OUT/'selection.json').exists():raise FileExistsError('Selection already frozen')
        spec={'ridge_values':RIDGES,'configs':[c.__dict__ for c in CONFIGS],
              'selection':'three-seed mean dev NDCG@50; no new model training; old checkpoint reuse',
              'pilot':str((CACHE/'selection.json').relative_to(PROJECT)),
              'pilot_used_validation_only':True,'graph_data':'train.csv only',
              'source_sha256':{p.name:common.sha(p) for p in Path(__file__).parent.glob('*.py')}}
        (OUT/'prespecified.json').write_text(json.dumps(spec,indent=2),encoding='utf-8')
        rows=[];locked={};data_hash={}
        for ds in common.DATASETS:
            corpus,x=corpus_and_matrix(ds)
            data_hash[ds]={s:common.sha(PROJECT/'data'/ds/(s+'.csv')) for s in ['train','dev','test']}
            for ridge in RIDGES:
                print('FIT RIDGE',ds,ridge,flush=True)
                t=time.time();graph=build_ridge_graph(x,ridge)
                np.save(OUT/f'{ds}_weights_{int(ridge)}.npy',graph)
                local=np.lib.format.open_memmap(OUT/f'{ds}_local_{int(ridge)}.npy',mode='w+',dtype='float32',shape=x.shape)
                for start in range(0,x.shape[0],256):
                    # Preserve signed regression scores, unlike positive co-occurrence.
                    h=x[start:start+256]
                    local[start:start+256]=normalize_unseen(h@graph,h)
                local.flush();del graph
                print('FIT SECONDS',round(time.time()-t,2),flush=True)
                for seed in [0,1,2]:
                    print('DEV RIDGE',ds,ridge,seed,flush=True)
                    base=np.load(CACHE/f'{ds}_base_s{seed}.npy',mmap_mode='r')
                    metrics,_=common.evaluate(corpus,x,base,local,'dev',CONFIGS)
                    for cfg,result in zip(CONFIGS,metrics):rows.append({'dataset':ds,'ridge':ridge,'seed':seed,**cfg.__dict__,**result})
                pd.DataFrame(rows).to_csv(OUT/'validation_grid.csv',index=False)
            df=pd.DataFrame(rows);mean=df[df.dataset==ds].groupby(['ridge','alpha','tau','gate'],sort=False)['NDCG@50'].mean().reset_index()
            choices={}
            for kind in ['adaptive','fixed']:
                eligible=mean[(mean.gate==kind)|(mean.alpha==0)]
                best=eligible.sort_values(['NDCG@50','alpha'],ascending=[False,True],kind='stable').iloc[0]
                choices[kind]={'ridge':float(best.ridge),'alpha':float(best.alpha),'tau':float(best.tau),
                               'gate':str(best.gate),'dev_ndcg50':float(best['NDCG@50'])}
            locked[ds]=choices
            print('FREEZE',ds,choices,flush=True)
        selection={'datasets':locked,'data_sha256':data_hash,'before_test':True,'selection_metric':'three-seed dev NDCG@50',
                   'prespecified_sha256':common.sha(OUT/'prespecified.json'),'frozen_at':time.strftime('%Y-%m-%dT%H:%M:%S%z')}
        (OUT/'selection.json').write_text(json.dumps(selection,indent=2),encoding='utf-8')
    else:
        selection=json.loads((OUT/'selection.json').read_text(encoding='utf-8'))
        spec=json.loads((OUT/'prespecified.json').read_text(encoding='utf-8'))
        assert common.sha(OUT/'prespecified.json')==selection['prespecified_sha256']
        for name,value in spec['source_sha256'].items():assert common.sha(Path(__file__).parent/name)==value,name
        if (OUT/'completed.json').exists():raise FileExistsError('Test already evaluated')
        rows=[]
        for ds in common.DATASETS:
            corpus,x=corpus_and_matrix(ds)
            for split,value in selection['data_sha256'][ds].items():assert common.sha(PROJECT/'data'/ds/(split+'.csv'))==value
            for seed in [0,1,2]:
                base=np.load(CACHE/f'{ds}_base_s{seed}.npy',mmap_mode='r')
                variants=[('RecVAE+PIA',None),('RidgeFixed',selection['datasets'][ds]['fixed']),
                          ('RidgeAdaptive',selection['datasets'][ds]['adaptive'])]
                for name,choice in variants:
                    if choice is None:
                        cfg=ResidualConfig(0);local=np.load(OUT/f'{ds}_local_100.npy',mmap_mode='r');ridge=0
                    else:
                        cfg=ResidualConfig(**{k:choice[k] for k in ['alpha','tau','gate']});ridge=choice['ridge']
                        local=np.load(OUT/f'{ds}_local_{int(ridge)}.npy',mmap_mode='r')
                    print('LOCKED TEST',ds,seed,name,flush=True)
                    res,per_user=common.evaluate(corpus,x,base,local,'test',[cfg],per_user=True)
                    rows.append({'dataset':ds,'seed':seed,'run':name,'ridge':ridge,**cfg.__dict__,**res[0]})
                    pd.DataFrame(per_user).to_csv(OUT/f'{ds}_{name}_s{seed}.users.csv',index=False)
                pd.DataFrame(rows).to_csv(OUT/'test_results.csv',index=False)
        df=pd.DataFrame(rows)
        summary=df.groupby(['dataset','run'])[['NDCG@50','RECALL@20','RECALL@50','NDCG@100']].agg(['mean','std','count'])
        summary.to_csv(OUT/'summary.csv');print(summary.to_string(),flush=True)
        (OUT/'completed.json').write_text(json.dumps({'evaluations':len(df),'selection_sha256':common.sha(OUT/'selection.json'),
                                                    'no_test_based_selection':True,'completed_at':time.strftime('%Y-%m-%dT%H:%M:%S%z')},indent=2),encoding='utf-8')


if __name__=='__main__':main()
