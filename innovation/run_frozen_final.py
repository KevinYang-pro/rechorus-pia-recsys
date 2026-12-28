"""Freeze item-residual family AND gate on dev before evaluating any new test score."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
import run_innovation as common
import run_ridge as ridge
from graph_residual import ResidualConfig

PROJECT=common.PROJECT
COS=PROJECT/'results/innovation_20261202'
RIDGE=PROJECT/'results/innovation_ridge_20261202'
OUT=PROJECT/'results/innovation_final_20261202'


def get_local(ds,kind,config):
    if kind=='cosine':return np.load(COS/f'{ds}_graph_scores.npy',mmap_mode='r')
    return np.load(RIDGE/f'{ds}_local_{int(config["ridge"])}.npy',mmap_mode='r')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['lock','test'],required=True)
    args=parser.parse_args();torch.set_num_threads(4);OUT.mkdir(parents=True,exist_ok=True)
    if args.stage=='lock':
        if (OUT/'selection.json').exists():raise FileExistsError('Final choice already frozen')
        selections={};sources={}
        for kind,folder in [('cosine',COS),('ridge',RIDGE)]:
            selection=json.loads((folder/'selection.json').read_text(encoding='utf-8'))
            assert selection.get('selected_before_test',selection.get('before_test')) is True
            sources[kind]={'selection_sha256':common.sha(folder/'selection.json'),
                           'validation_sha256':common.sha(folder/'validation_grid.csv')}
            for ds,variants in selection['datasets'].items():
                selections.setdefault(ds,[])
                for gate,cfg in variants.items():selections[ds].append({'family':kind,'variant':gate,**cfg})
        chosen={ds:max(variants,key=lambda c:c['dev_ndcg50']) for ds,variants in selections.items()}
        manifest={'chosen':chosen,'validation_choices':selections,'sources':sources,
                  'selection_uses':'only three-seed mean dev NDCG@50; no new test score inspected',
                  'source_sha256':{p.name:common.sha(p) for p in Path(__file__).parent.glob('*.py')},
                  'frozen_at':time.strftime('%Y-%m-%dT%H:%M:%S%z')}
        (OUT/'selection.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
        print('FINAL CHOICE LOCKED',json.dumps(chosen,indent=2),flush=True)
    else:
        if (OUT/'completed.json').exists():raise FileExistsError('Final test already evaluated')
        manifest=json.loads((OUT/'selection.json').read_text(encoding='utf-8'))
        for name,sha in manifest['source_sha256'].items():assert common.sha(Path(__file__).parent/name)==sha,name
        for kind,folder in [('cosine',COS),('ridge',RIDGE)]:
            assert common.sha(folder/'selection.json')==manifest['sources'][kind]['selection_sha256']
            assert common.sha(folder/'validation_grid.csv')==manifest['sources'][kind]['validation_sha256']
        rows=[]
        for ds in common.DATASETS:
            corpus,x=ridge.corpus_and_matrix(ds)
            variants=[('RecVAE+PIA','cosine',{'alpha':0,'tau':20,'gate':'fixed'})]
            for cfg in manifest['validation_choices'][ds]:
                label=('Cosine' if cfg['family']=='cosine' else 'Ridge')+('-Fixed' if cfg['variant']=='fixed' else '-Adaptive')
                variants.append((label,cfg['family'],cfg))
            chosen=manifest['chosen'][ds]
            for seed in [0,1,2]:
                base=np.load(COS/f'{ds}_base_s{seed}.npy',mmap_mode='r')
                for name,kind,choice in variants:
                    config=ResidualConfig(**{k:choice[k] for k in ['alpha','tau','gate']})
                    local=get_local(ds,kind,choice)
                    selected=(kind==chosen['family'] and config.alpha==chosen['alpha'] and
                              config.tau==chosen['tau'] and config.gate==chosen['gate'] and
                              name.endswith('Fixed' if chosen['variant']=='fixed' else 'Adaptive'))
                    print('FROZEN TEST',ds,seed,name,'selected',selected,flush=True)
                    metrics,users=common.evaluate(corpus,x,base,local,'test',[config],per_user=True)
                    rows.append({'dataset':ds,'seed':seed,'run':name,'family':kind,'selected':selected,**config.__dict__,**metrics[0]})
                    pd.DataFrame(users).to_csv(OUT/f'{ds}_{name}_s{seed}.users.csv',index=False)
                    # Check the vectorised metrics against the unchanged shared evaluator.
                    if seed==0:
                        ids=np.sort(corpus.data_df['test'].user_id.unique())[:35]
                        def score_fn(u):
                            h=x[u]
                            return np.asarray(base[u]) if config.alpha==0 else common.normalize_unseen(np.asarray(base[u]),h)+common.gate_weights(np.asarray(h.sum(axis=1)).ravel(),config)[:,None]*np.asarray(local[u])
                        slow,_=common.evaluate_full_sort(corpus,'test',ids,[50],['NDCG','RECALL'],score_fn,32)
                        fast=common.fast_metrics(score_fn(ids),ids,corpus,'test',common.positive_matrix(corpus,'test'),[50])
                        assert abs(slow['NDCG@50']-fast['NDCG@50'].mean())<1e-10
                pd.DataFrame(rows).to_csv(OUT/'test_results.csv',index=False)
        df=pd.DataFrame(rows)
        metrics=['NDCG@50','RECALL@20','RECALL@50','NDCG@100']
        df.groupby(['dataset','run'])[metrics].agg(['mean','std','count']).to_csv(OUT/'summary.csv')
        base=df[df.run=='RecVAE+PIA'];chosen=df[df.selected]
        pd.concat([base,chosen.assign(run='SelectedResidual')]).to_csv(OUT/'selected_results.csv',index=False)
        (OUT/'completed.json').write_text(json.dumps({'evaluations':len(df),'selected_evaluations':len(chosen),
            'selection_sha256':common.sha(OUT/'selection.json'),'shared_evaluator_agreement':True,
            'completed_at':time.strftime('%Y-%m-%dT%H:%M:%S%z')},indent=2),encoding='utf-8')
        print(pd.concat([base,chosen.assign(run='SelectedResidual')]).groupby(['dataset','run'])[metrics].mean().to_string(),flush=True)


if __name__=='__main__':main()
