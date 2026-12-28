"""Verify locked final configurations against actual ReChorus inference."""
import argparse
import importlib.util
import json
from pathlib import Path
import numpy as np
import torch
import run_innovation as common
import run_frozen_final as final
from graph_residual import binary_matrix,normalize_unseen,gate_weights,ResidualConfig


def main():
    # Read the fresh outputs of repeat_complete.py, leaving reference summaries untouched.
    final.COS=common.PROJECT/'results/repeated_cosine'
    final.RIDGE=common.PROJECT/'results/repeated_ridge'
    final.OUT=common.PROJECT/'results/repeated_final'
    torch.set_num_threads(4)
    spec=importlib.util.spec_from_file_location('adapter',Path(__file__).parent/'CalibratedResidualRecVAE.py')
    adapter=importlib.util.module_from_spec(spec);spec.loader.exec_module(adapter)
    selection=json.loads((final.OUT/'selection.json').read_text(encoding='utf-8'));checks=[]
    for ds in common.DATASETS:
        cfg=selection['chosen'][ds]
        corpus,x=final.ridge.corpus_and_matrix(ds)
        command=json.loads((common.PROJECT/'results/verified_20261201/logs'/f'{ds}_RecVAE+PIA_s0.command.json').read_text(encoding='utf-8'))
        parser=adapter.CalibratedResidualRecVAE.parse_model_args(argparse.ArgumentParser(add_help=False))
        args,_=parser.parse_known_args(command)
        args.device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        for key,value in [('family',cfg['family']),('ridge',cfg.get('ridge',100)),('alpha',cfg['alpha']),('gate',cfg['gate']),('tau',cfg['tau'])]:setattr(args,'residual_'+key,value)
        model=adapter.CalibratedResidualRecVAE(args,corpus).to(args.device).eval()
        ck=common.PROJECT/'results/verified_20261201/models'/f'{ds}_RecVAE+PIA_s0.pt'
        model.load_state_dict(torch.load(ck,map_location=args.device,weights_only=True))
        users=np.sort(corpus.data_df['dev'].user_id.unique())[:35];h=x[users]
        base=np.load(final.COS/f'{ds}_base_s0.npy',mmap_mode='r')[users]
        local=final.get_local(ds,cfg['family'],cfg)[users]
        expected=normalize_unseen(base,h)+gate_weights(h.sum(axis=1).A.ravel(),ResidualConfig(cfg['alpha'],cfg['tau'],cfg['gate']))[:,None]*local
        with torch.no_grad():actual=model.inference(torch.from_numpy(h.toarray()).to(args.device)).cpu().numpy()
        np.testing.assert_allclose(actual,expected,rtol=3e-4,atol=3e-4)
        fast=common.fast_metrics(actual,users,corpus,'dev',common.positive_matrix(corpus,'dev'),[50])
        slow,_=common.evaluate_full_sort(corpus,'dev',users,[50],['NDCG','RECALL'],lambda u:actual[np.searchsorted(users,u)],32)
        assert abs(fast['NDCG@50'].mean()-slow['NDCG@50'])<1e-10
        checks.append({'dataset':ds,'max_score_difference':float(np.max(np.abs(actual-expected))),
                       'reference_metric_agreement':True,'strict_original_checkpoint_load':True})
        print('FINAL ADAPTER VERIFIED',ds,flush=True)
    (final.OUT/'adapter_verification.json').write_text(json.dumps({'passed':True,'checks':checks},indent=2),encoding='utf-8')


if __name__=='__main__':main()
