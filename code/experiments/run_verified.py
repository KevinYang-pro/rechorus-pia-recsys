"""Audited, isolated reruns. Historical results are never overwritten.

python run_verified.py --seeds 0 --output results/verified_20261201
python run_verified.py --seeds 0,1,2 --output results/verified_multiseed
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'code/ReChorus/src'
DATA = ROOT / 'data'

VAE = ['--latent_dim','200','--hidden_dim','600','--dropout_vae','.5',
       '--lr','5e-4','--l2','0','--batch_size','500',
       '--vae_optimizer','adam','--beta_schedule','release',
       '--beta_anneal_steps','200000','--beta_cap','.3',
       '--align_schedule','epoch','--align_warmup_epoch','10',
       '--align_patience','5','--align_scale','2','--align_mode','release']
REC = ['--beta_cap','.005','--beta_anneal_steps','0','--rec_kl_norm','l1']
CONFIGS = {
    'MultiVAE': ('MultiVAE', VAE + ['--align_lambda','0']),
    'MultiVAE-IAF': ('MultiVAE', VAE + ['--posterior','iaf','--flow_impl','pyro','--align_lambda','0']),
    'MultiVAE-IAF+PIA': ('MultiVAE', VAE + ['--posterior','iaf','--flow_impl','pyro','--align_lambda','8']),
    'RecVAE': ('RecVAE', VAE + REC + ['--align_lambda','0']),
    'RecVAE+PIA': ('RecVAE', VAE + REC + ['--align_lambda','8']),
    'BPRMF': ('BPRMF', ['--emb_size','64','--lr','.001','--l2','1e-6','--num_neg','1','--batch_size','2048']),
    'NeuMF': ('NeuMF', ['--emb_size','64','--layers','[64]','--dropout','.2',
                       '--lr','.0005','--l2','1e-7','--num_neg','1','--batch_size','2048']),
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_data(datasets):
    import pandas as pd
    out = {}
    for ds in datasets:
        frames = {s: pd.read_csv(DATA/ds/(s+'.csv'), sep='\t', usecols=['user_id','item_id'])
                  for s in ['train','dev','test']}
        pairs = {s:set(map(tuple, f.values)) for s,f in frames.items()}
        overlap = {a+'-'+b:len(pairs[a]&pairs[b]) for a,b in [('train','dev'),('train','test'),('dev','test')]}
        if any(overlap.values()):
            raise ValueError(f'{ds}: interaction leakage: {overlap}')
        train_users = set(frames['train'].user_id)
        if any(set(frames[s].user_id)-train_users for s in ['dev','test']):
            raise ValueError(f'{ds}: held-out users lack a training history')
        out[ds] = {'rows':{s:len(f) for s,f in frames.items()},
                   'users':len(set().union(*(set(f.user_id) for f in frames.values()))),
                   'items':len(set().union(*(set(f.item_id) for f in frames.values()))),
                   'overlap':overlap,
                   'sha256':{s:sha256(DATA/ds/(s+'.csv')) for s in frames}}
    return out


def parse_metrics(text, split):
    matches = re.findall(re.escape(split)+r' After Training: \(([^)]*)\)', text)
    if split == 'Dev':
        matches = re.findall(r'Dev  After Training: \(([^)]*)\)', text)
    if not matches:
        raise RuntimeError(f'Missing final {split} metrics')
    return {k:float(v) for k,v in re.findall(r'([A-Z]+@\d+):([\d.eE+-]+)', matches[-1])}


def write_summary(out, rows):
    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(out/'metrics.csv', index=False)
    ok = df[df.status == 'ok']
    if ok.empty: return
    metrics = [c for c in ok if c.startswith('test_')]
    summary = ok.groupby(['dataset','run'])[metrics].agg(['mean','std','count'])
    summary.to_csv(out/'summary.csv')
    lines = ['# 本次实跑结果', '', '仅汇总本目录新产生的日志；不读取历史实验表。', '',
             '| 数据集 | 模型 | 种子数 | NDCG@50 | Recall@20 | Recall@50 | NDCG@100 |',
             '|---|---|---:|---:|---:|---:|---:|']
    for (ds,name), group in ok.groupby(['dataset','run'], sort=False):
        vals = []
        for metric in ['NDCG@50','RECALL@20','RECALL@50','NDCG@100']:
            v = group['test_'+metric]
            vals.append(f'{v.mean():.4f}' + (f' ± {v.std():.4f}' if len(v)>1 else ''))
        lines.append(f'| {ds} | {name} | {len(group)} | '+' | '.join(vals)+' |')
    lines += ['', '单种子不支持显著性或稳定性结论。课程数据与原论文数据/切分不同，数值不能直接对照论文表 1。',
              'PIA 作用应比较 MultiVAE-IAF+PIA 与 MultiVAE-IAF，以控制后验结构；RecVAE 同理。',
              '默认按验证集 NDCG@50 选择 checkpoint；测试时屏蔽训练及验证物品。']
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--datasets', default='MovieLens_1M,Grocery_and_Gourmet_Food')
    p.add_argument('--models', default=','.join(CONFIGS))
    p.add_argument('--seeds', default='0')
    p.add_argument('--epochs', type=int, default=0)
    p.add_argument('--output', default='results/verified_20261201')
    p.add_argument('--gpu', default='0')
    p.add_argument('--resume', action='store_true')
    a = p.parse_args()
    import torch
    import numpy as np
    import pandas as pd
    torch.set_num_threads(4)
    datasets, names = a.datasets.split(','), a.models.split(',')
    seeds = [int(s) for s in a.seeds.split(',')]
    for name in names:
        if name not in CONFIGS: p.error(f'unknown model {name}')
    out = (ROOT/a.output).resolve()
    if (out/'manifest.json').exists() and not a.resume:
        p.error('Output already exists; choose a new directory or explicitly use --resume')
    out.mkdir(parents=True, exist_ok=True)
    for d in ['logs','models']: (out/d).mkdir(exist_ok=True)
    data_audit = audit_data(datasets)
    code_hashes = {str(f.relative_to(ROOT)):sha256(f) for f in (ROOT/'code').rglob('*.py')
                   if '__pycache__' not in str(f)}
    manifest = {'arguments':vars(a), 'python':sys.version, 'executable':sys.executable,
                'platform':platform.platform(), 'torch':torch.__version__,
                'cuda':torch.version.cuda, 'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                'versions':{m:importlib.metadata.version(m) for m in ['numpy','pandas','scipy','scikit-learn','pyro-ppl']},
                'reference_commit':'f72d408a75f0c3d70e0fa137a60cd6dae8f6da0b',
                'data':data_audit, 'source_sha256':code_hashes,
                'protocol':'transductive course datasets; full catalogue; mask train/dev at test; validation NDCG@50',
                'started_at':time.strftime('%Y-%m-%dT%H:%M:%S%z')}
    if a.resume:
        old = json.loads((out/'manifest.json').read_text(encoding='utf-8'))
        if old['source_sha256'] != code_hashes or old['data'] != data_audit:
            p.error('Code or data changed; resume into a fresh output directory')
    else:
        (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    rows = pd.read_csv(out/'metrics.csv').to_dict('records') if a.resume and (out/'metrics.csv').exists() else []
    env = dict(os.environ, PYTHONIOENCODING='utf-8', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')
    for ds in datasets:
        epochs = a.epochs or (200 if ds == 'MovieLens_1M' else 80)
        for name in names:
            model, extra = CONFIGS[name]
            for seed in seeds:
                if any(r['dataset']==ds and r['run']==name and r['seed']==seed and r['status']=='ok' for r in rows):
                    continue
                tag = f'{ds}_{name}_s{seed}'
                log = out/'logs'/(tag+'.txt')
                console = out/'logs'/(tag+'.console.txt')
                cmd = [sys.executable,'-u','main.py','--model_name',model,'--dataset',ds,
                       '--path',str(DATA),'--gpu',a.gpu,'--epoch',str(epochs),
                       '--eval_interval',str(min(4,epochs)),'--early_stop','10',
                       '--topk','20,50,100','--metric','NDCG,RECALL,HR','--main_metric','NDCG@50',
                       '--test_all','1','--eval_protocol','full','--num_workers','0','--buffer','0',
                       '--save_final_results','0','--regenerate','1','--random_seed',str(seed),
                       '--log_file',str(log),'--model_path',str(out/'models'/(tag+'.pt'))] + extra
                (out/'logs'/(tag+'.command.json')).write_text(json.dumps(cmd,ensure_ascii=False,indent=2),encoding='utf-8')
                print(f'START {ds} {name} seed={seed} epochs={epochs}',flush=True)
                t = time.time()
                with console.open('w',encoding='utf-8') as f:
                    proc = subprocess.run(cmd,cwd=SRC,env=env,stdout=f,stderr=subprocess.STDOUT)
                row = {'dataset':ds,'run':name,'seed':seed,'epochs_budget':epochs,
                       'seconds':round(time.time()-t,2),'returncode':proc.returncode,'status':'ok'}
                try:
                    if proc.returncode: raise RuntimeError(f'process exited {proc.returncode}')
                    text = log.read_text(encoding='utf-8')
                    for split in ['Dev','Test']:
                        row.update({split.lower()+'_'+k:v for k,v in parse_metrics(text,split).items()})
                    if not all(np.isfinite(v) for k,v in row.items() if k.startswith(('dev_','test_'))):
                        raise RuntimeError('Non-finite final metrics')
                    if not (out/'models'/(tag+'.pt')).exists():
                        raise RuntimeError('Missing validation checkpoint')
                except Exception as e:
                    row['status'],row['error'] = 'failed',str(e)
                rows = [r for r in rows if (r['dataset'],r['run'],r['seed']) != (ds,name,seed)] + [row]
                write_summary(out,rows)
                print(f"DONE {ds} {name} status={row['status']} NDCG@50={row.get('test_NDCG@50')} seconds={row['seconds']}",flush=True)
                if row['status'] != 'ok':
                    raise RuntimeError(f'Failed run. Inspect {console}')
    (out/'completed.json').write_text(json.dumps({'runs':len(rows),'completed_at':time.strftime('%Y-%m-%dT%H:%M:%S%z')}),encoding='utf-8')


if __name__ == '__main__':
    main()
