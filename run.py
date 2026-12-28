"""Portable collaboration entry point. Run from anywhere using this file's path."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
PROJECT=ROOT

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('task',choices=['check','smoke','main','ablation','backbones','innovation'])
    p.add_argument('--cpu',action='store_true',help='CPU training for smoke/main/ablation')
    p.add_argument('--seeds',default='0,1,2')
    p.add_argument('--output',help='New result path relative to project')
    a=p.parse_args()
    env=dict(os.environ,PYTHONIOENCODING='utf-8',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
    def call(script,*args):
        subprocess.run([sys.executable,str(PROJECT/script),*args],cwd=PROJECT,env=env,check=True)
    gpu=['--gpu',''] if a.cpu else []
    if a.task=='check':
        call(Path('code/experiments/verify_reproduction.py'))
        call(Path('innovation/test_graph_residual.py'))
    elif a.task=='smoke':
        call(Path('code/experiments/run_verified.py'),'--models','MultiVAE','--seeds','0',
             '--epochs','4','--output',a.output or 'results/rerun_smoke',*gpu)
    elif a.task=='main':
        call(Path('code/experiments/run_verified.py'),'--seeds',a.seeds,
             '--output',a.output or 'results/rerun_main',*gpu)
    elif a.task=='ablation':
        call(Path('workflow/run_ablations.py'),'--seeds','0',
             '--output',a.output or 'results/rerun_ablations',*gpu)
    elif a.task=='backbones':
        if a.cpu:env['CUDA_VISIBLE_DEVICES']=''
        call(Path('innovation/rebuild_backbones.py'))
    else:
        if a.cpu:env['CUDA_VISIBLE_DEVICES']=''
        call(Path('innovation/repeat_complete.py'))

if __name__=='__main__':main()
