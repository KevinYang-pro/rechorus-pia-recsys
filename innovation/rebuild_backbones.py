"""Restore six original RecVAE+PIA checkpoints from saved commands.

Existing weights are never overwritten. The old absolute machine paths in the
recorded commands are replaced with paths relative to this project.
"""
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
PROJECT=ROOT if (ROOT/'code/ReChorus/src').exists() else ROOT/'null-3/null-3'


def main():
    for ds in ['MovieLens_1M','Grocery_and_Gourmet_Food']:
        for seed in [0,1,2]:
            folder='verified_20261201' if seed==0 else 'verified_additional_seeds'
            tag=f'{ds}_RecVAE+PIA_s{seed}'
            directory=PROJECT/'results'/folder
            target=directory/'models'/(tag+'.pt')
            if target.exists():
                print('KEEP EXISTING',target,flush=True);continue
            source=json.loads((directory/'logs'/(tag+'.command.json')).read_text(encoding='utf-8'))
            command=[sys.executable]+source[1:]
            if os.environ.get('CUDA_VISIBLE_DEVICES') == '':
                command[command.index('--gpu')+1]=''
            target.parent.mkdir(parents=True,exist_ok=True)
            log=PROJECT/'results/rebuilt_backbone_logs'/(tag+'.txt');log.parent.mkdir(parents=True,exist_ok=True)
            for key,value in [('--path',str(PROJECT/'data')),('--log_file',str(log)),('--model_path',str(target))]:
                command[command.index(key)+1]=value
            env=dict(os.environ,PYTHONIOENCODING='utf-8',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
            with log.with_suffix('.console.txt').open('w',encoding='utf-8') as output:
                subprocess.run(command,cwd=PROJECT/'code/ReChorus/src',env=env,stdout=output,stderr=subprocess.STDOUT,check=True)
            print('RESTORED',target,flush=True)


if __name__=='__main__':main()
