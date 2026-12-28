"""Predefined one-factor controls; preserve the audited training source unchanged."""
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
PROJECT = BASE_DIR if (BASE_DIR/'code/ReChorus/src').is_dir() else BASE_DIR/'null-3/null-3'
sys.path.insert(0, str(PROJECT / 'code/experiments'))
import run_verified as runner

BASE = runner.VAE + ['--posterior', 'iaf', '--flow_impl', 'pyro']
runner.CONFIGS = {
    'IAF-no-mask': ('MultiVAE', BASE + ['--align_lambda', '0', '--dropout_vae', '0']),
    'IAF-no-mask+PIA': ('MultiVAE', BASE + ['--align_lambda', '8', '--dropout_vae', '0']),
    # In the released beta formula, 5000 steps reaches cap .3 after 1500 updates.
    'IAF-fast-KL': ('MultiVAE', BASE + ['--align_lambda', '0', '--beta_anneal_steps', '5000']),
    'IAF-fast-KL+PIA': ('MultiVAE', BASE + ['--align_lambda', '8', '--beta_anneal_steps', '5000']),
}
if __name__ == '__main__':
    runner.main()
