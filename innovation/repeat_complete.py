"""Reproduce the full validation-locked comparison in new directories."""
import sys
import run_innovation as graph
import run_ridge as ridge
import run_frozen_final as final


def main():
    outputs=['results/repeated_cosine','results/repeated_ridge','results/repeated_final']
    for folder in outputs:
        if (graph.PROJECT/folder).exists():raise FileExistsError(f'Preserve old results; {folder} already exists')
    sys.argv=['run_innovation.py','--stage','validation','--output',outputs[0]];graph.main()
    ridge.CACHE=graph.PROJECT/outputs[0];ridge.OUT=graph.PROJECT/outputs[1]
    sys.argv=['run_ridge.py','--stage','validation'];ridge.main()
    final.COS=ridge.CACHE;final.RIDGE=ridge.OUT;final.OUT=graph.PROJECT/outputs[2]
    sys.argv=['run_frozen_final.py','--stage','lock'];final.main()
    sys.argv=['run_frozen_final.py','--stage','test'];final.main()


if __name__=='__main__':main()
