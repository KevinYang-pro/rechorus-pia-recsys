"""Verify the reported paired gains using aggregated CSV files and Python only."""
import csv
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent / 'results'
FINAL = ROOT / 'innovation_final_20261202'


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as src:
        return list(csv.DictReader(src))


def check(value, message):
    if not value:
        raise ValueError(message)


def main():
    main_runs = rows(ROOT / 'coursework_final/main_runs.csv')
    controls = rows(ROOT / 'coursework_final/ablation_runs.csv')
    tests = rows(FINAL / 'test_results.csv')
    choice = json.loads((FINAL / 'selection.json').read_text(encoding='utf-8'))['chosen']
    gains = rows(FINAL / 'improvements.csv')
    check((len(main_runs), len(controls), len(tests)) == (42, 8, 30), 'Unexpected run count')
    check(all(r['status'] == 'ok' for r in main_runs + controls), 'Unfinished run')
    check(len(gains) == len(choice) == 2, 'Expected two datasets')
    for gain in gains:
        dataset = gain['dataset']
        cfg = choice[dataset]
        estimator = {'ridge': 'Ridge', 'cosine': 'Cosine'}[cfg['family']]
        selected = estimator + '-' + cfg['variant'].capitalize()
        check(selected == gain['selected'], 'Inconsistent model selection')
        ds = [r for r in tests if r['dataset'] == dataset]

        def paired(model):
            samples = sorted((r for r in ds if r['run'] == model), key=lambda r: int(r['seed']))
            check([int(r['seed']) for r in samples] == [0, 1, 2], 'Missing or duplicate seed')
            return samples

        base = paired('RecVAE+PIA')
        improved = paired(selected)
        check(all(r['gate'] == cfg['gate'] and float(r['alpha']) == cfg['alpha']
                  for r in improved), 'Test configuration differs from validation choice')
        print(dataset, selected)
        for metric, key in [('NDCG@50', 'ndcg50_gain_percent'), ('RECALL@50', 'recall50_gain_percent')]:
            before = [float(r[metric]) for r in base]
            after = [float(r[metric]) for r in improved]
            delta = (mean(after) / mean(before) - 1) * 100
            positive = sum(b > a for a, b in zip(before, after))
            check(math.isclose(delta, float(gain[key]), abs_tol=1e-8), 'Reported gain mismatch')
            check(positive == 3, 'Expected improvement on each seed')
            print(f'  {metric}: {mean(before):.6f} -> {mean(after):.6f} ({delta:+.2f}%, {positive}/3)')
    print('PASS: 42 main runs, 8 ablations, 30 inference evaluations')


if __name__ == '__main__':
    main()
