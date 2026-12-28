# -*- coding: UTF-8 -*-
"""Convert GroupLens ratings.dat to tab-separated ReChorus interactions.

Keep ratings of at least four stars, then users with at least five retained
items. Split within users with seed 0. By default no negatives are sampled
because the evaluation ranks the entire catalog.

Run from the repository root with python code/experiments/prepare_ml1m.py.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--raw', type=str,
                        default=os.path.join(os.path.dirname(__file__), '..', '..', 'data',
                                             'MovieLens_1M', 'raw'))
    parser.add_argument('--out', type=str,
                        default=os.path.join(os.path.dirname(__file__), '..', '..', 'data',
                                             'MovieLens_1M'))
    parser.add_argument('--min_rating', type=int, default=4)
    parser.add_argument('--min_user_pos', type=int, default=5)
    parser.add_argument('--test_ratio', type=float, default=0.1)
    parser.add_argument('--dev_ratio', type=float, default=0.1)
    parser.add_argument('--num_neg', type=int, default=0,
                        help='Number of sampled negatives stored for the framework sampled '
                             'protocol. 0 omits the column: all experiments of this reproduction '
                             'use full-sort evaluation and do not need it.')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()

    rng = np.random.RandomState(args.seed)
    ratings = pd.read_csv(os.path.join(args.raw, 'ratings.dat'), sep='::', engine='python',
                          names=['user_id', 'item_id', 'rating', 'time'])
    print('raw ratings:', ratings.shape)
    pos = ratings[ratings['rating'] >= args.min_rating]
    counts = pos.groupby('user_id').size()
    keep_users = set(counts[counts >= args.min_user_pos].index)
    pos = pos[pos['user_id'].isin(keep_users)]
    # keep items that still have interactions
    item_counts = pos.groupby('item_id').size()
    keep_items = set(item_counts[item_counts >= 1].index)
    pos = pos[pos['item_id'].isin(keep_items)]
    print('positive interactions: {}, users: {}, items: {}'.format(
        len(pos), pos.user_id.nunique(), pos.item_id.nunique()))

    users = sorted(pos['user_id'].unique())
    items = sorted(pos['item_id'].unique())
    u_map = {u: i + 1 for i, u in enumerate(users)}
    i_map = {i: j + 1 for j, i in enumerate(items)}
    pos = pos.assign(user_id=pos['user_id'].map(u_map), item_id=pos['item_id'].map(i_map))
    n_users, n_items = len(users), len(items)

    train_rows, dev_rows, test_rows = [], [], []
    for uid, grp in pos.groupby('user_id'):
        idx = rng.permutation(len(grp))
        n = len(grp)
        n_test = max(1, int(round(n * args.test_ratio)))
        n_dev = max(1, int(round(n * args.dev_ratio)))
        if n - n_test - n_dev < 1:          # guarantee a non-empty training set
            n_test, n_dev = 1, 1
        test_idx, dev_idx, train_idx = idx[:n_test], idx[n_test:n_test + n_dev], idx[n_test + n_dev:]
        train_rows.append(grp.iloc[train_idx])
        dev_rows.append(grp.iloc[dev_idx])
        test_rows.append(grp.iloc[test_idx])
    train = pd.concat(train_rows).sort_values(['user_id', 'time']).reset_index(drop=True)
    dev = pd.concat(dev_rows).sort_values(['user_id', 'time']).reset_index(drop=True)
    test = pd.concat(test_rows).sort_values(['user_id', 'time']).reset_index(drop=True)

    # sampled negatives (not used by full-sort evaluation, kept for format parity)
    seen = {}
    for df, key in ((train, 'train'), (dev, 'dev'), (test, 'test')):
        for u, i in zip(df['user_id'], df['item_id']):
            seen.setdefault(int(u), set()).add(int(i))
    for df in (dev, test):
        if args.num_neg <= 0:
            continue
        neg = []
        for u in df['user_id']:
            blocked = seen[int(u)]
            cand = []
            while len(cand) < args.num_neg:
                j = int(rng.randint(1, n_items + 1))
                if j not in blocked:
                    cand.append(j)
            neg.append(cand)
        df['neg_items'] = neg

    os.makedirs(args.out, exist_ok=True)
    train[['user_id', 'item_id', 'time']].to_csv(os.path.join(args.out, 'train.csv'),
                                                 sep='\t', index=False)
    cols = ['user_id', 'item_id', 'time'] + (['neg_items'] if args.num_neg > 0 else [])
    dev[cols].to_csv(os.path.join(args.out, 'dev.csv'), sep='\t', index=False)
    test[cols].to_csv(os.path.join(args.out, 'test.csv'), sep='\t', index=False)

    # item metadata (title popularity placeholder) kept so that the directory layout
    # matches the datasets shipped with ReChorus
    meta = pd.DataFrame({'item_id': np.arange(1, n_items + 1)})
    meta.to_csv(os.path.join(args.out, 'item_meta.csv'), sep='\t', index=False)

    stats = {
        'n_users': int(n_users), 'n_items': int(n_items),
        'n_train': int(len(train)), 'n_dev': int(len(dev)), 'n_test': int(len(test)),
        'n_dev_users': int(dev.user_id.nunique()), 'n_test_users': int(test.user_id.nunique()),
        'density': float(len(train) / (n_users * n_items)),
        'mean_train_per_user': float(len(train) / train.user_id.nunique()),
        'protocol': 'ratings>=%d positive; users with >=%d positives; random %.0f%%/%.0f%% holdout'
                    % (args.min_rating, args.min_user_pos, args.dev_ratio * 100, args.test_ratio * 100),
    }
    with open(os.path.join(args.out, 'stats.json'), 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
