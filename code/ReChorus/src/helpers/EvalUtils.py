# -*- coding: UTF-8 -*-
"""Full-sort evaluation shared by the VAE runner and the matrix-factorisation runner.

Every model of this reproduction is evaluated with the protocol of the VAE-CF
literature (Liang et al., WWW'18; the paper under reproduction): for each held-out
user the model scores *all* items, the items of the training history are masked,
and the held-out positives are ranked.  Because MovieLens-1M / Grocery users can
have several held-out positives, the metrics are aggregated per user over the
whole positive set:

    NDCG@K    = DCG@K / IDCG@K   with binary relevance and IDCG over min(|pos|, K)
    Recall@K  = |topK  intersect  pos| / |pos|
    HR@K      = 1[|topK intersect pos| > 0]
    Precision@K = |topK intersect pos| / K
"""
import numpy as np


def _user_positives(corpus, phase):
    df = corpus.data_df[phase]
    positives = {}
    for u, i in zip(df['user_id'].values, df['item_id'].values):
        positives.setdefault(int(u), []).append(int(i))
    return {u: np.array(sorted(set(v))) for u, v in positives.items()}


def _idcg_table(maxk):
    """idcg[k][n] = sum_{j=1..n} 1 / log2(j+1)  (ideal DCG of n positives at k)."""
    disc = 1.0 / np.log2(np.arange(2, maxk + 2))
    cum = np.concatenate([[0.0], np.cumsum(disc)])
    return cum


def metrics_for_user(scores, positives, topks, metrics, idcg_cum=None):
    """Metrics of one user, given a score vector of length n_items."""
    if not topks or any(int(k) != k or k <= 0 for k in topks):
        raise ValueError('topks must contain positive integers')
    if np.isnan(scores).any() or np.isposinf(scores).any():
        raise ValueError('Ranking scores contain NaN or positive infinity')
    maxk = int(max(topks))
    # Masked items must never re-enter top-K when fewer than K items remain.
    candidates = np.flatnonzero(np.isfinite(scores))
    if len(candidates) > maxk:
        part = candidates[np.argpartition(-scores[candidates], maxk - 1)[:maxk]]
    else:
        part = candidates
    top = part[np.argsort(-scores[part], kind='stable')]
    rel = np.zeros(maxk, dtype=np.float64)
    rel[:len(top)] = np.isin(top, positives)
    cum_hits = np.cumsum(rel)
    dcg_cum = np.cumsum(rel / np.log2(np.arange(2, maxk + 2)))
    if idcg_cum is None:
        idcg_cum = _idcg_table(maxk)
    n_pos = len(positives)
    out = {}
    for k in topks:
        hits = float(cum_hits[k - 1])
        dcg = float(dcg_cum[k - 1])
        idcg = float(idcg_cum[min(n_pos, k)])
        for metric in metrics:
            if metric == 'NDCG':
                out['NDCG@{}'.format(k)] = dcg / idcg if idcg > 0 else 0.0
            elif metric == 'RECALL':
                out['RECALL@{}'.format(k)] = hits / max(1, n_pos)
            elif metric == 'HR':
                out['HR@{}'.format(k)] = 1.0 if hits > 0 else 0.0
            elif metric == 'PRECISION':
                out['PRECISION@{}'.format(k)] = hits / k
            else:
                raise ValueError('Unknown metric {}'.format(metric))
    return out


def evaluate_full_sort(corpus, phase, users, topks, metrics, score_batch, batch_size,
                       mask_dev_for_test=True, collect_per_user=False):
    """Run full-sort evaluation.

    :param score_batch: callable(np.ndarray[user_ids]) -> np.ndarray [B, n_items]
    :param mask_dev_for_test: when evaluating the test split, also mask the items that
           only appear in the validation split (they are known positives and should not
           be recommended again).
    :return: (result_dict, per_user_rows)
    """
    n_items = corpus.n_items
    positives = _user_positives(corpus, phase)
    dev_positives = _user_positives(corpus, 'dev') if (phase == 'test' and mask_dev_for_test) else {}
    train_sets = corpus.train_clicked_set
    idcg_cum = _idcg_table(int(max(topks)))

    metric_keys = ['{}@{}'.format(m, k) for k in topks for m in metrics]
    values = {key: [] for key in metric_keys}
    rows = []
    for start in range(0, len(users), batch_size):
        ub = np.asarray(users[start:start + batch_size])
        scores = np.asarray(score_batch(ub), dtype=np.float64)
        assert scores.shape == (len(ub), n_items), (scores.shape, len(ub), n_items)
        scores[:, 0] = -np.inf
        for r, u in enumerate(ub):
            blocked = train_sets.get(int(u), set())
            if blocked:
                scores[r, list(blocked)] = -np.inf
            if dev_positives:
                dev_items = dev_positives.get(int(u), ())
                if len(dev_items):
                    scores[r, list(dev_items)] = -np.inf
        for r, u in enumerate(ub):
            pos = positives[int(u)]
            res = metrics_for_user(scores[r], pos, topks, metrics, idcg_cum)
            for key in metric_keys:
                values[key].append(res[key])
            if collect_per_user:
                rows.append({'user_id': int(u), 'n_pos': int(len(pos)),
                             'n_train': int(len(train_sets.get(int(u), set()))),
                             **res})
    result = {key: float(np.mean(v)) for key, v in values.items()}
    return result, rows
