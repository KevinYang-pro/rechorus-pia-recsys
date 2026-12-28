# -*- coding: UTF-8 -*-
"""Full-sort evaluation runner for the framework's matrix-factorisation models
(BPRMF, NeuMF).

Training is delegated to ``BaseRunner.fit`` unchanged (BPR with negative
sampling).  Only the evaluation is overridden so that every model of the
reproduction is compared on the same candidate set: all items with the training
history masked.  The score matrix is materialised in small user batches to keep
the memory footprint bounded.
"""
import numpy as np
import torch

from helpers.BaseRunner import BaseRunner
from helpers.EvalUtils import evaluate_full_sort


class FullSortRunner(BaseRunner):
    supports_save = False
    def __init__(self, args):
        super().__init__(args)
        self.small_batch = min(self.eval_batch_size, 32)

    def evaluate(self, dataset, topks, metrics):
        corpus = dataset.corpus
        phase = dataset.phase
        model = dataset.model
        device = model.device
        n_items = corpus.n_items
        users = np.array(sorted(set(corpus.data_df[phase]['user_id'].tolist())))
        item_ids = torch.arange(1, n_items, device=device, dtype=torch.long)

        was_training = model.training
        model.eval()

        def score_fn(ub):
            b = len(ub)
            feed = {
                'user_id': torch.as_tensor(ub, dtype=torch.long, device=device),
                'item_id': item_ids.unsqueeze(0).expand(b, -1),
                'batch_size': b,
            }
            with torch.no_grad():
                pred = model(feed)['prediction'].float().cpu().numpy()
            scores = np.full((b, n_items), -np.inf, dtype=np.float64)
            scores[:, 1:] = pred
            return scores

        result, _ = evaluate_full_sort(corpus, phase, users, topks, metrics,
                                       score_fn, self.small_batch)
        if was_training:
            model.train()
        return result

    def predict(self, dataset, save_prediction=False):
        raise NotImplementedError('Full-sort evaluation does not materialise the score matrix.')
