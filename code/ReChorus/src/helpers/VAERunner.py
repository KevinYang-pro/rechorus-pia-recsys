# -*- coding: UTF-8 -*-
"""Runner for the VAE-based collaborative filtering models.

The training loop is the one of the official implementation of the paper
(https://github.com/amazon-science/PIAVAE): full user vectors as mini-batches,
multinomial reconstruction + beta-annealed KL, optional PIA alignment, and the
adaptive lambda schedule of Algorithm 1.  Evaluation is full-sort (see
``EvalUtils``), which is the protocol of the VAE-CF literature and the one used
for every model of this reproduction.
"""
import json
import logging
import os
import time

import numpy as np
import torch
from scipy import sparse
from tqdm import tqdm

from helpers.BaseRunner import BaseRunner
from helpers.EvalUtils import evaluate_full_sort
from utils.optimizer import AdamNormGrad


class VAERunner(BaseRunner):
    supports_save = False
    @staticmethod
    def parse_runner_args(parser):
        parser = BaseRunner.parse_runner_args(parser)
        parser.add_argument('--dump_user_metrics', type=int, default=0,
                            help='Save per-user test metrics (needed for the user-group study).')
        parser.add_argument('--log_history', type=int, default=1,
                            help='Save the per-epoch training history as json.')
        parser.add_argument('--eval_max_users', type=int, default=0,
                            help='Evaluate on at most N held-out users (deterministic subsample); '
                                 '0 = all users. Useful for very large datasets.')
        parser.add_argument('--vae_optimizer', type=str, default='adam_norm_grad',
                            choices=['adam', 'adam_norm_grad'],
                            help='"adam_norm_grad" is the optimizer of the released PIAVAE code '
                                 '(per-tensor gradient normalisation); "adam" is the v1 default.')
        parser.add_argument('--beta_anneal_steps', type=int, default=200000,
                            help='Number of SGD steps over which beta is annealed to beta_cap, as '
                                 'in the released code (200000). 0 = v1 behaviour (anneal over '
                                 '--beta_warmup_epochs epochs).')
        parser.add_argument('--align_schedule', type=str, default='epoch',
                            choices=['epoch', 'eval'],
                            help='"epoch" = released-code schedule: lambda doubles when the epoch '
                                 'index passes (last improvement + patience); "eval" = v1 '
                                 'schedule: doubles after `patience` consecutive non-improving '
                                 'evaluations.')
        parser.add_argument('--beta_schedule', choices=['legacy', 'release'], default='legacy',
                            help='release: min(beta_cap, update_count / anneal_steps); '
                                 'legacy preserves historical experiment semantics.')
        return parser

    def __init__(self, args):
        super().__init__(args)
        self.log_file = args.log_file
        self.dump_user_metrics = args.dump_user_metrics
        self.log_history = args.log_history
        self.eval_max_users = getattr(args, 'eval_max_users', 0)
        self.vae_optimizer = getattr(args, 'vae_optimizer', 'adam_norm_grad')
        self.beta_anneal_steps = int(getattr(args, 'beta_anneal_steps', 200000))
        self.align_schedule = getattr(args, 'align_schedule', 'epoch')
        self.beta_schedule = getattr(args, 'beta_schedule', 'legacy')
        self._prepared = False
        self.history = []
        self.per_user_rows = None
        self.trained = False

    # ------------------------------------------------------------------ data
    def _prepare(self, corpus):
        if self._prepared:
            return
        self.corpus = corpus
        self.n_users, self.n_items = corpus.n_users, corpus.n_items
        tr = corpus.data_df['train']
        rows = tr['user_id'].to_numpy(dtype=np.int64)
        cols = tr['item_id'].to_numpy(dtype=np.int64)
        self.X = sparse.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)),
                                   shape=(self.n_users, self.n_items))
        self.X.sum_duplicates()
        self.X.data[:] = 1.0
        self.train_users = np.array(sorted(set(rows.tolist())), dtype=np.int64)
        self._prepared = True

    def _score_fn(self, model):
        def fn(users):
            x = torch.from_numpy(self.X[np.asarray(users)].toarray()).to(model.device)
            return model.inference(x).float().cpu().numpy()
        return fn

    # -------------------------------------------------------------- evaluate
    def evaluate(self, dataset, topks, metrics):
        self._prepare(dataset.corpus)
        model = dataset.model
        phase = dataset.phase
        users = np.array(sorted(set(dataset.corpus.data_df[phase]['user_id'].tolist())))
        if self.eval_max_users and len(users) > self.eval_max_users:
            rng = np.random.RandomState(0)
            users = np.sort(rng.choice(users, size=self.eval_max_users, replace=False))
        was_training = model.training
        model.eval()
        with torch.no_grad():
            result, rows = evaluate_full_sort(
                dataset.corpus, phase, users, topks, metrics,
                self._score_fn(model), self.eval_batch_size,
                collect_per_user=(bool(self.dump_user_metrics) and phase == 'test' and self.trained))
        if was_training:
            model.train()
        if phase == 'test' and self.trained and self.dump_user_metrics:
            self.per_user_rows = rows
            path = os.path.join(self.log_path, self.save_appendix + '.test_users.csv')
            import pandas as pd
            pd.DataFrame(rows).to_csv(path, index=False)
            logging.info('Per-user test metrics saved to {}'.format(path))
        return result

    # --------------------------------------------------------------- training
    def _train_step(self, model, x, beta, lam, detach, dropout, names):
        for name in names:
            self.optimizers[name].zero_grad()
        out = model(x, dropout, sample=True)
        rec, kl, align = model.loss_terms(x, out, detach_align=detach)
        loss = rec + beta * kl + lam * align
        loss.backward()
        for name in names:
            self.optimizers[name].step()
        return (float(loss.detach().cpu()), float(rec.detach().cpu()),
                float(kl.detach().cpu()), float(align.detach().cpu()))

    def train(self, data_dict):
        model = data_dict['train'].model
        self._prepare(data_dict['train'].corpus)
        groups = model.parameter_groups()
        opt_cls = AdamNormGrad if self.vae_optimizer == 'adam_norm_grad' else torch.optim.Adam
        self.optimizers = {name: opt_cls(params, lr=self.learning_rate, weight_decay=self.l2)
                           for name, params in groups.items()}
        logging.info('VAE optimizer: {} (lr={}, l2={})'.format(
            self.vae_optimizer, self.learning_rate, self.l2))
        if model.alternating:
            encoder_names = ['encoder', 'anchors'] if 'anchors' in groups else ['encoder']
            decoder_names = ['decoder']
        else:
            encoder_names = list(groups.keys())
            decoder_names = []

        steps_per_epoch = int(np.ceil(len(self.train_users) / self.batch_size))
        if self.beta_anneal_steps > 0:
            total_anneal_steps = self.beta_anneal_steps
        else:
            total_anneal_steps = max(1, model.beta_warmup_epochs * steps_per_epoch)
        logging.info('VAE training: {} users, {} items, {} steps/epoch, beta warm-up over {} steps'
                     .format(self.n_users, self.n_items, steps_per_epoch, total_anneal_steps))

        best_metric, best_epoch, stale, stale_es = -np.inf, 0, 0, 0
        lam = float(model.align_lambda)
        anchor_epoch = max(1, int(model.align_warmup_epoch))
        step = 0
        # Use the globally seeded generator, as in the released implementation.
        rng = np.random
        start_time = time.time()

        for epoch in range(1, self.epoch + 1):
            schedule_epoch = epoch - 1 if self.beta_schedule == 'release' else epoch
            if (model.align_lambda > 0 and self.align_schedule == 'epoch'
                    and schedule_epoch > anchor_epoch + model.align_patience):
                anchor_epoch = schedule_epoch
                lam *= model.align_scale
                logging.info('PIA (epoch schedule): lambda = {:.3f} at epoch {}'
                             .format(lam, epoch))
            model.train()
            losses, recs, kls, aligns, t0 = [], [], [], [], time.time()
            if model.alternating:
                # RecVAE: 3 encoder epochs, then 1 decoder epoch (official schedule)
                passes = [(encoder_names, model.dropout_vae)] * model.encoder_steps
                passes += [(decoder_names, 0.0)] * model.decoder_steps
            else:
                passes = [(encoder_names, model.dropout_vae)]
            for pass_names, pass_dropout in passes:
                if model.alternating and pass_names is decoder_names:
                    model.update_prior()
                perm = rng.permutation(self.train_users)
                for start in range(0, len(perm), self.batch_size):
                    ub = perm[start:start + self.batch_size]
                    x = torch.from_numpy(self.X[ub].toarray()).to(model.device)
                    if self.beta_schedule == 'release':
                        beta = (model.beta_cap if model.alternating else
                                min(model.beta_cap, step / total_anneal_steps))
                    else:
                        beta = min(model.beta_cap,
                                   model.beta_cap * (step + 1) / total_anneal_steps)
                    detach = epoch <= model.align_warmup_epoch
                    step_loss, step_rec, step_kl, step_align = self._train_step(
                        model, x, beta, lam, detach, pass_dropout, pass_names)
                    losses.append(step_loss)
                    if not np.isfinite(step_loss):
                        raise FloatingPointError('Non-finite VAE loss at epoch {}'.format(epoch))
                    recs.append(step_rec)
                    kls.append(step_kl)
                    aligns.append(step_align)
                    step += 1
            train_loss = float(np.mean(losses)) if losses else float('nan')
            mean_rec = float(np.mean(recs)) if recs else float('nan')
            mean_kl = float(np.mean(kls)) if kls else float('nan')
            mean_align = float(np.mean(aligns)) if aligns else 0.0
            train_time = time.time() - t0

            if epoch % self.eval_interval != 0:
                logging.info('Epoch {:<5} loss={:<.4f} rec={:<.1f} kl={:<.2f} align={:<.6f} '
                             '[{:<3.1f} s] (dev skipped)'.format(
                                 epoch, train_loss, mean_rec, mean_kl, mean_align, train_time))
                continue

            dev = self.evaluate(data_dict['dev'], [self.main_topk], self.metrics)
            value = dev.get(self.main_metric, list(dev.values())[0])
            improved = value > best_metric + 1e-6
            if improved:
                best_metric, best_epoch, stale, stale_es = value, epoch, 0, 0
                model.save_model()
                if model.align_lambda > 0 and self.align_schedule == 'epoch':
                    anchor_epoch = max(anchor_epoch, schedule_epoch)
            else:
                stale += 1
                stale_es += 1
            if (model.align_lambda > 0 and self.align_schedule == 'eval'
                    and stale >= model.align_patience):
                lam *= model.align_scale
                stale = 0
                logging.info('PIA (eval schedule): no validation improvement for {} evaluations '
                             '-> lambda = {:.3f}'.format(model.align_patience, lam))
            logging.info('Epoch {:<5} loss={:<.4f} rec={:<.1f} kl={:<.2f} align={:<.6f} '
                         '[{:<3.1f} s]\tdev={}\tlambda={:.3f} {}'.format(
                             epoch, train_loss, mean_rec, mean_kl, mean_align, train_time,
                             self._fmt(dev), lam, '*' if improved else ''))
            self.history.append({'epoch': epoch, 'loss': train_loss, 'beta': beta,
                                 'lambda': lam, 'rec': mean_rec, 'kl': mean_kl,
                                 'align': mean_align, 'dev': dev})
            if self.early_stop > 0 and stale_es >= self.early_stop:
                logging.info('Early stop at epoch {} (no dev improvement for {} evaluations)'
                             .format(epoch, stale_es))
                break

        logging.info('Best epoch {} with dev {}={:.4f} [{:.1f} s]'.format(
            best_epoch, self.main_metric, best_metric, time.time() - start_time))
        if best_epoch > 0 and os.path.exists(model.model_path):
            model.load_model()
        else:
            logging.warning('No validation checkpoint was saved (epoch budget shorter than '
                            'one evaluation interval); keeping the last-epoch weights.')
        self.trained = True
        if self.log_history and self.history:
            path = os.path.splitext(self.log_file)[0] + '.history.json'
            with open(path, 'w', encoding='utf-8') as f:
                json.dump(self.history, f, indent=1)
            logging.info('Training history saved to {}'.format(path))

    @staticmethod
    def _fmt(result):
        return ','.join('{}:{:.4f}'.format(k, v) for k, v in sorted(result.items()))
