# -*- coding: UTF-8 -*-
"""Optimizer used by the official PIAVAE implementation.

The official code (``amazon-science/PIAVAE/utils/optimizer.py``) trains the
encoder, the decoder and the item anchors with **AdamNormGrad**: before the Adam
moment updates, every parameter tensor's gradient is divided by its own L2 norm.
The step size is therefore decoupled from the loss scale, which matters for PIA
because the alignment term and the reconstruction term have very different
magnitudes.

This is a re-implementation with the modern (non-deprecated) ``torch.optim``
API; the update rule is identical to the original.
"""
import math

import torch
from torch.optim import Optimizer


class AdamNormGrad(Optimizer):
    """Adam with per-tensor gradient normalisation.

    ``grad <- grad / (||grad||_2 + 1e-7)`` is applied before the first/second
    moment estimates, exactly as in the released PIAVAE code.
    """

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8,
                 weight_decay=0.0):
        if lr < 0.0:
            raise ValueError('Invalid learning rate: {}'.format(lr))
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super(AdamNormGrad, self).__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                grad = p.grad
                # ---- normalise the gradient of this parameter tensor
                grad = grad / (torch.norm(grad, 2) + 1.e-7)

                state = self.state[p]
                if len(state) == 0:
                    state['step'] = 0
                    state['exp_avg'] = torch.zeros_like(p)
                    state['exp_avg_sq'] = torch.zeros_like(p)

                exp_avg, exp_avg_sq = state['exp_avg'], state['exp_avg_sq']
                beta1, beta2 = group['betas']
                state['step'] += 1

                if group['weight_decay'] != 0:
                    grad = grad.add(p, alpha=group['weight_decay'])

                exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                denom = exp_avg_sq.sqrt().add_(group['eps'])

                bias_correction1 = 1 - beta1 ** state['step']
                bias_correction2 = 1 - beta2 ** state['step']
                step_size = group['lr'] * math.sqrt(bias_correction2) / bias_correction1
                p.addcdiv_(exp_avg, denom, value=-step_size)

        return loss
