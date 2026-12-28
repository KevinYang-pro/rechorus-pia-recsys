# -*- coding: UTF-8 -*-
"""MultiVAE - the VAE-based collaborative filtering backbone of this reproduction.

Reference:
    "Variational Autoencoders for Collaborative Filtering"
    Liang, Krishnan, Hoffman, Jebara, WWW'18.

The architecture, masking scheme and (annealed) beta-KL objective follow the
official implementation of the paper under reproduction
(https://github.com/amazon-science/PIAVAE): input L2-normalisation, dropout on
the input vector (binary masking), a single 600-unit ReLU hidden layer, a
200-dimensional Gaussian posterior, a linear decoder and the multinomial
log-likelihood.  ``--align_lambda > 0`` turns on Personalized Item Alignment.

``--posterior iaf`` adds the two Inverse-Autoregressive-Flow layers of the paper
(Section D.2, Eq. 11-13): the diagonal Gaussian q(z0|x) is pushed through two
masked-autoregressive affine transforms and the KL is computed in the
transformed space Z_T.  The official code switches to this posterior whenever
PIA is enabled, which is why the paper's "MultiVAE+PIA" row is not the plain
shallow model.

CMD example:
    python main.py --model_name MultiVAE --dataset MovieLens_1M --path ../data/
        --latent_dim 200 --hidden_dim 600 --dropout_vae 0.5 --beta_cap 0.3
        --align_lambda 8 --posterior iaf --batch_size 500 --lr 1e-3 --epoch 150
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.BaseModel import GeneralModel
from models.general.VaeBase import VAECFBase, xavier_init

LOG2PI = float(np.log(2.0 * np.pi))


class MADE(nn.Module):
    """Masked autoencoder producing (scale, shift) with an autoregressive order.

    Output i may only depend on inputs j < i, which is what makes the affine
    transform  z' = z * exp(s) + t  triangular (invertible, unit Jacobian
    structure with log-det = sum(s)).
    """

    def __init__(self, dim, hidden_mult=2):
        super().__init__()
        self.dim = dim
        self.hidden = dim * hidden_mult
        self.m_in = torch.arange(dim)
        self.m_h = torch.arange(self.hidden) // hidden_mult
        self.m_out = torch.arange(2 * dim) % dim
        self.register_buffer('mask1', (self.m_h[:, None] >= self.m_in[None, :]).float())
        self.register_buffer('mask2', (self.m_out[:, None] > self.m_h[None, :]).float())
        self.l1 = nn.Linear(dim, self.hidden)
        self.l2 = nn.Linear(self.hidden, 2 * dim)
        nn.init.xavier_uniform_(self.l1.weight)
        nn.init.zeros_(self.l1.bias)
        # start as the identity transform
        nn.init.zeros_(self.l2.weight)
        nn.init.zeros_(self.l2.bias)

    def forward(self, x):
        h = F.relu(F.linear(x, self.l1.weight * self.mask1, self.l1.bias))
        out = F.linear(h, self.l2.weight * self.mask2, self.l2.bias)
        s, t = out.chunk(2, dim=-1)
        return s.clamp(-5.0, 5.0), t


class IAFLayer(nn.Module):
    """One IAF step with a fixed coordinate permutation (as in pyro's
    ``affine_autoregressive`` used by the official code)."""

    def __init__(self, dim, perm):
        super().__init__()
        self.register_buffer('perm', perm)
        self.register_buffer('inv_perm', torch.argsort(perm))
        self.made = MADE(dim)

    def forward(self, z):
        zp = z[:, self.perm]
        s, t = self.made(zp)
        zp = zp * torch.exp(s) + t
        return zp[:, self.inv_perm], s.sum(dim=-1)


class IAF(nn.Module):
    def __init__(self, dim, n_layers=2):
        super().__init__()
        perms = [torch.randperm(dim) for _ in range(n_layers)]
        self.layers = nn.ModuleList([IAFLayer(dim, p) for p in perms])

    def forward(self, z):
        logdet = z.new_zeros(z.shape[0])
        for layer in self.layers:
            z, ld = layer(z)
            logdet = logdet + ld
        return z, logdet


class PyroIAF(nn.Module):
    """Author's affine_autoregressive / Reverse / affine_autoregressive stack."""

    def __init__(self, dim, n_layers=2):
        super().__init__()
        from pyro.distributions.transforms import affine_autoregressive
        self.layers = nn.ModuleList([affine_autoregressive(dim) for _ in range(n_layers)])

    def forward(self, z):
        logdet = z.new_zeros(z.shape[0])
        for i, layer in enumerate(self.layers):
            before = z
            z = layer(z)
            logdet = logdet + layer.log_abs_det_jacobian(before, z)
            if i + 1 < len(self.layers):
                z = z.flip(-1)
        return z, logdet


class MultiVAE(GeneralModel, VAECFBase):
    reader = 'BaseReader'
    runner = 'VAERunner'
    alternating = False
    extra_log_args = ['latent_dim', 'hidden_dim', 'dropout_vae', 'beta_cap', 'align_lambda',
                      'posterior']

    @staticmethod
    def parse_model_args(parser):
        parser = VAECFBase.parse_vae_args(parser)
        parser.add_argument('--posterior', type=str, default='vae', choices=['vae', 'iaf'],
                            help='"vae": diagonal Gaussian posterior; "iaf": two IAF layers '
                                 '(the posterior used by the paper when PIA is enabled).')
        parser.add_argument('--n_flows', type=int, default=2, help='Number of IAF layers.')
        parser.add_argument('--flow_impl', choices=['legacy', 'pyro'], default='legacy',
                            help='pyro reproduces the released transformation architecture.')
        return GeneralModel.parse_model_args(parser)

    def __init__(self, args, corpus):
        GeneralModel.__init__(self, args, corpus)
        self._vae_init_common(args)
        self.posterior = getattr(args, 'posterior', 'vae')
        self.n_flows = getattr(args, 'n_flows', 2)
        self.flow_impl = getattr(args, 'flow_impl', 'legacy')
        self._define_params()

    def _define_params(self):
        self.encoder = nn.Linear(self.item_num, self.hidden_dim)
        self.fc_mu = nn.Linear(self.hidden_dim, self.latent_dim)
        self.fc_logvar = nn.Linear(self.hidden_dim, self.latent_dim)
        self.decoder = nn.Linear(self.latent_dim, self.item_num)
        self.encoder.apply(xavier_init)
        self.decoder.apply(xavier_init)
        flow_cls = PyroIAF if self.flow_impl == 'pyro' else IAF
        self.flows = flow_cls(self.latent_dim, self.n_flows) if self.posterior == 'iaf' else None
        self._define_anchors()

    # ------------------------------------------------------------------ forward
    def encode(self, x, dropout_p=0.0):
        h = self.normalize(x)
        h = F.dropout(h, p=dropout_p, training=self.training)
        h = F.relu(self.encoder(h))
        return self.fc_mu(h), self.fc_logvar(h)

    def forward(self, x, dropout_p=0.0, sample=True):
        mu, logvar = self.encode(x, dropout_p)
        if sample:
            eps = torch.randn_like(mu)
            z0 = mu + eps * torch.exp(0.5 * logvar)
        else:
            eps = torch.zeros_like(mu)
            z0 = mu
        log_q = None
        if self.flows is not None:
            z, logdet = self.flows(z0)
            log_q0 = -0.5 * (logvar + LOG2PI + eps.pow(2)).sum(dim=-1)
            log_q = log_q0 - logdet
        else:
            z = z0
        logits = self.decoder(z)
        return {'logits': logits, 'mu': mu, 'logvar': logvar, 'z': z, 'log_q': log_q}

    @torch.no_grad()
    def inference(self, x):
        mu, _ = self.encode(x, 0.0)
        z = mu
        if self.flows is not None:
            z, _ = self.flows(mu)
        return self.decoder(z)

    # --------------------------------------------------------------- objective
    def loss_terms(self, x, out, detach_align=False):
        logits, z, mu, logvar = out['logits'], out['z'], out['mu'], out['logvar']
        rec = -(x * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
        if self.flows is not None:
            log_p = -0.5 * (z.pow(2) + LOG2PI).sum(dim=-1)
            kl = (out['log_q'] - log_p).mean()
        else:
            kl = self.kl_divergence(mu, logvar)
        align = self.pia(z, x, detach=detach_align) if self.align_lambda > 0 else x.new_zeros(())
        return rec, kl, align

    def parameter_groups(self):
        groups = {
            'encoder': list(self.encoder.parameters()) + list(self.fc_mu.parameters())
                       + list(self.fc_logvar.parameters()),
            'decoder': list(self.decoder.parameters()),
        }
        if self.flows is not None:
            groups['encoder'] += list(self.flows.parameters())
        if self.anchors is not None:
            groups['anchors'] = self.align_parameters()
        return groups

    class Dataset(GeneralModel.Dataset):
        """The VAE runner consumes the interaction matrix directly; the framework
        datasets are only used to carry the corpus / phase information."""

        def _get_feed_dict(self, index):
            return {'user_id': self.data['user_id'][index]}

        def prepare(self):
            pass
