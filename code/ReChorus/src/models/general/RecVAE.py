# -*- coding: UTF-8 -*-
"""RecVAE - the second VAE-based CF backbone used in this reproduction.

Reference:
    "RecVAE: A New Variational Autoencoder for Top-N Recommendations with
    Implicit Feedback", Shenbin et al., WSDM'20.

We follow the implementation released with the paper under reproduction
(model_type='rec' in https://github.com/amazon-science/PIAVAE):
  * residual swish encoder with LayerNorm (5 layers);
  * composite prior  p(z) = 0.15 N(0, I) + 0.75 q_old(z|x) + 0.10 N(0, 10 I);
  * alternating optimisation (3 encoder steps, 1 decoder step per batch);
  * beta = 0.005.
``--align_lambda > 0`` adds PIA on top of it, which mirrors RecVAE+PIA of the
paper and shows that the regularizer is backbone-agnostic.
"""
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.BaseModel import GeneralModel
from models.general.VaeBase import VAECFBase, swish


def log_gaussian_pdf(x, mu, logvar):
    return -0.5 * (logvar + torch.log(torch.tensor(2.0 * torch.pi, device=x.device))
                   + (x - mu).pow(2) / logvar.exp())


class RecEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, latent_dim):
        super().__init__()
        eps = 1e-1
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim, eps=eps)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim, eps=eps)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.ln3 = nn.LayerNorm(hidden_dim, eps=eps)
        self.fc4 = nn.Linear(hidden_dim, hidden_dim)
        self.ln4 = nn.LayerNorm(hidden_dim, eps=eps)
        self.fc5 = nn.Linear(hidden_dim, hidden_dim)
        self.ln5 = nn.LayerNorm(hidden_dim, eps=eps)
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

    def forward(self, x):
        h1 = self.ln1(swish(self.fc1(x)))
        h2 = self.ln2(swish(self.fc2(h1) + h1))
        h3 = self.ln3(swish(self.fc3(h2) + h1 + h2))
        h4 = self.ln4(swish(self.fc4(h3) + h1 + h2 + h3))
        h5 = self.ln5(swish(self.fc5(h4) + h1 + h2 + h3 + h4))
        return self.fc_mu(h5), self.fc_logvar(h5)


class RecVAE(GeneralModel, VAECFBase):
    reader = 'BaseReader'
    runner = 'VAERunner'
    alternating = True
    encoder_steps = 3
    decoder_steps = 1
    extra_log_args = ['latent_dim', 'hidden_dim', 'dropout_vae', 'beta_cap', 'align_lambda',
                      'prior_type']

    @staticmethod
    def parse_model_args(parser):
        parser = VAECFBase.parse_vae_args(parser)
        parser.add_argument('--prior_type', type=str, default='composite',
                            choices=['composite', 'normal'])
        parser.add_argument('--rec_kl_norm', type=str, default='l1', choices=['l1', 'l2'],
                            help='Scaling of the composite-prior KL. "l1" = x.sum(dim=-1), '
                                 'which is what the released PIAVAE/RecVAE code does; "l2" = '
                                 'x.norm(dim=-1), the v1 behaviour that is sqrt(|S_x|) times '
                                 'weaker (kept only to reproduce the v1 tables).')
        return GeneralModel.parse_model_args(parser)

    def __init__(self, args, corpus):
        GeneralModel.__init__(self, args, corpus)
        self._vae_init_common(args)
        self.prior_type = args.prior_type
        self.rec_kl_norm = getattr(args, 'rec_kl_norm', 'l1')
        self._define_params()
        if self.prior_type == 'composite':
            self.encoder_old = copy.deepcopy(self.encoder)
            self.encoder_old.requires_grad_(False)
            self.register_buffer('mixture_log_weights',
                                 torch.log(torch.tensor([3.0 / 20, 3.0 / 4, 1.0 / 10])))
        self._define_anchors()

    def _define_params(self):
        self.encoder = RecEncoder(self.item_num, self.hidden_dim, self.latent_dim)
        self.decoder = nn.Linear(self.latent_dim, self.item_num)
        self.decoder.apply(lambda m: (nn.init.xavier_uniform_(m.weight),
                                      nn.init.zeros_(m.bias))
                           if isinstance(m, nn.Linear) else None)

    # ------------------------------------------------------------------ prior
    def update_prior(self):
        if self.prior_type == 'composite':
            self.encoder_old.load_state_dict(copy.deepcopy(self.encoder.state_dict()))

    def log_prior(self, x, z):
        if self.prior_type != 'composite':
            return log_gaussian_pdf(z, torch.zeros_like(z), torch.zeros_like(z))
        x_norm = self.normalize(x)
        mu_p, logvar_p = self.encoder_old(x_norm)
        zero = torch.zeros_like(z)
        standard = log_gaussian_pdf(z, zero, zero)
        posterior = log_gaussian_pdf(z, mu_p, logvar_p)
        uniform = log_gaussian_pdf(z, zero, torch.full_like(z, 10.0))
        stack = torch.stack([standard, posterior, uniform], dim=0)
        stack = stack + self.mixture_log_weights.unsqueeze(-1).unsqueeze(-1)
        return torch.logsumexp(stack, dim=0)

    # ------------------------------------------------------------------ forward
    def encode(self, x, dropout_p=0.0):
        h = self.normalize(x)
        h = F.dropout(h, p=dropout_p, training=self.training)
        return self.encoder(h)

    def forward(self, x, dropout_p=0.0, sample=True):
        mu, logvar = self.encode(x, dropout_p)
        z = self.reparameterize(mu, logvar) if sample else mu
        logits = self.decoder(z)
        return {'logits': logits, 'mu': mu, 'logvar': logvar, 'z': z}

    @torch.no_grad()
    def inference(self, x):
        mu, _ = self.encode(x, 0.0)
        return self.decoder(mu)

    def loss_terms(self, x, out, detach_align=False):
        logits, z, mu, logvar = out['logits'], out['z'], out['mu'], out['logvar']
        rec = -(x * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
        log_q = log_gaussian_pdf(z, mu, logvar).sum(dim=-1)
        log_p = self.log_prior(x, z).sum(dim=-1)
        if self.prior_type == 'composite':
            # The released code scales the composite-prior KL by x.sum(dim=-1), i.e.
            # the NUMBER of interactions of the user.  v1 of this reproduction used
            # x.norm(dim=-1) = sqrt(|S_x|), which is sqrt(|S_x|) (~8.7x on ML-1M)
            # weaker and leaves RecVAE under-regularised.
            if self.rec_kl_norm == 'l1':
                weight = x.sum(dim=-1)
            else:
                weight = x.norm(dim=-1)
            kl = ((log_q - log_p) * weight).mean()
        else:
            kl = (log_q - log_p).mean()
        align = self.pia(z, x, detach=detach_align) if self.align_lambda > 0 else x.new_zeros(())
        return rec, kl, align

    def parameter_groups(self):
        groups = {
            'encoder': list(self.encoder.parameters()),
            'decoder': list(self.decoder.parameters()),
        }
        if self.anchors is not None:
            groups['anchors'] = self.align_parameters()
        return groups

    class Dataset(GeneralModel.Dataset):
        def _get_feed_dict(self, index):
            return {'user_id': self.data['user_id'][index]}

        def prepare(self):
            pass
