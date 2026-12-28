# -*- coding: UTF-8 -*-
"""Shared utilities for the VAE-based collaborative filtering models of this
reproduction ("On the Mechanisms of Collaborative Learning in VAE Recommenders").

Two backbones are provided:
  * ``MultiVAE``  - the shallow MLP encoder/decoder of Liang et al. (WWW'18);
  * ``RecVAE``    - the residual swish encoder + composite prior of Shenbin et al.
Both support the *Personalized Item Alignment* (PIA) regularizer of the paper:

    L_A(x_h, x) = 1/|S_x| * sum_{i in S_x} E_{q(z|x_h)} || z - e_i ||_2^2

with learnable item anchors ``e_i`` in the latent space.

Three implementations of ``L_A`` are available (``--align_mode``), because the
paper's equation, the released code and the first version of this reproduction
disagree with each other:

  * ``paper``     - Eq. (9) literally: mean over the user's positive items of the
                    *sum* over latent dimensions (``paper_dim`` divides by
                    ``latent_dim`` instead - the v1 default, which shrinks the
                    term by a factor of ``latent_dim``);
  * ``release``   - an exact port of ``calc_distance`` from the released
                    implementation, which averages the full B x B distance matrix
                    instead of the paired diagonal;
  * ``paired``    - v1's "official" mode: one sampled item per user, paired with
                    that user's latent (alias: ``official``).

``--align_lambda`` is *not* transferable between the three modes; see
``docs`` in the report for the effective magnitudes.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def xavier_init(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        nn.init.zeros_(m.bias)


def swish(x):
    return x * torch.sigmoid(x)


class VAECFBase(object):
    @staticmethod
    def parse_vae_args(parser):
        parser.add_argument('--latent_dim', type=int, default=200,
                            help='Dimension of the latent variable z.')
        parser.add_argument('--hidden_dim', type=int, default=600,
                            help='Dimension of the encoder hidden layer.')
        parser.add_argument('--dropout_vae', type=float, default=0.5,
                            help='Probability of dropping an interaction (masking strength).')
        parser.add_argument('--beta_cap', type=float, default=0.3,
                            help='Upper bound of the beta-KL weight (MultiVAE anneals it).')
        parser.add_argument('--beta_warmup_epochs', type=int, default=10,
                            help='Epochs used to linearly anneal beta from 0 to beta_cap.')
        parser.add_argument('--align_lambda', type=float, default=0.0,
                            help='Strength of the PIA regularizer (0 = vanilla model).')
        parser.add_argument('--align_scale', type=float, default=2.0,
                            help='Multiplicative factor applied to lambda when the validation '
                                 'metric stalls (Algorithm 1 of the paper).')
        parser.add_argument('--align_patience', type=int, default=5,
                            help='Number of epochs without validation improvement before '
                                 'lambda is increased.')
        parser.add_argument('--align_mode', type=str, default='paper',
                            choices=['paper', 'release', 'paper_dim', 'paired', 'official',
                                     'shuffled', 'global', 'release_shuffled', 'release_xB'],
                            help='"paper": Eq.(9) literally (mean over the user positives, SUM over '
                                 'latent dims); "release": exact port of the released code '
                                 '(sampled B x B user-item incidence weighted mean); "paper_dim": v1 mode '
                                 '(Eq.(9) / latent_dim, lambda independent of d but much weaker); '
                                 '"paired"/"official": v1 sampled single-item pairing; '
                                 '"shuffled"/"global": equal-strength controls that destroy the '
                                 'user-item correspondence; "release_shuffled"/"release_xB": the '
                                 '2x2 attribution cells for the released functional.')
        parser.add_argument('--align_warmup_epoch', type=int, default=10,
                            help='Epochs during which the posterior is detached from the '
                                 'alignment term so that the anchors can move to the data.')
        return parser

    def _vae_init_common(self, args):
        self.latent_dim = args.latent_dim
        self.hidden_dim = args.hidden_dim
        self.dropout_vae = args.dropout_vae
        self.beta_cap = args.beta_cap
        self.beta_warmup_epochs = args.beta_warmup_epochs
        self.align_lambda = args.align_lambda
        self.align_scale = args.align_scale
        self.align_patience = args.align_patience
        self.align_mode = args.align_mode
        self.align_warmup_epoch = args.align_warmup_epoch

    def _define_anchors(self):
        """Learnable item anchors E = {e_i in R^d} (Section 3 of the paper)."""
        if self.align_lambda > 0:
            self.anchors = nn.Embedding(self.item_num, self.latent_dim)
            nn.init.normal_(self.anchors.weight, mean=0.0, std=1.0)
            if self.align_mode == 'global':
                # one single learnable point, no item structure at all
                self.global_anchor = nn.Parameter(torch.zeros(self.latent_dim))
            else:
                self.global_anchor = None
        else:
            self.anchors = None
            self.global_anchor = None

    def align_parameters(self):
        params = list(self.anchors.parameters()) if self.anchors is not None else []
        if self.global_anchor is not None:
            params = params + [self.global_anchor]
        return params

    @staticmethod
    def normalize(x):
        """L2-normalise every user vector, as in the official VAE-CF code."""
        return x / x.norm(dim=-1, keepdim=True).clamp(min=1e-8)

    @staticmethod
    def reparameterize(mu, logvar):
        return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)

    def kl_divergence(self, mu, logvar):
        """KL(q(z|x) || N(0, I)), averaged over the batch."""
        return 0.5 * (mu.pow(2) + logvar.exp() - 1.0 - logvar).sum(dim=-1).mean()

    def alignment_loss_paper(self, z, x, detach=False, dim_norm=False):
        """PIA exactly as written in Eq. (9) of the paper.

            L_A(x_h, x) = 1/|S_x| * sum_{i in S_x} E_{q(z|x_h)} || z - e_i ||_2^2

        The squared distance is summed over the latent dimensions (``dim_norm``
        divides by ``latent_dim`` instead, which is the v1 convention).
        """
        if detach:
            z = z.detach()
        e = self.anchors.weight
        z2 = (z * z).sum(dim=1, keepdim=True)            # [B, 1]
        e2 = (e * e).sum(dim=1)                          # [I]
        d2 = z2 - 2.0 * z @ e.t() + e2.unsqueeze(0)       # [B, I]
        n_pos = x.sum(dim=1).clamp(min=1.0)              # [B]
        loss = ((d2 * x).sum(dim=1) / n_pos).mean()
        return loss / self.latent_dim if dim_norm else loss

    def alignment_loss_paired(self, z, x, detach=False):
        """v1 "official" mode: one randomly sampled item per user, paired
        element-wise with that user's latent and weighted by the indicator.

        This is *not* what the released code does (see
        :meth:`alignment_loss_release`); it is kept so that the v1 results stay
        reproducible.
        """
        if detach:
            z = z.detach()
        pairs = torch.nonzero(x, as_tuple=False)
        unique_item = pairs[:, 1].unique()
        sample = torch.randint(0, len(unique_item), (x.shape[0],), device=x.device)
        personal = x[torch.arange(x.shape[0], device=x.device), unique_item[sample]]
        emb = self.anchors(unique_item[sample])
        d2 = ((z - emb) ** 2).sum(dim=-1) * personal
        return d2.mean()

    def alignment_loss_release(self, z, x, detach=False):
        """Exact port of ``calc_distance`` from the released PIAVAE code.

        The released implementation forms the *full* B x B matrix of squared
        distances between the user latents and the sampled item embeddings,
        weights entry (i, j) by whether user i has sampled item j, and
        averages over all ``B * B`` entries::

            L = mean_{i,j} || z_i - e_{s_j} ||^2 * x[i, s_j]

        The incidence matrix is B x B, NOT a length-B vector of column weights.
        Every row retains that user's item identities. Its expectation averages
        over items present anywhere in the batch, without per-user positive-count
        normalisation. This differs in weighting from Eq. (9), but does not erase
        personalisation. Historical reports claiming otherwise must be revised.
        """
        if detach:
            z = z.detach()
        pairs = torch.nonzero(x, as_tuple=False)
        if pairs.numel() == 0:                       # empty batch guard
            return z.new_zeros(())
        unique_item = pairs[:, 1].unique()
        sample = torch.randint(0, len(unique_item), (x.shape[0],), device=x.device)
        personal = x[:, unique_item[sample]]          # [B, B] user-item incidence
        emb = self.anchors(unique_item[sample])       # [B, d]
        z2 = (z * z).sum(dim=1, keepdim=True)
        e2 = (emb * emb).sum(dim=1)
        d2 = z2 - 2.0 * z @ emb.t() + e2.unsqueeze(0)  # [B, B]
        return (d2 * personal).mean()

    @staticmethod
    def _shuffle_perm(b, device):
        """A random permutation of ``b`` indices without fixed points (b > 1)."""
        if b <= 1:
            return torch.arange(b, device=device)
        order = torch.randperm(b, device=device)
        perm = torch.empty_like(order)
        perm[order] = torch.roll(order, 1)
        return perm

    def alignment_loss_release_shuffled(self, z, x, detach=False):
        """``release`` with the user-item correspondence destroyed.

        Identical functional form, sampling and magnitude as
        :meth:`alignment_loss_release`; the only change is that the column
        indicator of position ``j`` refers to a *randomly permuted* user, so the
        pair (z_j, e_{j}) no longer comes from the same user.  The 2x2 attribution
        cell "B x B form + foreign targets".
        """
        if detach:
            z = z.detach()
        pairs = torch.nonzero(x, as_tuple=False)
        if pairs.numel() == 0:
            return z.new_zeros(())
        unique_item = pairs[:, 1].unique()
        sample = torch.randint(0, len(unique_item), (x.shape[0],), device=x.device)
        perm = self._shuffle_perm(x.shape[0], x.device)
        personal = x[perm][:, unique_item[sample]]     # <- only change vs release
        emb = self.anchors(unique_item[sample])
        z2 = (z * z).sum(dim=1, keepdim=True)
        e2 = (emb * emb).sum(dim=1)
        d2 = z2 - 2.0 * z @ emb.t() + e2.unsqueeze(0)
        return (d2 * personal).mean()

    def alignment_loss_release_xB(self, z, x, detach=False):
        """``release`` multiplied by the batch size (1/B de-dilution control).

        The released loss averages over B*B entries, so the per-user gradient is
        ~1/B of a paired loss.  Scaling by B restores the magnitude (relative to
        the reconstruction term) without changing the functional form; if this
        alone recovers the residual of ``release`` over ``shuffled``, the residual
        is a magnitude effect rather than item alignment.
        """
        if detach:
            z = z.detach()
        pairs = torch.nonzero(x, as_tuple=False)
        if pairs.numel() == 0:
            return z.new_zeros(())
        unique_item = pairs[:, 1].unique()
        sample = torch.randint(0, len(unique_item), (x.shape[0],), device=x.device)
        personal = x[:, unique_item[sample]]
        emb = self.anchors(unique_item[sample])
        z2 = (z * z).sum(dim=1, keepdim=True)
        e2 = (emb * emb).sum(dim=1)
        d2 = z2 - 2.0 * z @ emb.t() + e2.unsqueeze(0)
        return (d2 * personal).mean() * float(x.shape[0])

    def alignment_loss_shuffled(self, z, x, detach=False):
        """Equal-strength control for the attribution of the PIA gain.

        Identical to ``paper_dim`` in form and magnitude, except that the target
        of user ``i`` is the anchor centroid of a *randomly permuted* user, so the
        user-item correspondence is destroyed while the distribution of targets is
        preserved. If this control gains as much as PIA, the gain is generic
        shrinkage, not item alignment.
        """
        if detach:
            z = z.detach()
        b = x.shape[0]
        x_t = x[self._shuffle_perm(b, x.device)]
        e = self.anchors.weight
        z2 = (z * z).sum(dim=1, keepdim=True)
        e2 = (e * e).sum(dim=1)
        d2 = z2 - 2.0 * z @ e.t() + e2.unsqueeze(0)
        n_pos = x_t.sum(dim=1).clamp(min=1.0)
        loss = ((d2 * x_t).sum(dim=1) / n_pos).mean()
        return loss / self.latent_dim

    def alignment_loss_global(self, z, x, detach=False):
        """Equal-strength control: pull every masked latent towards a single
        learnable point (no item structure). This is the pure "centroid
        shrinkage" regulariser with the same per-dimension normalisation."""
        if detach:
            z = z.detach()
        return ((z - self.global_anchor) ** 2).sum(dim=-1).mean() / self.latent_dim

    def pia(self, z, x, detach=False):
        mode = self.align_mode
        if mode == 'release':
            return self.alignment_loss_release(z, x, detach)
        if mode == 'release_shuffled':
            return self.alignment_loss_release_shuffled(z, x, detach)
        if mode == 'release_xB':
            return self.alignment_loss_release_xB(z, x, detach)
        if mode in ('paired', 'official'):
            return self.alignment_loss_paired(z, x, detach)
        if mode == 'shuffled':
            return self.alignment_loss_shuffled(z, x, detach)
        if mode == 'global':
            return self.alignment_loss_global(z, x, detach)
        if mode == 'paper_dim':
            return self.alignment_loss_paper(z, x, detach, dim_norm=True)
        return self.alignment_loss_paper(z, x, detach, dim_norm=False)

    def parameter_groups(self):
        raise NotImplementedError
