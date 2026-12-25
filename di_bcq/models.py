"""Networks: behavior VAE, perturbation network and Q-networks."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import LATENT_DIM, N_ACTIONS, STATE_DIM


def mlp(n_in, hidden, n_out, dropout=0.0):
    layers, prev = [], n_in
    for h in hidden:
        layers += [nn.Linear(prev, h), nn.ReLU()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        prev = h
    layers.append(nn.Linear(prev, n_out))
    return nn.Sequential(*layers)


def q_network(cfg, n_out=N_ACTIONS):
    """Maps the 50-dimensional state to one value per action."""
    return mlp(STATE_DIM, cfg.q_hidden, n_out, cfg.dropout)


class BehaviorVAE(nn.Module):
    """Conditional VAE over discrete actions."""

    def __init__(self, cfg):
        super().__init__()
        self.encoder = mlp(STATE_DIM + N_ACTIONS, cfg.encoder_hidden, 2 * LATENT_DIM)
        self.decoder = mlp(STATE_DIM + LATENT_DIM, cfg.decoder_hidden, N_ACTIONS)

    def logits(self, state, z):
        return self.decoder(torch.cat([state, z], dim=-1))

    def loss(self, state, action, beta):
        """Reconstruction loss plus beta times the KL divergence to the prior."""
        onehot = F.one_hot(action, N_ACTIONS).float()
        h = self.encoder(torch.cat([state, onehot], dim=-1))
        mu, logvar = h[:, :LATENT_DIM], h[:, LATENT_DIM:].clamp(-8.0, 8.0)
        z = mu + torch.exp(0.5 * logvar) * torch.randn(mu.shape, device=mu.device)
        kl = -0.5 * (1.0 + logvar - mu * mu - torch.exp(logvar)).sum(dim=-1).mean()
        return F.cross_entropy(self.logits(state, z), action) + beta * kl


class Perturbation(nn.Module):
    """Bounded logit adjustment, delta = phi * tanh(xi(s, one-hot(a)))."""

    def __init__(self, cfg):
        super().__init__()
        self.net = mlp(STATE_DIM + N_ACTIONS, cfg.perturb_hidden, N_ACTIONS)
        self.phi = cfg.phi

    def forward(self, state, onehot):
        return self.phi * torch.tanh(self.net(torch.cat([state, onehot], dim=-1)))
