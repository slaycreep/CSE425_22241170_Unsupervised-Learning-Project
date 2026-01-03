"""
Beta-VAE for disentangled latent representations
"""
import torch
import torch.nn as nn

class BetaVAE(nn.Module):
    def __init__(self, input_dim, latent_dim=32, hidden_dim=256):
        super().__init__()
        
        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.ReLU()
        )
        
        # Latent space
        self.mu = nn.Linear(hidden_dim // 4, latent_dim)
        self.logvar = nn.Linear(hidden_dim // 4, latent_dim)
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim // 4),
            nn.ReLU(),
            nn.Linear(hidden_dim // 4, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim)
        )
        
        self.latent_dim = latent_dim
        self.input_dim = input_dim
    
    def encode(self, x):
        h = self.encoder(x)
        mu = self.mu(h)
        logvar = self.logvar(h)
        return mu, logvar
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + eps * std
        return z
    
    def decode(self, z):
        return self.decoder(z)
    
    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar, z

class BetaVAELoss(nn.Module):
    def __init__(self, beta=1.0, reconstruction_loss='mse'):
        super().__init__()
        self.beta = beta
        self.reconstruction_loss = reconstruction_loss
    
    def forward(self, recon_x, x, mu, logvar):
        # Reconstruction loss
        if self.reconstruction_loss == 'mse':
            recon_loss = torch.mean((recon_x - x) ** 2)
        elif self.reconstruction_loss == 'bce':
            recon_loss = torch.nn.functional.binary_cross_entropy(recon_x, x, reduction='mean')
        else:
            raise ValueError(f"Unknown reconstruction loss: {self.reconstruction_loss}")
        
        # KL divergence loss
        # KL(N(mu, logvar) || N(0, 1)) = -0.5 * sum(1 + logvar - mu^2 - exp(logvar))
        kl_loss = -0.5 * torch.mean(1 + logvar - mu**2 - logvar.exp())
        
        # Total loss with beta weighting
        total_loss = recon_loss + self.beta * kl_loss
        
        return total_loss, recon_loss, kl_loss
    
    def set_beta(self, beta):
        self.beta = beta

class FactorVAE(BetaVAE):
    def __init__(self, input_dim, latent_dim=32, hidden_dim=256, gamma=1.0):
        super().__init__(input_dim, latent_dim, hidden_dim)
        self.gamma = gamma
    
    def forward_with_tc(self, x, batch_size_sample=32):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        
        # Compute Total Correlation (simplified)
        # TC encourages independence of latent dimensions
        z_permuted = z[torch.randperm(z.shape[0])]
        log_q_z = self._estimate_log_q_z(z)
        log_q_z_permuted = self._estimate_log_q_z(z_permuted)
        tc = log_q_z - log_q_z_permuted
        
        return recon, mu, logvar, z, tc
    
    def _estimate_log_q_z(self, z):
        log_q_z = torch.logsumexp(
            -0.5 * torch.sum((z.unsqueeze(0) - z.unsqueeze(1)) ** 2, dim=2),
            dim=1
        ) - np.log(z.shape[0])
        return log_q_z.mean()

import numpy as np
