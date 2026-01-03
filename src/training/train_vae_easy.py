import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import numpy as np

from utils.dataset import load_audio_dataset
from models.vae import VAE

# Load dataset
print("Loading dataset...")
X, _ = load_audio_dataset()   # shape: (3354, 6000)
print("Original shape:", X.shape)

# Normalize features (CRITICAL)
X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)

X = torch.tensor(X, dtype=torch.float32)

# Initialize VAE
input_dim = X.shape[1]
latent_dim = 16

model = VAE(input_dim=input_dim, latent_dim=latent_dim)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

# VAE loss (β-VAE style)
def vae_loss(recon_x, x, mu, logvar, beta=0.001):
    recon_loss = torch.mean((recon_x - x) ** 2)
    kl_loss = -0.5 * torch.mean(1 + logvar - mu**2 - logvar.exp())
    return recon_loss + beta * kl_loss

# Training loop
epochs = 20
print("Starting training...")

for epoch in range(epochs):
    optimizer.zero_grad()

    recon, mu, logvar = model(X)
    loss = vae_loss(recon, X, mu, logvar)

    loss.backward()
    optimizer.step()

    print(f"Epoch {epoch + 1:02d}/{epochs} | Loss = {loss.item():.6f}")

print("Training finished.")

Z = mu.detach().numpy()
np.save("results/latent_easy.npy", Z)

print("Latent representations saved to results/latent_easy.npy")
