"""
Train Hybrid VAE on audio + lyrics features
"""
import torch
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
import sys
import io
from pathlib import Path
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.cnn_vae_hybrid import HybridVAE

# Load hybrid features
print("Loading hybrid features...")
hybrid_features = np.load("results/latents/hybrid_features.npy")
print(f"Hybrid features shape: {hybrid_features.shape}")

# Convert to tensor
X = torch.tensor(hybrid_features, dtype=torch.float32)

# DataLoader
batch_size = 64
dataset = TensorDataset(X)
loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

# Model configuration
input_dim = X.shape[1]
latent_dim = 32
max_beta = 0.2
warmup_epochs = 30

model = HybridVAE(input_dim=input_dim, latent_dim=latent_dim)
optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)

# Loss function
def vae_loss(recon_x, x, mu, logvar, beta):
    recon_loss = torch.mean((recon_x - x) ** 2)
    kl_loss = -0.5 * torch.mean(1 + logvar - mu**2 - logvar.exp())
    return recon_loss + beta * kl_loss

# Training loop
epochs = 100
print(f"\nTraining Hybrid VAE ({input_dim}D -> {latent_dim}D)...")
print(f"Batch size: {batch_size}, Beta(max): {max_beta}, Warmup: {warmup_epochs} epochs, Epochs: {epochs}\n")

best_loss = float('inf')  
patience_counter = 0     

for epoch in range(epochs):
    total_loss = 0
    
    # Compute annealed beta for this epoch
    current_beta = max_beta * min(1.0, (epoch + 1) / warmup_epochs)

    for (batch,) in loader:
        optimizer.zero_grad()
        
        recon, mu, logvar, z = model(batch)
        loss = vae_loss(recon, batch, mu, logvar, beta=current_beta)
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # ADD THIS
        optimizer.step()
        
        total_loss += loss.item()
    
    avg_loss = total_loss / len(loader)
    
    # EARLY STOPPING BLOCK
    if avg_loss < best_loss:
        best_loss = avg_loss
        patience_counter = 0
    else:
        patience_counter += 1
    
    if patience_counter >= 15:
        print(f"Early stopping at epoch {epoch + 1}")
        break
    
    if (epoch + 1) % 10 == 0 or epoch == 0:
        print(f"Epoch {epoch+1:02d}/{epochs} | Loss = {avg_loss:.6f} | beta={current_beta:.3f}")

print("Training finished.")

# Extract latent representations
print("\nExtracting latent representations...")
model.eval()
with torch.no_grad():
    _, mu, _, _ = model(X)

latent_hybrid = mu.numpy()
np.save("results/latent_hybrid.npy", latent_hybrid)

# save row-normalized latents for clustering stability
row_norm = np.linalg.norm(latent_hybrid, axis=1, keepdims=True) + 1e-8
latent_hybrid_norm = latent_hybrid / row_norm
np.save("results/latent_hybrid_norm.npy", latent_hybrid_norm)

print(f"Saved latent representations: {latent_hybrid.shape}")
print(f"Saved normalized latents: {latent_hybrid_norm.shape}")

# Diagnostic
print(f"\n=== Latent Space Analysis ===")
print(f"Latent dimension: {latent_dim}")
print(f"Mean magnitude: {mu.norm(dim=1).mean():.4f}")
print(f"Std of means: {mu.std(dim=0).mean():.4f}")
