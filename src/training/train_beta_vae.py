"""
Train Beta-VAE on multi-modal features (Audio + Lyrics + Genre)
"""
import argparse
import torch
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.beta_vae import BetaVAE, BetaVAELoss
import matplotlib.pyplot as plt

# Load multi-modal features
print("="*60)
print("TRAINING BETA-VAE ON MULTI-MODAL FEATURES")
print("="*60 + "\n")

parser = argparse.ArgumentParser(description="Train Beta-VAE on multi-modal features")
parser.add_argument("--latent_dim", type=int, default=32, help="Latent dimension")
parser.add_argument("--max_beta", type=float, default=2.0, help="Max beta for KL annealing")
parser.add_argument("--warmup_epochs", type=int, default=30, help="Epochs to reach max beta")
parser.add_argument("--epochs", type=int, default=100, help="Training epochs")
parser.add_argument("--batch_size", type=int, default=64, help="Batch size")
parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
args = parser.parse_args([]) if hasattr(sys, 'ps1') else parser.parse_args()

print("Loading multi-modal features (Audio + Lyrics + Genre)...")
multimodal_features = np.load("results/latents/multimodal_features.npy")
print(f"Multi-modal features shape: {multimodal_features.shape}")
print(f"  - 412D: 100D audio + 300D lyrics + 12D genre\n")

# Convert to tensor
X = torch.tensor(multimodal_features, dtype=torch.float32)

# DataLoader
batch_size = args.batch_size
dataset = TensorDataset(X)
loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

# Model configuration
input_dim = X.shape[1]
latent_dim = args.latent_dim
beta = args.max_beta  # HIGHER beta for disentanglement

print(f"Model Configuration:")
print(f"  Input dimension: {input_dim}D")
print(f"  Latent dimension: {latent_dim}D")
print(f"  Beta (KL weight): {beta}")
print(f"  Batch size: {batch_size}\n")

model = BetaVAE(input_dim=input_dim, latent_dim=latent_dim, hidden_dim=256)
optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
criterion = BetaVAELoss(beta=beta, reconstruction_loss='mse')

# Training loop
epochs = args.epochs
# KL annealing setup
max_beta = beta
warmup_epochs = args.warmup_epochs
print(f"Training for {epochs} epochs...\n")

loss_history = {'total': [], 'recon': [], 'kl': []}

for epoch in range(epochs):
    total_loss = 0
    total_recon_loss = 0
    total_kl_loss = 0
    current_beta = max_beta * min(1.0, (epoch + 1) / warmup_epochs)
    criterion.set_beta(current_beta)
    
    for (batch,) in loader:
        optimizer.zero_grad()
        
        recon, mu, logvar, z = model(batch)
        loss, recon_loss, kl_loss = criterion(recon, batch, mu, logvar)
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += loss.item()
        total_recon_loss += recon_loss.item()
        total_kl_loss += kl_loss.item()
    
    avg_loss = total_loss / len(loader)
    avg_recon = total_recon_loss / len(loader)
    avg_kl = total_kl_loss / len(loader)
    
    loss_history['total'].append(avg_loss)
    loss_history['recon'].append(avg_recon)
    loss_history['kl'].append(avg_kl)
    
    if (epoch + 1) % 20 == 0 or epoch == 0:
        print(f"Epoch {epoch+1:03d}/{epochs} | "
              f"Loss: {avg_loss:.6f} | "
              f"Recon: {avg_recon:.6f} | "
              f"KL: {avg_kl:.6f} | beta={current_beta:.3f}")

print("\n[OK] Training finished.")

# Extract latent representations
print("\nExtracting latent representations...")
model.eval()
with torch.no_grad():
    _, mu, _, _ = model(X)

latent_multimodal = mu.numpy()
np.save("results/latent_multimodal.npy", latent_multimodal)
print(f"Saved latent_multimodal.npy: {latent_multimodal.shape}")

row_norm = np.linalg.norm(latent_multimodal, axis=1, keepdims=True) + 1e-8
latent_multimodal_norm = latent_multimodal / row_norm
np.save("results/latent_multimodal_norm.npy", latent_multimodal_norm)
print(f"Saved latent_multimodal_norm.npy: {latent_multimodal_norm.shape}")

# Save loss history
import json
loss_history_json = {
    'total': [float(x) for x in loss_history['total']],
    'recon': [float(x) for x in loss_history['recon']],
    'kl': [float(x) for x in loss_history['kl']]
}
with open("results/beta_vae_loss_history.json", 'w') as f:
    json.dump(loss_history_json, f, indent=2)
print(f"Saved beta_vae_loss_history.json")

# Diagnostic
print(f"\n=== Latent Space Analysis ===")
print(f"Latent dimension: {latent_dim}")
print(f"Mean magnitude: {mu.norm(dim=1).mean():.4f}")
print(f"Std of means: {mu.std(dim=0).mean():.4f}")
print(f"Mean of each dimension: {mu.mean(dim=0).abs().mean():.4f}")

# Check disentanglement (correlation between dimensions)
Z_np = latent_multimodal
correlation_matrix = np.corrcoef(Z_np.T)
print(f"Mean absolute correlation: {np.abs(correlation_matrix[np.triu_indices_from(correlation_matrix, k=1)]).mean():.4f}")
print(f"  (Lower = more disentangled)")

print(f"\n{'='*60}")
print("BETA-VAE TRAINING COMPLETE")
print(f"{'='*60}")

print("\nSaving reconstruction examples...")
fig_dir = Path("results/figures")
fig_dir.mkdir(parents=True, exist_ok=True)

num_examples = 3
indices = np.arange(min(num_examples, X.shape[0]))
with torch.no_grad():
    recon, _, _, _ = model(X[indices])
orig_np = X[indices].numpy()
recon_np = recon.numpy()

for i, idx in enumerate(indices):
    plt.figure(figsize=(10, 3))
    plt.plot(orig_np[i], label="Original", linewidth=1.0)
    plt.plot(recon_np[i], label="Reconstruction", linewidth=1.0)
    plt.title(f"Beta-VAE Reconstruction Example #{i}")
    plt.xlabel("Feature Index")
    plt.ylabel("Value")
    plt.legend(loc="best", fontsize=8)
    plt.tight_layout()
    out_path = fig_dir / f"betavae_recon_{i}.png"
    plt.savefig(out_path, dpi=200)
    plt.close()
print("Saved reconstruction examples to results/figures.")
