"""
Baseline models for comparison: Autoencoder and Spectral Clustering
"""
import sys
sys.path.insert(0, '..')

import torch
import torch.nn as nn
import numpy as np
from sklearn.cluster import SpectralClustering
from sklearn.preprocessing import StandardScaler

class SimpleAutoencoder(nn.Module):
    def __init__(self, input_dim, latent_dim=32, hidden_dim=256):
        super().__init__()
        
        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, latent_dim)
        )
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
            nn.Sigmoid()
        )
    
    def encode(self, x):
        return self.encoder(x)
    
    def decode(self, z):
        return self.decoder(z)
    
    def forward(self, x):
        z = self.encode(x)
        recon = self.decode(z)
        return recon, z

def train_autoencoder(X, latent_dim=32, epochs=100, batch_size=64, lr=1e-3):
    print("="*60)
    print("TRAINING AUTOENCODER BASELINE")
    print("="*60 + "\n")
    
    X_tensor = torch.tensor(X, dtype=torch.float32)
    
    from torch.utils.data import DataLoader, TensorDataset
    dataset = TensorDataset(X_tensor)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    input_dim = X.shape[1]
    model = SimpleAutoencoder(input_dim=input_dim, latent_dim=latent_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    
    print(f"Input dimension: {input_dim}D -> {latent_dim}D latent\n")
    
    for epoch in range(epochs):
        total_loss = 0
        for (batch,) in loader:
            optimizer.zero_grad()
            recon, _ = model(batch)
            loss = criterion(recon, batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        if (epoch + 1) % 20 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:03d}/{epochs} | Loss: {total_loss/len(loader):.6f}")
    
    # Extract latent representations
    model.eval()
    with torch.no_grad():
        _, latent = model(X_tensor)
    
    latent_np = latent.numpy()
    
    print(f"\nAutoencoder training complete")
    print(f"Latent representation shape: {latent_np.shape}\n")
    
    return latent_np

def spectral_clustering_baseline(X, n_clusters=3, n_neighbors=10):
    print("="*60)
    print("SPECTRAL CLUSTERING BASELINE")
    print("="*60 + "\n")
    
    print(f"Input dimension: {X.shape[1]}D")
    print(f"N clusters: {n_clusters}")
    print(f"N neighbors: {n_neighbors}\n")
    
    # Spectral clustering
    clusterer = SpectralClustering(
        n_clusters=n_clusters,
        affinity='nearest_neighbors',
        n_neighbors=n_neighbors,
        random_state=42,
        n_init=10
    )
    labels = clusterer.fit_predict(X)
    
    print(f"Spectral clustering complete")
    print(f"Cluster assignment shape: {labels.shape}\n")
    
    return labels

def pca_baseline(X, n_components=32):
    from sklearn.decomposition import PCA
    
    print("="*60)
    print("PCA BASELINE")
    print("="*60 + "\n")
    
    pca = PCA(n_components=n_components)
    X_reduced = pca.fit_transform(X)
    
    print(f"Original dimension: {X.shape[1]}D")
    print(f"Reduced dimension: {X_reduced.shape[1]}D")
    print(f"Explained variance: {pca.explained_variance_ratio_.sum():.4f}\n")
    
    return X_reduced

if __name__ == "__main__":
    print("Baseline Models Module")
    print("- Simple Autoencoder")
    print("- Spectral Clustering")
    print("- PCA Baseline")
