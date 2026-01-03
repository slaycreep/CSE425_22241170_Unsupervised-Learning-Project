import numpy as np
from dataset import load_audio_dataset
from clustering import kmeans_latent, pca_kmeans
from evaluation import evaluate_clustering

# Load data
from dataset import load_or_extract_features
X = load_or_extract_features()
Z = np.load("results/latent_easy.npy")

# PCA baseline
X_pca, labels_pca = pca_kmeans(X)
pca_metrics = evaluate_clustering(X_pca, labels_pca)

# VAE latent clustering
labels_vae = kmeans_latent(Z)
vae_metrics = evaluate_clustering(Z, labels_vae)

print("\n=== PCA + KMeans ===")
for k, v in pca_metrics.items():
    print(f"{k}: {v:.4f}")

print("\n=== VAE Latent + KMeans ===")
for k, v in vae_metrics.items():
    print(f"{k}: {v:.4f}")
