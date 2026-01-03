"""
Hard Task Evaluation: Comprehensive comparison of all methods
Beta-VAE + Multi-modal vs Baselines
"""
import numpy as np
import json
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation.advanced_evaluation import evaluate_clustering_hard_task, print_metrics
from evaluation.baselines import train_autoencoder, spectral_clustering_baseline, pca_baseline
from pathlib import Path
from utils.clustering import kmeans_latent

print("="*70)
print("HARD TASK EVALUATION: COMPREHENSIVE CLUSTERING COMPARISON")
print("="*70 + "\n")

# Load multi-modal features and latent representations
print("Loading features and representations...\n")

multimodal_features = np.load("results/latents/multimodal_features.npy")
# Prefer normalized latents if available
try:
    latent_multimodal = np.load("results/latents/latent_multimodal_norm.npy")
except FileNotFoundError:
    latent_multimodal = np.load("results/latents/latent_multimodal.npy")  # Beta-VAE
latent_cnn = np.load("results/latents/latent_cnn.npy")  # CNN-VAE baseline
audio_normalized = np.load("results/latents/audio_normalized.npy")  # Audio only

# Optionally load genre labels for label-based metrics
import json
# Use real genre labels if available
try:
    genre_onehot = np.load("results/latents/genre_normalized.npy")
    genre_labels = genre_onehot.argmax(axis=1)
    # Align label length to data used
    n = len(multimodal_features)
    genre_labels = genre_labels[:n]
except Exception:
    # Fallback to placeholder if missing
    genre_labels = np.array([0] * len(multimodal_features))

print("Loaded all features and representations\n")

# Store results for comparison
all_results = {}

# 1. BETA-VAE (Multi-modal: Audio + Lyrics + Genre)
print("\n" + "="*70)
print("METHOD 1: BETA-VAE (Multi-modal: Audio + Lyrics + Genre)")
print("="*70)

scaler_b = StandardScaler()
latent_multimodal_std = scaler_b.fit_transform(latent_multimodal)
labels_betavae_km = kmeans_latent(latent_multimodal_std, n_clusters=3)
metrics_betavae = evaluate_clustering_hard_task(latent_multimodal_std, labels_betavae_km, genre_labels)
all_results['Beta-VAE K-Means'] = metrics_betavae
print_metrics("Beta-VAE + K-Means", metrics_betavae)

# 2. CNN-VAE (Audio only - from Medium task)
print("\n" + "="*70)
print("METHOD 2: CNN-VAE (Audio baseline)")
print("="*70)

scaler_c = StandardScaler()
latent_cnn_std = scaler_c.fit_transform(latent_cnn)
labels_cnn_km = kmeans_latent(latent_cnn_std, n_clusters=3)
metrics_cnn = evaluate_clustering_hard_task(latent_cnn_std, labels_cnn_km, genre_labels)
all_results['CNN-VAE K-Means'] = metrics_cnn
print_metrics("CNN-VAE + K-Means", metrics_cnn)

# 3. AUTOENCODER BASELINE
print("\n" + "="*70)
print("METHOD 3: AUTOENCODER BASELINE")
print("="*70)

ae_path = Path("results/latent_autoencoder.npy")
if ae_path.exists():
    latent_ae = np.load(ae_path)
else:
    latent_ae = train_autoencoder(multimodal_features, latent_dim=32, epochs=50)
    np.save(ae_path, latent_ae)
scaler_ae = StandardScaler()
latent_ae_std = scaler_ae.fit_transform(latent_ae)
labels_ae_km = kmeans_latent(latent_ae_std, n_clusters=3)
metrics_ae = evaluate_clustering_hard_task(latent_ae_std, labels_ae_km, genre_labels)
all_results['Autoencoder K-Means'] = metrics_ae
print_metrics("Autoencoder + K-Means", metrics_ae)

# 4. SPECTRAL CLUSTERING BASELINE
print("\n" + "="*70)
print("METHOD 4: SPECTRAL CLUSTERING BASELINE")
print("="*70)

labels_spectral = spectral_clustering_baseline(multimodal_features, n_clusters=3)
metrics_spectral = evaluate_clustering_hard_task(multimodal_features, labels_spectral, genre_labels)
all_results['Spectral Clustering'] = metrics_spectral
print_metrics("Spectral Clustering", metrics_spectral)

# 5. PCA + K-MEANS BASELINE
print("\n" + "="*70)
print("METHOD 5: PCA + K-MEANS BASELINE")
print("="*70)

latent_pca = pca_baseline(multimodal_features, n_components=32)
np.save("results/latent_pca.npy", latent_pca)
scaler_p = StandardScaler()
latent_pca_std = scaler_p.fit_transform(latent_pca)
labels_pca_km = kmeans_latent(latent_pca_std, n_clusters=3)
metrics_pca = evaluate_clustering_hard_task(latent_pca_std, labels_pca_km, genre_labels)
all_results['PCA K-Means'] = metrics_pca
print_metrics("PCA + K-Means", metrics_pca)

# SUMMARY COMPARISON
print("\n" + "="*70)
print("COMPREHENSIVE RESULTS SUMMARY")
print("="*70 + "\n")

print("{'Method', 'Silhouette', 'Davies-Bouldin', 'ARI', 'NMI', 'Purity'}")
print("-" * 70)

for method_name, metrics in all_results.items():
    if metrics['status'] == 'valid':
        sil = f"{metrics['silhouette']:.4f}" if metrics['silhouette'] is not None else "N/A"
        db = f"{metrics['davies_bouldin']:.4f}" if metrics['davies_bouldin'] is not None else "N/A"
        ari = f"{metrics['ari']:.4f}" if metrics['ari'] is not None else "N/A"
        nmi = f"{metrics['nmi']:.4f}" if metrics['nmi'] is not None else "N/A"
        purity = f"{metrics['purity']:.4f}" if metrics['purity'] is not None else "N/A"
        
        print(f"{method_name:25} | Sil:{sil:>8} | DB:{db:>8} | ARI:{ari:>8} | NMI:{nmi:>8} | Pur:{purity:>8}")
    else:
        print(f"{method_name:25} | INSUFFICIENT CLUSTERS")

# Save results
with open("results/metrics/hard_task_evaluation.json", 'w') as f:
    results_json = {}
    for method, metrics in all_results.items():
        results_json[method] = {}
        for k, v in metrics.items():
            if isinstance(v, (np.floating, np.integer, float, int)):
                results_json[method][k] = float(v) if isinstance(v, (np.floating, float)) else int(v)
            else:
                results_json[method][k] = v
    json.dump(results_json, f, indent=2)

print(f"\nSaved evaluation results to results/metrics/hard_task_evaluation.json")

print("\n" + "="*70)
print("HARD TASK EVALUATION COMPLETE")
print("="*70)
