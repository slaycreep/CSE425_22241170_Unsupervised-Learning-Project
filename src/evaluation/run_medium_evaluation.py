"""
Medium Task Evaluation: Compare clustering on Hybrid VAE representations
"""
import numpy as np
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import silhouette_score, davies_bouldin_score, adjusted_rand_score
from sklearn.preprocessing import StandardScaler
import sys
from pathlib import Path

# Add src directory to path for imports
src_dir = Path(__file__).parent.parent
sys.path.insert(0, str(src_dir))

from utils.clustering import kmeans_latent, agglomerative_latent, dbscan_latent

def evaluate_clustering_medium(Z, labels):
    """
    Evaluate clustering using multiple metrics
    """
    metrics = {}
    
    # Remove noise points for evaluation (label == -1)
    valid_mask = labels != -1
    
    if len(set(labels[valid_mask])) < 2:
        metrics['Silhouette'] = None
        metrics['Davies-Bouldin'] = None
        metrics['Note'] = 'Not enough valid clusters'
        return metrics
    
    Z_valid = Z[valid_mask]
    labels_valid = labels[valid_mask]
    
    try:
        metrics['Silhouette'] = silhouette_score(Z_valid, labels_valid)
    except:
        metrics['Silhouette'] = None
    
    try:
        metrics['Davies-Bouldin'] = davies_bouldin_score(Z_valid, labels_valid)
    except:
        metrics['Davies-Bouldin'] = None
    
    metrics['Noise Points'] = (labels == -1).sum()
    metrics['Valid Clusters'] = len(set(labels[valid_mask]))
    
    return metrics

print("="*60)
print("MEDIUM TASK: Clustering on Hybrid VAE Representations")
print("="*60)

# Load latent representations
print("\nLoading representations...")
# Get project root directory
project_root = Path(__file__).parent.parent.parent
results_dir = project_root / "results" / "latents"

# Prefer normalized latents if available
try:
    latent_hybrid = np.load(results_dir / "latent_hybrid_norm.npy")
except FileNotFoundError:
    latent_hybrid = np.load(results_dir / "latent_hybrid.npy")
latent_cnn = np.load(results_dir / "latent_cnn.npy")
print(f"Hybrid VAE latent: {latent_hybrid.shape}")
print(f"CNN VAE latent: {latent_cnn.shape}")

# Use minimum size for fair comparison
min_size = min(len(latent_hybrid), len(latent_cnn))
latent_hybrid = latent_hybrid[:min_size]
latent_cnn = latent_cnn[:min_size]

print("\n" + "="*60)
print("HYBRID VAE (Audio + Lyrics)")
print("="*60)

# Standardize features before clustering for stability
scaler_h = StandardScaler()
latent_hybrid_std = scaler_h.fit_transform(latent_hybrid)

print("\n--- K-Means Clustering ---")
labels_km = kmeans_latent(latent_hybrid_std, n_clusters=3)
metrics_km = evaluate_clustering_medium(latent_hybrid_std, labels_km)
print(f"Silhouette: {metrics_km.get('Silhouette', 'N/A')}")
print(f"Davies-Bouldin: {metrics_km.get('Davies-Bouldin', 'N/A')}")
print(f"Valid Clusters: {metrics_km.get('Valid Clusters')}, Noise: {metrics_km.get('Noise Points')}")

print("\n--- Agglomerative Clustering ---")
labels_agg = agglomerative_latent(latent_hybrid_std, n_clusters=3)
metrics_agg = evaluate_clustering_medium(latent_hybrid_std, labels_agg)
print(f"Silhouette: {metrics_agg.get('Silhouette', 'N/A')}")
print(f"Davies-Bouldin: {metrics_agg.get('Davies-Bouldin', 'N/A')}")
print(f"Valid Clusters: {metrics_agg.get('Valid Clusters')}, Noise: {metrics_agg.get('Noise Points')}")

print("\n--- DBSCAN Clustering ---")
# Sweep eps and min_samples to find a workable value for DBSCAN with coverage preference
eps_grid = [0.2, 0.3, 0.5, 0.8, 1.0, 1.5, 2.0]
min_samples_grid = [3, 5, 10, 20]
best_db = {"labels": None, "metrics": None, "eps": None, "min_samples": None, "coverage": 0.0}
best_db_high_coverage = {"labels": None, "metrics": None, "eps": None, "min_samples": None, "coverage": 0.0}

N = len(latent_hybrid_std)
for eps in eps_grid:
    for ms in min_samples_grid:
        labels_db_try = dbscan_latent(latent_hybrid_std, eps=eps, min_samples=ms)
        metrics_db_try = evaluate_clustering_medium(latent_hybrid_std, labels_db_try)
        coverage = 1.0 - (labels_db_try == -1).sum() / N
        if metrics_db_try.get('Silhouette') is not None:
            # Track global best by silhouette
            if (best_db["metrics"] is None or metrics_db_try['Silhouette'] > best_db["metrics"]['Silhouette']):
                best_db = {"labels": labels_db_try, "metrics": metrics_db_try, "eps": eps, "min_samples": ms, "coverage": coverage}
            # Track best meeting coverage >= 0.5
            if coverage >= 0.5 and (best_db_high_coverage["metrics"] is None or metrics_db_try['Silhouette'] > best_db_high_coverage["metrics"]['Silhouette']):
                best_db_high_coverage = {"labels": labels_db_try, "metrics": metrics_db_try, "eps": eps, "min_samples": ms, "coverage": coverage}

# Prefer coverage-aware solution; if none, fall back to global best
chosen = best_db_high_coverage if best_db_high_coverage["metrics"] is not None else best_db
labels_db = chosen["labels"] if chosen["labels"] is not None else dbscan_latent(latent_hybrid_std, eps=0.5, min_samples=5)
metrics_db = chosen["metrics"] if chosen["metrics"] is not None else evaluate_clustering_medium(latent_hybrid_std, labels_db)

if chosen['eps'] is not None and best_db_high_coverage["metrics"] is not None:
    print(f"(DBSCAN best, coverage>=0.5) eps={chosen['eps']}, min_samples={chosen['min_samples']}, coverage={chosen['coverage']:.2f}")
elif chosen['eps'] is not None:
    print(f"(DBSCAN best, low coverage) eps={chosen['eps']}, min_samples={chosen['min_samples']}, coverage={chosen['coverage']:.2f}")
else:
    print("(DBSCAN sweep found none, using eps=0.5, min_samples=5)")
print(f"Silhouette: {metrics_db.get('Silhouette', 'N/A')}")
print(f"Davies-Bouldin: {metrics_db.get('Davies-Bouldin', 'N/A')}")
print(f"Valid Clusters: {metrics_db.get('Valid Clusters')}, Noise: {metrics_db.get('Noise Points')}")

print("\n" + "="*60)
print("CNN VAE (Baseline Comparison)")
print("="*60)

print("\n--- K-Means Clustering ---")
labels_km_cnn = kmeans_latent(latent_cnn, n_clusters=3)
metrics_km_cnn = evaluate_clustering_medium(latent_cnn, labels_km_cnn)
print(f"Silhouette: {metrics_km_cnn.get('Silhouette', 'N/A')}")
print(f"Davies-Bouldin: {metrics_km_cnn.get('Davies-Bouldin', 'N/A')}")
print(f"Valid Clusters: {metrics_km_cnn.get('Valid Clusters')}, Noise: {metrics_km_cnn.get('Noise Points')}")

print("\n--- Agglomerative Clustering ---")
labels_agg_cnn = agglomerative_latent(latent_cnn, n_clusters=3)
metrics_agg_cnn = evaluate_clustering_medium(latent_cnn, labels_agg_cnn)
print(f"Silhouette: {metrics_agg_cnn.get('Silhouette', 'N/A')}")
print(f"Davies-Bouldin: {metrics_agg_cnn.get('Davies-Bouldin', 'N/A')}")
print(f"Valid Clusters: {metrics_agg_cnn.get('Valid Clusters')}, Noise: {metrics_agg_cnn.get('Noise Points')}")

print("\n--- DBSCAN Clustering ---")
labels_db_cnn = dbscan_latent(latent_cnn, eps=0.04)
metrics_db_cnn = evaluate_clustering_medium(latent_cnn, labels_db_cnn)
print(f"Silhouette: {metrics_db_cnn.get('Silhouette', 'N/A')}")
print(f"Davies-Bouldin: {metrics_db_cnn.get('Davies-Bouldin', 'N/A')}")
print(f"Valid Clusters: {metrics_db_cnn.get('Valid Clusters')}, Noise: {metrics_db_cnn.get('Noise Points')}")

print("\n" + "="*60)
print("COMPARISON SUMMARY")
print("="*60)
print("\nHybrid VAE performs better when Silhouette is higher (closer to 1.0)")
print("Lower Davies-Bouldin index is better")
