"""
Find optimal DBSCAN eps for hybrid latent space
"""
import numpy as np
from sklearn.neighbors import NearestNeighbors
import matplotlib.pyplot as plt

# Load hybrid latent representations
Z = np.load("results/latent_hybrid.npy")

print("Finding Optimal DBSCAN eps for Hybrid VAE\n")

# Calculate k-distance graph
neighbors = NearestNeighbors(n_neighbors=10)
neighbors_fit = neighbors.fit(Z)
distances, indices = neighbors_fit.kneighbors(Z)

# Sort distances
distances = np.sort(distances[:, -1], axis=0)

# Plot
plt.figure(figsize=(10, 5))
plt.plot(distances)
plt.xlabel('Data Points (sorted by distance)')
plt.ylabel('10th Nearest Neighbor Distance')
plt.title('K-distance Graph for DBSCAN eps Selection (Hybrid VAE)')
plt.grid(True)
plt.savefig('results/dbscan_hybrid_kdistance.png', dpi=100, bbox_inches='tight')
plt.close()
print("Saved k-distance plot: results/dbscan_hybrid_kdistance.png")

# Statistics
print(f"\nDistance statistics:")
print(f"Min: {distances.min():.4f}")
print(f"Max: {distances.max():.4f}")
print(f"Mean: {distances.mean():.4f}")
print(f"Median: {np.median(distances):.4f}")
print(f"90th percentile: {np.percentile(distances, 90):.4f}")

# Test different eps values
print(f"\nTesting DBSCAN with different eps values\n")

from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score, davies_bouldin_score

eps_values = [0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0]

for eps_val in eps_values:
    model = DBSCAN(eps=eps_val, min_samples=10)
    labels = model.fit_predict(Z)
    
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = list(labels).count(-1)
    
    print(f"eps={eps_val:.2f}:")
    print(f"  Clusters: {n_clusters}, Noise points: {n_noise}")
    
    if n_clusters >= 2 and n_noise < len(Z) * 0.9:
        valid_mask = labels != -1
        sil = silhouette_score(Z[valid_mask], labels[valid_mask])
        db = davies_bouldin_score(Z[valid_mask], labels[valid_mask])
        print(f"  Silhouette: {sil:.4f}, Davies-Bouldin: {db:.4f}")
    else:
        print(f"  Not enough valid clusters or too much noise")
    print()
