"""
Reduce audio features dimensionality using PCA
"""
import numpy as np
from sklearn.decomposition import PCA

print("Reducing Audio Features Dimensionality\n")

# Load audio features
audio_features = np.load("results/audio_features.npy")
print(f"Original audio features shape: {audio_features.shape}")

# Apply PCA to reduce from 6000D to 100D
pca = PCA(n_components=100)
audio_reduced = pca.fit_transform(audio_features)

print(f"Reduced audio features shape: {audio_reduced.shape}")
print(f"Explained variance ratio: {pca.explained_variance_ratio_.sum():.4f}")

# Save
np.save("results/audio_features_pca.npy", audio_reduced)
print("\nSaved reduced audio features: audio_features_pca.npy")
