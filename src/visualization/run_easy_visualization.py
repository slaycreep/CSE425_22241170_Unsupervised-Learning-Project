import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from utils.clustering import kmeans_latent
from visualization.visualize import plot_tsne

Z = np.load("results/latents/latent_easy.npy")
labels = kmeans_latent(Z)

plot_tsne(Z, labels, "VAE Latent Space Clustering (Easy Task)", save_path="results/figures/easy_visualization.png")