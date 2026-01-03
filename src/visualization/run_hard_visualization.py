import os
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from visualization.visualize import plot_tsne

RESULTS_DIR = Path("results")
FIGURES_DIR = RESULTS_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def load_numpy(path):
    if Path(path).exists():
        return np.load(path)
    return None


def get_genre_labels():
    genre_path = RESULTS_DIR / "latents" / "genre_normalized.npy"
    if genre_path.exists():
        genre_onehot = np.load(genre_path)
        if genre_onehot.ndim == 2:
            return genre_onehot.argmax(axis=1)
        else:
            return genre_onehot
    return None


def cluster_and_plot(name, latents, genre_labels=None, k=None):
    if latents is None:
        print(f"[Skip] {name}: latents file not found.")
        return

    Z = StandardScaler().fit_transform(latents)
    if k is None:
        if genre_labels is not None:
            k = int(np.max(genre_labels)) + 1
        else:
            k = 10
    kmeans = KMeans(n_clusters=k, n_init=10, random_state=42)
    cluster_labels = kmeans.fit_predict(Z)

    tsne_path = FIGURES_DIR / f"tsne_{name.lower()}.png"
    plot_tsne(Z, labels=cluster_labels, title=f"{name} t-SNE (KMeans k={k})", save_path=tsne_path)
    print(f"[OK] Saved t-SNE for {name} -> {tsne_path}")

    # DBSCAN overlay
    db = DBSCAN(eps=0.5, min_samples=5)
    db_labels = db.fit_predict(Z)
    tsne_db_path = FIGURES_DIR / f"tsne_dbscan_{name.lower()}.png"
    plot_tsne(Z, labels=db_labels, title=f"{name} t-SNE (DBSCAN eps=0.5) [-1=noise]", save_path=tsne_db_path)
    print(f"[OK] Saved t-SNE (DBSCAN) for {name} -> {tsne_db_path}")

    if genre_labels is not None:
        n = min(len(latents), len(genre_labels))
        latents = latents[:n]
        genre_labels = genre_labels[:n]
        cluster_labels = cluster_labels[:n]
        
        num_genres = int(np.max(genre_labels)) + 1
        cm = np.zeros((k, num_genres), dtype=int)
        for c, g in zip(cluster_labels, genre_labels):
            cm[c, int(g)] += 1
        plt.figure(figsize=(8, 5))
        plt.imshow(cm, aspect="auto", cmap="Blues")
        plt.colorbar(label="Count")
        plt.xlabel("Genre")
        plt.ylabel("Cluster")
        plt.title(f"{name}: Cluster vs Genre Distribution (KMeans)")
        plt.tight_layout()
        out_path = FIGURES_DIR / f"cluster_genre_{name.lower()}.png"
        plt.savefig(out_path, dpi=200)
        plt.close()
        print(f"[OK] Saved cluster-vs-genre heatmap for {name} -> {out_path}")


def main():
    print("Generating hard-task visualizations...")
    genre_labels = get_genre_labels()

    Z_betavae = load_numpy(RESULTS_DIR / "latents" / "latent_multimodal_norm.npy")
    if Z_betavae is None:
        Z_betavae = load_numpy(RESULTS_DIR / "latents" / "latent_multimodal.npy")
    cluster_and_plot("BetaVAE", Z_betavae, genre_labels)

    Z_cnn = load_numpy(RESULTS_DIR / "latents" / "latent_cnn.npy")
    cluster_and_plot("CNNVAE", Z_cnn, genre_labels)

    Z_ae = load_numpy(RESULTS_DIR / "latents" / "latent_autoencoder.npy")
    cluster_and_plot("Autoencoder", Z_ae, genre_labels)

    print("Done. Figures saved to results/figures.")


if __name__ == "__main__":
    main()
