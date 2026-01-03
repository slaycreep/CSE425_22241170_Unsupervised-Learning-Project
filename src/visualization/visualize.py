import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from pathlib import Path

def plot_tsne(latents, labels=None, title="t-SNE Visualization", perplexity=30, n_iter=1000, random_state=42, save_path=None):
    n_samples = latents.shape[0]
    if n_samples < 5:
        print(f"[Note] Using PCA fallback for t-SNE (n_samples={n_samples})")
        pca = PCA(n_components=2, random_state=random_state)
        latents_2d = pca.fit_transform(latents)
    else:
        ppx = min(perplexity, 50, max(2, (n_samples - 1) // 3, 2))
        if ppx >= n_samples:
            ppx = max(2, n_samples - 1)

        try:
            tsne = TSNE(n_components=2, random_state=random_state, perplexity=ppx, max_iter=n_iter, init="pca", learning_rate='auto')
            latents_2d = tsne.fit_transform(latents)
        except Exception as e:
            ppx = max(2, min(30, n_samples - 1))
            print(f"[Note] Adjusted t-SNE perplexity to {ppx} due to: {e}")
            try:
                tsne = TSNE(n_components=2, random_state=random_state, perplexity=ppx, max_iter=n_iter, init="pca", learning_rate='auto')
                latents_2d = tsne.fit_transform(latents)
            except Exception as e2:
                print(f"[Warn] t-SNE failed again ({e2}). Using PCA fallback.")
                pca = PCA(n_components=2, random_state=random_state)
                latents_2d = pca.fit_transform(latents)

    plt.figure(figsize=(8, 6))
    if labels is not None:
        plt.scatter(latents_2d[:, 0], latents_2d[:, 1], c=labels, cmap="tab10", s=10)
    else:
        plt.scatter(latents_2d[:, 0], latents_2d[:, 1], s=10)
    plt.title(title)
    plt.xlabel("t-SNE Dim 1")
    plt.ylabel("t-SNE Dim 2")
    plt.tight_layout()

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=200)
        plt.close()
    else:
        plt.show()
