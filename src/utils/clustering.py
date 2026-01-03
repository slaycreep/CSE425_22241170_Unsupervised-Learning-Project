import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.cluster import AgglomerativeClustering, DBSCAN

def kmeans_latent(Z, n_clusters=10):
    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = model.fit_predict(Z)
    return labels


def pca_kmeans(X, n_clusters=10, n_components=10):
    pca = PCA(n_components=n_components, random_state=42)
    X_pca = pca.fit_transform(X)

    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = model.fit_predict(X_pca)

    return X_pca, labels


def agglomerative_latent(Z, n_clusters=10):
    model = AgglomerativeClustering(n_clusters=n_clusters)
    labels = model.fit_predict(Z)
    return labels

def dbscan_latent(Z, eps=0.5, min_samples=10):
    model = DBSCAN(eps=eps, min_samples=min_samples)
    labels = model.fit_predict(Z)
    return labels
