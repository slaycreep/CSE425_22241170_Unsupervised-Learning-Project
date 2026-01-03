from sklearn.metrics import silhouette_score, calinski_harabasz_score
from sklearn.metrics import davies_bouldin_score

def evaluate_clustering(X, labels):
    return {
        "Silhouette Score": silhouette_score(X, labels),
        "Calinski-Harabasz Index": calinski_harabasz_score(X, labels),
    }


def evaluate_clustering_medium(X, labels):
    valid_mask = labels != -1  # DBSCAN noise removal

    scores = {}
    scores["Silhouette"] = silhouette_score(X[valid_mask], labels[valid_mask])
    scores["Davies-Bouldin"] = davies_bouldin_score(X[valid_mask], labels[valid_mask])
    return scores
