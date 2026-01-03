"""
Advanced clustering evaluation metrics: NMI, ARI, Purity
"""
import numpy as np
from sklearn.metrics import silhouette_score, davies_bouldin_score, adjusted_rand_score, normalized_mutual_info_score
from sklearn.preprocessing import LabelEncoder

def cluster_purity(true_labels, predicted_labels):

    # Ensure labels are integers
    le_true = LabelEncoder()
    le_pred = LabelEncoder()
    
    true_labels = le_true.fit_transform(true_labels)
    predicted_labels = le_pred.fit_transform(predicted_labels)
    
    # For each cluster, find the most common true label
    purity = 0
    for cluster_id in np.unique(predicted_labels):
        cluster_mask = predicted_labels == cluster_id
        true_in_cluster = true_labels[cluster_mask]
        
        # Most common true label in this cluster
        if len(true_in_cluster) > 0:
            most_common_count = np.bincount(true_in_cluster).max()
            purity += most_common_count
    
    return purity / len(predicted_labels)

def evaluate_clustering_hard_task(Z, labels, true_labels=None):

    metrics = {}
    
    # Remove noise points (label == -1) for evaluation
    valid_mask = labels != -1
    n_noise = (labels == -1).sum()
    n_clusters = len(set(labels[valid_mask]))
    
    metrics['n_clusters'] = n_clusters
    metrics['n_noise'] = n_noise
    metrics['noise_percentage'] = (n_noise / len(labels)) * 100
    
    # If not enough valid clusters, return None for most metrics
    if n_clusters < 2 or n_noise >= len(labels) * 0.9:
        metrics['status'] = 'insufficient_clusters'
        metrics['silhouette'] = None
        metrics['davies_bouldin'] = None
        metrics['ari'] = None
        metrics['nmi'] = None
        metrics['purity'] = None
        return metrics
    
    metrics['status'] = 'valid'
    
    Z_valid = Z[valid_mask]
    labels_valid = labels[valid_mask]
    
    # Silhouette Score (higher is better)
    try:
        metrics['silhouette'] = silhouette_score(Z_valid, labels_valid)
    except:
        metrics['silhouette'] = None
    
    # Davies-Bouldin Index (lower is better)
    try:
        metrics['davies_bouldin'] = davies_bouldin_score(Z_valid, labels_valid)
    except:
        metrics['davies_bouldin'] = None
    
    # Label-based metrics (if true labels available)
    if true_labels is not None:
        true_valid = true_labels[valid_mask]
        
        # Adjusted Rand Index (higher is better, range: -1 to 1)
        try:
            metrics['ari'] = adjusted_rand_score(true_valid, labels_valid)
        except:
            metrics['ari'] = None
        
        # Normalized Mutual Information (higher is better, range: 0 to 1)
        try:
            metrics['nmi'] = normalized_mutual_info_score(true_valid, labels_valid)
        except:
            metrics['nmi'] = None
        
        # Cluster Purity (higher is better, range: 0 to 1)
        try:
            metrics['purity'] = cluster_purity(true_valid, labels_valid)
        except:
            metrics['purity'] = None
    else:
        metrics['ari'] = None
        metrics['nmi'] = None
        metrics['purity'] = None
    
    return metrics

def print_metrics(name, metrics):
    """Pretty print evaluation metrics"""
    print(f"\n{'='*60}")
    print(f"{name}")
    print(f"{'='*60}")
    print(f"Valid Clusters: {metrics['n_clusters']}")
    print(f"Noise Points: {metrics['n_noise']} ({metrics['noise_percentage']:.1f}%)")
    
    if metrics['status'] == 'insufficient_clusters':
        print("⚠️  Insufficient valid clusters for evaluation")
        return
    
    if metrics['silhouette'] is not None:
        print(f"Silhouette Score: {metrics['silhouette']:.4f} (higher is better)")
    if metrics['davies_bouldin'] is not None:
        print(f"Davies-Bouldin Index: {metrics['davies_bouldin']:.4f} (lower is better)")
    if metrics['ari'] is not None:
        print(f"Adjusted Rand Index: {metrics['ari']:.4f} (higher is better)")
    if metrics['nmi'] is not None:
        print(f"Normalized Mutual Info: {metrics['nmi']:.4f} (higher is better)")
    if metrics['purity'] is not None:
        print(f"Cluster Purity: {metrics['purity']:.4f} (higher is better)")

if __name__ == "__main__":
    # Example usage
    print("Advanced Evaluation Metrics Module")
    print("- Silhouette Score")
    print("- Davies-Bouldin Index")
    print("- Adjusted Rand Index (ARI)")
    print("- Normalized Mutual Information (NMI)")
    print("- Cluster Purity")
