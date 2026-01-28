import hdbscan
import numpy as np
from scipy.spatial.distance import cdist

class SpeakerClustering:
    def __init__(self, min_cluster_size=6, min_samples=2):
        """
        Args:
            min_cluster_size: Minimum number of segments to form a cluster.
            min_samples: Measure of how conservative the clustering is.
        """
        self.clusterer = hdbscan.HDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=min_samples,
            metric="euclidean",
            cluster_selection_method="eom",
            prediction_data=True
        )

    def cluster(self, embeddings):
        if len(embeddings) == 0:
            return np.array([])

        # 1. Run HDBSCAN
        labels = self.clusterer.fit_predict(embeddings)

        # 2. Fix Noise (-1) using Nearest Neighbor
        # Instead of forcing all noise to the "dominant" speaker, 
        # we map each noise point to its closest valid cluster.
        
        noise_indices = np.where(labels == -1)[0]
        valid_indices = np.where(labels != -1)[0]

        # Only attempt repair if we have both noise AND valid clusters
        if len(noise_indices) > 0 and len(valid_indices) > 0:
            noise_emb = embeddings[noise_indices]
            valid_emb = embeddings[valid_indices]
            valid_labels = labels[valid_indices]

            # Calculate distance from every noise point to every valid point
            # cdist returns a matrix of shape (n_noise, n_valid)
            dists = cdist(noise_emb, valid_emb, metric='euclidean')

            # Find index of the closest valid embedding for each noise embedding
            closest_valid_indices = np.argmin(dists, axis=1)

            # Assign the label of the closest valid point
            labels[noise_indices] = valid_labels[closest_valid_indices]

        return labels