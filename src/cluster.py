import hdbscan
import numpy as np
from scipy.spatial.distance import cdist


class SpeakerClustering:
    def __init__(self, min_cluster_size=10, min_samples=2):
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
            prediction_data=True,
        )

    def cluster(self, embeddings):
        if len(embeddings) == 0:
            return np.array([])

        X = np.asarray(embeddings, dtype=np.float32)

        # L2-normalize so euclidean behaves like cosine on the unit sphere
        Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)

        # 1) HDBSCAN
        labels = self.clusterer.fit_predict(Xn)

        # Helper: count clusters excluding noise
        valid = labels[labels != -1]
        n_valid_clusters = len(set(valid.tolist())) if len(valid) else 0

        # ---- FALLBACK TRIGGER ----
        # If everything is noise OR we got <2 clusters, fallback to 2-speaker split
        if np.all(labels == -1) or n_valid_clusters < 2:
            return self._fallback_kmeans2_cosine(Xn)

        # 2) Repair noise using centroid assignment (your improved logic if you added it)
        noise_indices = np.where(labels == -1)[0]
        valid_indices = np.where(labels != -1)[0]
        if len(noise_indices) > 0 and len(valid_indices) > 0:
            noise_emb = Xn[noise_indices]
            valid_emb = Xn[valid_indices]
            valid_labels = labels[valid_indices]

            dists = cdist(noise_emb, valid_emb, metric="euclidean")
            closest_valid = np.argmin(dists, axis=1)
            labels[noise_indices] = valid_labels[closest_valid]

        return labels

    def _fallback_kmeans2_cosine(self, Xn, iters=40, seed=0):
        """
        Deterministic 2-speaker fallback when HDBSCAN returns all noise.
        Xn must be L2-normalized.
        """
        rng = np.random.default_rng(seed)

        # init: pick one random, then farthest
        c0 = Xn[rng.integers(0, len(Xn))]
        d0 = 1.0 - (Xn @ c0)
        c1 = Xn[np.argmax(d0)]
        C = np.stack([c0, c1], axis=0)

        for _ in range(iters):
            d = 1.0 - (Xn @ C.T)  # cosine distance
            labels = np.argmin(d, axis=1)

            newC = []
            for k in (0, 1):
                idx = np.where(labels == k)[0]
                if len(idx) == 0:
                    newC.append(C[k])
                else:
                    ck = Xn[idx].mean(axis=0)
                    ck = ck / (np.linalg.norm(ck) + 1e-12)
                    newC.append(ck)
            newC = np.stack(newC, axis=0)

            if np.allclose(newC, C, atol=1e-4):
                C = newC
                break
            C = newC

        return labels.astype(int)