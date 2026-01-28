import numpy as np
from resemblyzer import VoiceEncoder


class Embedder:
    def __init__(self):
        self.encoder = VoiceEncoder()

    def embed(self, segments):
        embeddings = []

        for seg in segments:
            wav = seg["audio"]

            # skip extremely short chunks (VoxConverse-safe)
            if len(wav) < 16000:
                continue

            emb = self.encoder.embed_utterance(wav)
            embeddings.append(emb)

        embeddings = np.vstack(embeddings)

        # critical for HDBSCAN stability
        embeddings /= np.linalg.norm(
            embeddings, axis=1, keepdims=True
        )

        return embeddings

