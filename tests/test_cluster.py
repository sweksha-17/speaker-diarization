import sys
from src.vad import VAD
from src.segmenter import Segmenter
from src.embeddings import Embedder
from src.cluster import SpeakerClustering

wav_path = sys.argv[1]

vad = VAD()
regions = vad.get_speech_regions(wav_path)

segmenter = Segmenter()
segments = segmenter.segment(wav_path, regions)

embedder = Embedder()
embeddings = embedder.embed(segments)

clusterer = SpeakerClustering(min_cluster_size=10)
labels = clusterer.cluster(embeddings)

unique_labels = sorted(set(labels))

print("Unique speaker labels:", unique_labels)
print("Number of clusters (excluding noise):",
      len([l for l in unique_labels if l != -1]))
