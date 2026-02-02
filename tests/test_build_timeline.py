import sys
from src.vad import VAD
from src.segmenter import Segmenter
from src.embeddings import Embedder
from src.cluster import SpeakerClustering
from src.build_timeline import build_timeline


wav_path = sys.argv[1]

vad = VAD()
regions = vad.get_speech_regions(wav_path)

segmenter = Segmenter()
segments = segmenter.segment(wav_path, regions)

embedder = Embedder()
embeddings = embedder.embed(segments)

import numpy as np
from scipy.spatial.distance import pdist

dists = pdist(embeddings, metric="cosine")
print("Embedding distance stats:")
print("min:", dists.min())
print("mean:", dists.mean())
print("max:", dists.max())


clusterer = SpeakerClustering()
labels = clusterer.cluster(embeddings)

diarization = build_timeline(segments, labels)

for d in diarization[:10]:
    print(d)

print("Total diarized segments:", len(diarization))

from pathlib import Path
from src.rttm import write_rttm

out_dir = Path("outputs")
rttm_path = write_rttm(diarization, wav_path, output_dir=out_dir)
print("RTTM written:", rttm_path)

