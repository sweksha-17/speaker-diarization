import sys
from src.vad import VAD
from src.segmenter import Segmenter
from src.embeddings import Embedder

wav_path = sys.argv[1]

vad = VAD()
regions = vad.get_speech_regions(wav_path)

segmenter = Segmenter()
segments= segmenter.segment(wav_path, regions)

embedder = Embedder()
embeddings = embedder.embed(segments)

print("Embeddings shape:", embeddings.shape)
print("First vector norm:", (embeddings[0] ** 2).sum() ** 0.5)
