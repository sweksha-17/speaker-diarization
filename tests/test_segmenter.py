import sys
from src.vad import VAD
from src.segmenter import Segmenter
from src.vad import VAD

wav_path = sys.argv[1]

vad = VAD()
regions = vad.get_speech_regions(wav_path)

segmenter = Segmenter()
segments = segmenter.segment(wav_path, regions)

print(f"Total segments: {len(segments)}")
for s in segments[:5]:
    print(f"{s['start']:.2f} -> {s['end']:.2f}, shape={s['audio'].shape}")
