import sys
from src.vad import VAD

wav_path = sys.argv[1]

vad = VAD()
regions = vad.get_speech_regions(wav_path)

print(f"Detected {len(regions)} speech regions")
for i, (start, end) in enumerate(regions, 1):
    print(f"{i:03d}: {start:.2f} -> {end:.2f}")
