# tests/test_rttm.py

import sys
import os
from src.diarization import run_diarization
from src.postprocess import write_rttm

audio_path = sys.argv[1]

diarization = run_diarization(audio_path)

os.makedirs("outputs", exist_ok=True)
write_rttm(audio_path, diarization, out_dir="outputs")

print("RTTM written successfully")
