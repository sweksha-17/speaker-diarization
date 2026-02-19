# Speaker Diarization Pipeline

End-to-end speaker diarization pipeline:
VAD -> segmentation -> embeddings -> clustering -> timeline, with a simple Qt UI and RTTM export.

## Features
- WebRTC VAD speech detection
- Sliding-window segmentation
- Resemblyzer embeddings
- HDBSCAN clustering with noise repair
- Majority-vote timeline + post-processing
- RTTM export
- DER evaluation via pyannote

## Requirements
- Python 3.x
- See `requirements.txt`

## Install
```bash
python -m venv diarization_env
# Windows:
diarization_env\Scripts\activate
pip install -r requirements.txt
```

## Quick Start (full pipeline + UI)
```bash
python tests\test_build_timeline.py path\to\audio.wav
```

What it does:
- Starts audio playback immediately
- Runs VAD/segmentation/embeddings/clustering in a background thread
- Replays segments with speaker labels

RTTM output is written to `outputs/` when guided playback finishes.

## CLI Scripts (in `tests/`)
These are runnable scripts (not pytest tests) and expect a `.wav` path:
```bash
python tests\test_vad.py path\to\audio.wav
python tests\test_segmenter.py path\to\audio.wav
python tests\test_embeddings.py path\to\audio.wav
python tests\test_cluster.py path\to\audio.wav
```

## Evaluation (DER)
Evaluate a folder of RTTM files:
```bash
python src\evaluate.py path\to\ref_rttm_folder path\to\hyp_rttm_folder
```

Evaluate a single pair:
```bash
python src\evaluate.py path\to\ref.rttm path\to\hyp.rttm
```

## Repo Layout
- `src/` core pipeline code
- `tests/` runnable scripts + a real unit test in `test_rttm.py`
- `outputs/` generated RTTM files (gitignored)
- `data/` datasets/audio (gitignored)

## Notes
- `src/vad.py` expects 16 kHz audio and will raise if sample rate differs.
- `tests/test_rttm.py` is a real pytest test (requires `pytest` if you want to run it).
