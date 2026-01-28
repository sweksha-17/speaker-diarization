import soundfile as sf
import numpy as np


class Segmenter:
    def __init__(
        self,
        window_size=1.8,   # seconds
        hop_size=0.9,      # seconds
        sample_rate=16000
    ):
        self.win = int(window_size * sample_rate)
        self.hop = int(hop_size * sample_rate)
        self.sr = sample_rate

    def segment(self, wav_path, speech_regions):
        audio, sr = sf.read(wav_path)
        assert sr == self.sr

        segments = []

        for start_t, end_t in speech_regions:
            start = int(start_t * sr)
            end = int(end_t * sr)

            pos = start
            while pos + self.win <= end:
                chunk = audio[pos:pos + self.win]

                segments.append({
                    "start": pos / sr,
                    "end": (pos + self.win) / sr,
                    "audio": chunk.astype(np.float32)
                })

                pos += self.hop

        return segments


