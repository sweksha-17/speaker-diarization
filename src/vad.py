import webrtcvad
import numpy as np
import soundfile as sf


class VAD:
    """
    WebRTC VAD wrapper with robust region building + post-processing.

    Key fixes:
    - Handles quiet audio better via hangover + region merge
    - Pads/merges VAD regions to avoid micro-blips causing delayed diarization boundaries
    """

    def __init__(self, sample_rate=16000, frame_ms=30, aggressiveness=3):
        assert frame_ms in (10, 20, 30), "webrtcvad only supports 10/20/30 ms frames"
        self.sample_rate = sample_rate
        self.frame_ms = frame_ms
        self.vad = webrtcvad.Vad(aggressiveness)
        self.frame_size = int(sample_rate * frame_ms / 1000)

    @staticmethod
    def _float_to_pcm16(audio: np.ndarray) -> np.ndarray:
        # Clip to [-1, 1] then scale to int16 range safely
        audio = np.clip(audio, -1.0, 1.0)
        return (audio * 32767.0).astype(np.int16)

    def _postprocess_regions(
        self,
        regions,
        total_duration,
        pad_ms=200,
        merge_gap_ms=450,
        min_region_ms=600,
    ):
        """Pad + merge + drop too-short regions."""
        if not regions:
            return []

        pad = pad_ms / 1000.0
        merge_gap = merge_gap_ms / 1000.0
        min_len = min_region_ms / 1000.0

        # 1) pad + clamp
        regs = []
        for s, e in sorted(regions, key=lambda x: x[0]):
            s2 = max(0.0, s - pad)
            e2 = min(total_duration, e + pad)
            if e2 > s2:
                regs.append((s2, e2))

        if not regs:
            return []

        # 2) merge close
        merged = [list(regs[0])]
        for s, e in regs[1:]:
            last = merged[-1]
            if s - last[1] <= merge_gap:
                last[1] = max(last[1], e)
            else:
                merged.append([s, e])

        # 3) drop short
        merged = [(s, e) for s, e in merged if (e - s) >= min_len]
        return merged

    def get_speech_regions(
        self,
        wav_path,
        min_speech_duration_ms=200,
        min_silence_duration_ms=500,
        # NEW knobs that matter for your case:
        hangover_ms=300,     # bridge short dropouts inside speech
        pad_ms=200,          # pad regions to include weak onsets/offsets
        merge_gap_ms=450,    # merge fragmented regions
        min_region_ms=600,   # drop tiny regions that poison embeddings
    ):
        audio, sr = sf.read(wav_path)
        if sr != self.sample_rate:
            raise ValueError(f"Expected {self.sample_rate} Hz audio, got {sr}")

        # Convert to mono if necessary
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)

        total_duration = len(audio) / float(sr)

        # Convert float to int16 for webrtcvad (safe)
        audio_int16 = self._float_to_pcm16(audio)

        # Pad to full frames so we don't drop tail
        remainder = len(audio_int16) % self.frame_size
        if remainder != 0:
            pad_len = self.frame_size - remainder
            audio_int16 = np.pad(audio_int16, (0, pad_len), mode="constant")

        # 1) Raw frame-wise detection
        speech_flags = []
        for i in range(0, len(audio_int16), self.frame_size):
            chunk = audio_int16[i:i + self.frame_size]
            is_speech = self.vad.is_speech(chunk.tobytes(), self.sample_rate)
            speech_flags.append(bool(is_speech))

        # 2) Build regions with hangover (bridging)
        regions = []
        triggered = False
        start_frame = 0
        silence_count = 0

        min_silence_frames = int(min_silence_duration_ms / self.frame_ms)
        min_speech_frames = int(min_speech_duration_ms / self.frame_ms)
        hangover_frames = int(hangover_ms / self.frame_ms)

        for i, is_speech in enumerate(speech_flags):
            if not triggered:
                if is_speech:
                    triggered = True
                    start_frame = i
                    silence_count = 0
            else:
                if is_speech:
                    silence_count = 0
                else:
                    silence_count += 1

                    # Hangover: treat short silences as still-in-speech
                    if silence_count <= hangover_frames:
                        continue

                    # End speech only when silence is long enough
                    if silence_count > min_silence_frames:
                        end_frame = i - silence_count
                        if (end_frame - start_frame) >= min_speech_frames:
                            start_sec = start_frame * self.frame_ms / 1000.0
                            end_sec = end_frame * self.frame_ms / 1000.0
                            regions.append((start_sec, end_sec))

                        triggered = False
                        silence_count = 0

        # Handle the last region if still triggered
        if triggered:
            end_frame = len(speech_flags)
            start_sec = start_frame * self.frame_ms / 1000.0
            end_sec = end_frame * self.frame_ms / 1000.0
            regions.append((start_sec, end_sec))

        # 3) Post-process to avoid micro-blips (THIS fixes your delayed boundary)
        regions = self._postprocess_regions(
            regions,
            total_duration=total_duration,
            pad_ms=pad_ms,
            merge_gap_ms=merge_gap_ms,
            min_region_ms=min_region_ms,
        )

        return regions
