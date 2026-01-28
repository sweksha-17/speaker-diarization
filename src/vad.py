import webrtcvad
import numpy as np
import soundfile as sf


class VAD:
    def __init__(self, sample_rate=16000, frame_ms=30, aggressiveness=3):
        self.sample_rate = sample_rate
        self.frame_ms = frame_ms
        self.vad = webrtcvad.Vad(aggressiveness)
        self.frame_size = int(sample_rate * frame_ms / 1000)

    def _frame_generator(self, audio):
        for i in range(0, len(audio) - self.frame_size + 1, self.frame_size):
            yield audio[i:i + self.frame_size]

    def get_speech_regions(self, wav_path, min_speech_duration_ms=200, min_silence_duration_ms=500):
        audio, sr = sf.read(wav_path)
        if sr != self.sample_rate:
            raise ValueError(f"Expected {self.sample_rate} Hz audio, got {sr}")
        
        # Convert to mono if necessary
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
            
        # Convert float to int16 for webrtcvad
        audio_int16 = (audio * 32768).astype(np.int16)
        
        frame_size = int(self.sample_rate * self.frame_ms / 1000)
        
        # 1. Raw Detection
        speech_flags = []
        for i in range(0, len(audio_int16) - frame_size, frame_size):
            chunk = audio_int16[i:i+frame_size]
            is_speech = self.vad.is_speech(chunk.tobytes(), self.sample_rate)
            speech_flags.append(is_speech)

        # 2. Logic to merge close regions (Smoothing)
        regions = []
        triggered = False
        start_frame = 0
        silence_count = 0
        min_silence_frames = int(min_silence_duration_ms / self.frame_ms)
        min_speech_frames = int(min_speech_duration_ms / self.frame_ms)

        for i, is_speech in enumerate(speech_flags):
            if not triggered:
                if is_speech:
                    triggered = True
                    start_frame = i
            else:
                if is_speech:
                    silence_count = 0
                else:
                    silence_count += 1
                    # Only stop if silence is long enough
                    if silence_count > min_silence_frames:
                        end_frame = i - silence_count
                        # Only keep if speech was long enough
                        if (end_frame - start_frame) > min_speech_frames:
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

        return regions
        return regions
  