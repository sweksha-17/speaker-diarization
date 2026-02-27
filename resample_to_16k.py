import librosa
import soundfile as sf

in_path = "data/voxconverse_subset/audio/outside1_cut.wav"
out_path = "data/voxconverse_subset/audio/outside1_cut_16k.wav"

audio, sr = librosa.load(in_path, sr=16000, mono=True)
sf.write(out_path, audio, 16000)

print("Saved:", out_path)