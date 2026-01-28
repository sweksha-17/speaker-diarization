import os

def write_rttm(segments, audio_path, output_dir="outputs"):
    os.makedirs(output_dir, exist_ok=True)

    file_id = os.path.splitext(os.path.basename(audio_path))[0]
    rttm_path = os.path.join(output_dir, f"{file_id}.rttm")

    with open(rttm_path, "w") as f:
        for seg in segments:
            start = seg["start"]
            dur = seg["end"] - seg["start"]
            speaker = seg["speaker"]

            f.write(
                f"SPEAKER {file_id} 1 {start:.3f} {dur:.3f} "
                f"<NA> <NA> {speaker} <NA> <NA>\n"
            )

    return rttm_path
