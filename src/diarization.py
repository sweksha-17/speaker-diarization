from collections import defaultdict, Counter
import numpy as np
from src.postprocess import postprocess_segments


def build_timeline(segments, labels, resolution=0.1):
    """
    Convert overlapping segments into a single-speaker timeline
    using majority voting.
    """
    timeline = defaultdict(list)

    for seg, label in zip(segments, labels):
        if label == -1:
            continue

        start = seg["start"]
        end = seg["end"]

        t = start
        while t < end:
            timeline[round(t, 2)].append(label)
            t += resolution

    diarization = []
    sorted_times = sorted(timeline.keys())

    prev_speaker = None
    seg_start = None

    for t in sorted_times:
        speaker = Counter(timeline[t]).most_common(1)[0][0]

        if speaker != prev_speaker:
            if prev_speaker is not None:
                diarization.append({
                    "speaker": f"SPEAKER_{prev_speaker}",
                    "start": seg_start,
                    "end": t
                })
            seg_start = t
            prev_speaker = speaker

    if prev_speaker is not None:
        diarization.append({
            "speaker": f"SPEAKER_{prev_speaker}",
            "start": seg_start,
            "end": sorted_times[-1] + resolution
        })

    diarization = postprocess_segments(
    diarization,
    min_duration=0.4,
    merge_gap=0.2
    )

    return diarization


