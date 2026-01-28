# src/postprocess.py

from typing import List, Dict

def postprocess_segments(
    segments: List[Dict],
    min_duration: float = 0.4,
    merge_gap: float = 0.2
) -> List[Dict]:
    """
    segments: list of dicts with keys ['speaker', 'start', 'end']
    """

    if not segments:
        return []

    # sort by time
    segments = sorted(segments, key=lambda x: (x["start"], x["end"]))

    processed = []
    current = segments[0].copy()

    for seg in segments[1:]:
        same_speaker = seg["speaker"] == current["speaker"]
        small_gap = seg["start"] - current["end"] <= merge_gap

        if same_speaker and small_gap:
            # merge
            current["end"] = max(current["end"], seg["end"])
        else:
            # keep if long enough
            if current["end"] - current["start"] >= min_duration:
                processed.append(current)
            current = seg.copy()

    # last segment
    if current["end"] - current["start"] >= min_duration:
        processed.append(current)

    return processed


