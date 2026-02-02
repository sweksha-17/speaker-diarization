from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping


@dataclass(frozen=True)
class RttmSegment:
    start: float
    end: float
    speaker: str

    @property
    def duration(self) -> float:
        return self.end - self.start


def _coerce_segment(segment: Mapping[str, object]) -> RttmSegment:
    try:
        start = float(segment["start"])  # type: ignore[arg-type]
        end = float(segment["end"])  # type: ignore[arg-type]
        speaker = str(segment["speaker"]).strip()
    except KeyError as exc:
        raise ValueError(f"Missing required key in segment: {exc.args[0]}") from exc

    if speaker == "":
        raise ValueError("Speaker label cannot be empty")
    if start < 0 or end < 0:
        raise ValueError("Segment times must be non-negative")
    if end <= start:
        raise ValueError("Segment end must be greater than start")

    return RttmSegment(start=start, end=end, speaker=speaker)


def format_rttm_line(segment: RttmSegment, file_id: str) -> str:
    """
    Format one RTTM line:
    SPEAKER <file_id> 1 <start> <duration> <NA> <NA> <speaker> <NA> <NA>
    """
    duration = segment.duration
    return (
        f"SPEAKER {file_id} 1 {segment.start:.3f} {duration:.3f} "
        f"<NA> <NA> {segment.speaker} <NA> <NA>"
    )


def write_rttm(
    segments: Iterable[Mapping[str, object]],
    audio_path: str | Path,
    output_dir: str | Path = "outputs",
) -> Path:
    """
    Ensure `output_dir` exists, derive file_id from `audio_path` stem,
    and write a .rttm file where each diarization segment becomes one RTTM line.

    Returns: Path to the written .rttm file.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    file_id = Path(audio_path).stem
    if not file_id:
        raise ValueError("audio_path must include a file name")

    rttm_path = output_dir / f"{file_id}.rttm"

    segments_list = [_coerce_segment(seg) for seg in segments]
    segments_list.sort(key=lambda s: (s.start, s.end))

    with rttm_path.open("w", encoding="utf-8") as fh:
        for seg in segments_list:
            fh.write(format_rttm_line(seg, file_id) + "\n")

    return rttm_path