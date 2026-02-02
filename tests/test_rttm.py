from pathlib import Path

from src.rttm import write_rttm


def test_write_rttm_creates_expected_file(tmp_path: Path) -> None:
    audio_path = tmp_path / "meeting.wav"
    segments = [
        {"speaker": "spk_1", "start": 0.0, "end": 1.5},
        {"speaker": "spk_2", "start": 2.0, "end": 3.25},
    ]

    rttm_path = write_rttm(segments, audio_path, output_dir=tmp_path)

    assert rttm_path == tmp_path / "meeting.rttm"
    assert rttm_path.exists()

    contents = rttm_path.read_text(encoding="utf-8").strip().splitlines()
    assert contents == [
        "SPEAKER meeting 1 0.000 1.500 <NA> <NA> spk_1 <NA> <NA>",
        "SPEAKER meeting 1 2.000 1.250 <NA> <NA> spk_2 <NA> <NA>",
    ]