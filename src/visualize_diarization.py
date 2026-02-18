from PySide6.QtCore import Qt, QUrl, QTimer, QRectF
from PySide6.QtGui import QColor, QPainter, QPen, QFontMetrics
from PySide6.QtWidgets import QWidget, QVBoxLayout, QLabel
from PySide6.QtMultimedia import QMediaPlayer, QAudioOutput


def _speaker_to_id(speaker):
    if isinstance(speaker, str) and speaker.startswith("SPEAKER_"):
        return int(speaker.split("_")[1])
    return int(speaker)


class TimelineBar(QWidget):
    """
    Base bar always shown.
    Speaker colors/labels/timestamps reveal progressively up to current_time.
    Duration is supplied externally (from QMediaPlayer) so it works even
    before diarization is loaded.
    """
    def __init__(self, diarization_segments: list):
        super().__init__()
        self.setFixedHeight(80)
        self.segments = diarization_segments  # list of {"speaker":int,"start":float,"end":float}
        self.duration = 0.0
        self.current_time = 0.0

    def set_time(self, t: float):
        self.current_time = max(0.0, float(t))
        self.update()

    def set_duration(self, duration_sec: float):
        self.duration = max(0.0, float(duration_sec))
        self.update()

    def speaker_color(self, speaker_id: int) -> QColor:
        palette = [
            QColor("#2E86AB"),  # 0
            QColor("#F6AE2D"),  # 1
            QColor("#5E9C76"),  # 2
            QColor("#B565A7"),  # 3
            QColor("#E84855"),  # 4
            QColor("#3B1F2B"),  # 5
            QColor("#F08A5D"),  # 6
            QColor("#6A0572"),  # 7
            QColor("#AB83A1"),  # 8
            QColor("#F9844A"),  # 9
            QColor("#2A9D8F"),  # 10
            ]
        return palette[speaker_id % len(palette)]

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)

        w = self.width()
        h = self.height()

        # Outer background
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#111"))
        p.drawRoundedRect(QRectF(0, 0, w, h), 12, 12)

        pad = 7
        bar_h = 46
        inner = QRectF(pad, pad, w - 2 * pad, bar_h)
        ts_y = inner.bottom() + 22

        # Base bar
        p.setBrush(QColor("#3a3a3a"))
        p.setPen(Qt.NoPen)
        p.drawRoundedRect(inner, 10, 10)

        if self.duration <= 0:
            return

        reveal_time = min(self.current_time, self.duration)
        reveal_x = inner.left() + (reveal_time / self.duration) * inner.width()

        fm = QFontMetrics(p.font())

        # 1) Revealed speaker colors
        for seg in self.segments:
            start_t = float(seg["start"])
            end_t = float(seg["end"])

            played_end_t = min(end_t, reveal_time)
            if played_end_t <= start_t:
                continue

            x1 = inner.left() + (start_t / self.duration) * inner.width()
            x2 = inner.left() + (played_end_t / self.duration) * inner.width()
            bw = max(1.0, x2 - x1)

            rect = QRectF(x1, inner.top(), bw, inner.height())
            p.setBrush(self.speaker_color(int(seg["speaker"])))
            p.setPen(Qt.NoPen)
            p.drawRoundedRect(rect, 10, 10)

        # 2) Labels inside revealed portion (adaptive)
        p.setPen(QPen(QColor("#ffffff"), 1))
        for seg in self.segments:
            start_t = float(seg["start"])
            end_t = float(seg["end"])
            if reveal_time <= start_t:
                continue

            seg_x1 = inner.left() + (start_t / self.duration) * inner.width()
            seg_x2_full = inner.left() + (end_t / self.duration) * inner.width()
            seg_x2 = min(seg_x2_full, reveal_x)
            seg_w = seg_x2 - seg_x1
            if seg_w < 12:
                continue

            sid = int(seg["speaker"])
            full = f"S_{sid}"
            short = f"S{sid}"

            label = None
            if fm.horizontalAdvance(full) + 10 <= seg_w:
                label = full
            elif fm.horizontalAdvance(short) + 10 <= seg_w:
                label = short

            if not label:
                continue

            p.drawText(QRectF(seg_x1, inner.top(), seg_w, inner.height()),
                       Qt.AlignCenter, label)

        # 3) Playhead
        p.setPen(QPen(QColor("#ffffff"), 2))
        p.drawLine(int(reveal_x), int(inner.top()), int(reveal_x), int(inner.bottom()))

        # 4) Segment end timestamps (only when reached)
        p.setPen(QPen(QColor("#eaeaea"), 1))

        def fmt_time(sec: float) -> str:
            m = int(sec // 60)
            s = sec - 60 * m
            return f"{m:02d}:{s:04.1f}"

        last_label_x = -10**9
        min_px_gap = 55

        for seg in self.segments:
            end_t = float(seg["end"])
            if end_t > reveal_time:
                continue

            x_end = inner.left() + (end_t / self.duration) * inner.width()

            # tick at boundary
            p.drawLine(int(x_end), int(inner.top()) - 2, int(x_end), int(inner.bottom()) + 2)

            ts = fmt_time(end_t)
            text_w = fm.horizontalAdvance(ts)

            if x_end - last_label_x < min_px_gap:
                continue

            tx = x_end - text_w / 2
            tx = max(inner.left(), min(tx, inner.right() - text_w))
            p.drawText(int(tx), int(ts_y), ts)
            last_label_x = x_end


class DiarizationPlayer(QWidget):
    def __init__(self, audio_path: str, diarization: list):
        super().__init__()
        self.setWindowTitle("Diarization Playback")
        self.setMinimumWidth(760)
        self.final_diarization = None
        self.final_wav_path = None


        self.audio_path = audio_path

        # diarization state
        self.segments = []
        self.seg_idx = 0
        self.current_speaker = None

        # guided playback state
        self.guided = False
        self.guided_idx = 0
        self.guided_waiting = False
        self.guided_pause_ms = 800

        layout = QVBoxLayout()

        self.status_label = QLabel("Ready")
        self.status_label.setAlignment(Qt.AlignCenter)
        self.status_label.setStyleSheet("font-size: 14px;")
        layout.addWidget(self.status_label)

        self.speaker_label = QLabel("Speaker: -")
        self.speaker_label.setAlignment(Qt.AlignCenter)
        self.speaker_label.setStyleSheet("font-size: 18px; font-weight: 600;")
        layout.addWidget(self.speaker_label)

        self.timeline = TimelineBar([])
        layout.addWidget(self.timeline)

        self.time_label = QLabel("00:00.0")
        self.time_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.time_label)

        self.setLayout(layout)

        # audio
        self.player = QMediaPlayer(self)
        self.audio_output = QAudioOutput(self)
        self.player.setAudioOutput(self.audio_output)
        self.player.setSource(QUrl.fromLocalFile(audio_path))
        self.audio_output.setVolume(0.9)

        # tick timer
        self.timer = QTimer(self)
        self.timer.setInterval(30)
        self.timer.timeout.connect(self.on_tick)

        # guided resume timer
        self.resume_timer = QTimer(self)
        self.resume_timer.setSingleShot(True)
        self.resume_timer.timeout.connect(self._resume_guided)

        # If diarization already provided, load it now (no autoplay decision here)
        if diarization:
            self.load_diarization(diarization)

    def set_status(self, msg: str):
        self.status_label.setText(msg)

    def start_playback(self):
        self.player.setPosition(0)
        self.player.play()
        self.timer.start()

    def load_diarization(self, diarization: list):
        self.segments = [{
            "speaker": _speaker_to_id(d["speaker"]),
            "start": float(d["start"]),
            "end": float(d["end"]),
        } for d in diarization]

        self.segments.sort(key=lambda x: x["start"])
        self.seg_idx = 0
        self.current_speaker = None

        self.timeline.segments = self.segments
        self.timeline.update()

    # ---------------- Guided playback ----------------

    def start_guided_playback(self):
        if not self.segments:
            self.set_status("No diarization loaded yet.")
            return

        self.guided = True
        self.guided_idx = 0
        self.guided_waiting = False
        self._announce_and_play_current_segment()

    def _announce_and_play_current_segment(self):
        if self.guided_idx >= len(self.segments):
            self.set_status("Guided playback finished.")
            self.player.pause()
            self.guided = False
            print(f"Total diarized segments: {len(self.segments)}")

            
            unique_speakers = len(set(seg["speaker"] for seg in self.segments))
            print(f"Total speakers: {unique_speakers}")
            try:
                from pathlib import Path
                from src.rttm import write_rttm
                out_dir = Path("outputs")
                rttm_path = write_rttm(self.final_diarization,
                                   self.final_wav_path,
                                   output_dir=out_dir)
                print("RTTM written:", rttm_path)
            except Exception as e:
                print("RTTM write failed:", e)
            return

        seg = self.segments[self.guided_idx]
        speaker = seg["speaker"]
        start_t = seg["start"]
        end_t = seg["end"]


        self.player.setPosition(int(start_t * 1000))
        self.player.play()
        if not self.timer.isActive():
            self.timer.start()

    def _pause_and_queue_next(self):
        if 0 <= self.guided_idx < len(self.segments):
            seg = self.segments[self.guided_idx]
            speaker = seg["speaker"]
            start_t = float(seg["start"])
            end_t = float(seg["end"])
            print(f"SPEAKER_{speaker} | start: {start_t:.2f}s | end: {end_t:.2f}s")

        self.player.pause()
        self.guided_waiting = True
        self.resume_timer.start(self.guided_pause_ms)

    def _resume_guided(self):
        self.guided_waiting = False
        self.guided_idx += 1
        self._announce_and_play_current_segment()

    # ------------------------------------------------

    def on_tick(self):
        t = self.player.position() / 1000.0

        # duration from media (works even before diarization exists)
        dur_ms = self.player.duration()
        if dur_ms and dur_ms > 0:
            self.timeline.set_duration(dur_ms / 1000.0)

        self.timeline.set_time(t)

        mins = int(t // 60)
        secs = t - mins * 60
        self.time_label.setText(f"{mins:02d}:{secs:04.1f}")

        # Guided playback: stop at end of current segment
        if self.guided and self.segments and not self.guided_waiting:
            if self.guided_idx < len(self.segments):
                end_t = float(self.segments[self.guided_idx]["end"])

                # Clamp end to audio duration if diarization overshoots
                if dur_ms and dur_ms > 0:
                    audio_end = dur_ms / 1000.0
                    end_t = min(end_t, audio_end)

                if t >= end_t:
                    self._pause_and_queue_next()
                    return

        # Normal label updates
        if not self.segments:
            self.speaker_label.setText("Speaker: (processing...)")
            return

        while self.seg_idx < len(self.segments) and t >= float(self.segments[self.seg_idx]["end"]):
            self.seg_idx += 1

        if self.seg_idx >= len(self.segments):
            self.speaker_label.setText("Speaker: (end)")
            return

        seg = self.segments[self.seg_idx]

        if t < float(seg["start"]):
            self.speaker_label.setText("Speaker: (gap/silence)")
            self.current_speaker = None
            return

        sid = int(seg["speaker"])
        if sid != self.current_speaker:
            self.current_speaker = sid
            self.speaker_label.setText(f"Speaker: SPEAKER_{sid}")

