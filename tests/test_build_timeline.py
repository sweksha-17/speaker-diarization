import sys
from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import QApplication

from src.vad import VAD
from src.segmenter import Segmenter
from src.embeddings import Embedder
from src.cluster import SpeakerClustering
from src.build_timeline import build_timeline

from src.visualize_diarization import DiarizationPlayer


class PipelineWorker(QThread):
    stage = Signal(str)
    done = Signal(list)
    failed = Signal(str)

    def __init__(self, wav_path: str):
        super().__init__()
        self.wav_path = wav_path

    def run(self):
        try:
            self.stage.emit("VAD: detecting speech regions...")
            vad = VAD()
            regions = vad.get_speech_regions(self.wav_path)

            self.stage.emit("Segmentation: splitting audio...")
            segmenter = Segmenter()
            segments = segmenter.segment(self.wav_path, regions)

            self.stage.emit("Embeddings: extracting speaker vectors...")
            embedder = Embedder()
            embeddings = embedder.embed(segments)

            # Optional: distance stats (kept)
            self.stage.emit("Stats: computing embedding distances...")
            from scipy.spatial.distance import pdist
            dists = pdist(embeddings, metric="cosine")
            print("Embedding distance stats:")
            print("min:", dists.min())
            print("mean:", dists.mean())
            print("max:", dists.max())
            print("Timestamps of the speakers:")

            self.stage.emit("Clustering: assigning speaker IDs...")
            clusterer = SpeakerClustering()
            labels = clusterer.cluster(embeddings)

            self.stage.emit("Timeline: building diarization...")
            diarization = build_timeline(segments, labels)

            self.done.emit(diarization)

        except Exception:
            import traceback
            self.failed.emit(traceback.format_exc())


if __name__ == "__main__":
    wav_path = sys.argv[1]

    app = QApplication(sys.argv)

    # 1) UI opens immediately, audio starts immediately (no diarization yet)
    w = DiarizationPlayer(wav_path, diarization=[])
    w.set_status("Playing audio… pipeline running in background")
    w.show()
    w.start_playback()

    # 2) Run pipeline in background thread
    worker = PipelineWorker(wav_path)

    def on_stage(msg: str):
        # You’ll see these updates while audio is already playing
        w.set_status(msg)

    def on_done(diarization: list):

        w.final_diarization = diarization
        w.final_wav_path = wav_path

        w.load_diarization(diarization)

        w.player.pause()
        w.start_guided_playback()


    def on_failed(tb: str):
        w.set_status("Pipeline failed (see terminal)")
        print(tb)

    worker.stage.connect(on_stage)
    worker.done.connect(on_done)
    worker.failed.connect(on_failed)
    worker.start()

    sys.exit(app.exec())
