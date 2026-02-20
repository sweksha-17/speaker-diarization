import os
import glob
from pyannote.metrics.diarization import DiarizationErrorRate
from pyannote.core import Annotation, Segment


def load_rttm(path: str) -> Annotation:
    ann = Annotation()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 9 or parts[0].upper() != "SPEAKER":
                continue

            # RTTM format:
            # SPEAKER <file_id> 1 <start> <dur> <NA> <NA> <speaker> <NA> <NA>
            _, file_id, _, start, dur, *_rest = parts
            speaker = parts[7]

            start = float(start)
            dur = float(dur)
            ann[Segment(start, start + dur), speaker] = 1
    return ann


# ----------- VISUAL GAUGE (for single + folder) -----------
def show_der_gauge(fid: str, der_frac: float):
    """
    Terminal-based DER gauge. No saving. Requires: pip install rich
    """
    from rich.console import Console
    from rich.panel import Panel
    from rich.text import Text

    console = Console()

    der_pct = max(0.0, min(der_frac * 100.0, 100.0))  # clamp
    width = 42
    filled = int(round((der_pct / 100.0) * width))
    bar = "█" * filled + "░" * (width - filled)

    t = Text()
    t.append(f"{fid}\n", style="bold")
    t.append(f"DER: {der_pct:.2f}%\n\n", style="bold magenta")
    t.append(f"[{bar}]  {der_pct:.2f}%", style="cyan")

    console.print(Panel(t, border_style="magenta"))


# ----------- FOLDER MODE -----------
def evaluate_folder(ref_dir: str, hyp_dir: str):
    metric = DiarizationErrorRate()
    ref_paths = sorted(glob.glob(os.path.join(ref_dir, "*.rttm")))
    ders = []

    # Optional: show a running average gauge while evaluating
    # (updates after each file, but only for the average)
    for ref_path in ref_paths:
        fid = os.path.splitext(os.path.basename(ref_path))[0]
        hyp_path = os.path.join(hyp_dir, fid + ".rttm")

        if not os.path.exists(hyp_path):
            print(f"[WARN] Missing hypothesis for {fid}")
            continue

        ref = load_rttm(ref_path)
        hyp = load_rttm(hyp_path)

        der = metric(ref, hyp)
        ders.append(der)

        # Per-file: normal text only (no visuals)
        print(f"{fid}: DER = {der:.2%}")

        # Live visual ONLY for running average
        try:
            avg_running = sum(ders) / len(ders)
            show_der_gauge("RUNNING AVG", avg_running)
        except Exception:
            pass

    # Final summary
    if ders:
        avg = sum(ders) / len(ders)
        print(f"\nAverage DER: {avg:.2%}")

        # Final average gauge (visual)
        try:
            show_der_gauge("AVERAGE", avg)
        except Exception:
            pass
    else:
        print("No files evaluated.")
 


# ----------- MAIN ENTRY -----------
if __name__ == "__main__":
    import sys

    if len(sys.argv) != 3:
        print("Usage: python src\\evaluate.py <ref_path> <hyp_path>")
        print("  - If paths are folders: evaluates all .rttm in ref folder")
        print("  - If paths are files  : evaluates that single pair")
        raise SystemExit(2)

    ref_path = sys.argv[1]
    hyp_path = sys.argv[2]

    # ---------- SINGLE FILE ----------
    if os.path.isfile(ref_path) and os.path.isfile(hyp_path):
        metric = DiarizationErrorRate()
        ref = load_rttm(ref_path)
        hyp = load_rttm(hyp_path)

        der = metric(ref, hyp)
        fid = os.path.splitext(os.path.basename(ref_path))[0]

        print(f"{fid}: DER = {der:.2%}")

        try:
            show_der_gauge(fid, der)
        except Exception:
            pass

        raise SystemExit(0)

    # ---------- FOLDER ----------
    if os.path.isdir(ref_path) and os.path.isdir(hyp_path):
        evaluate_folder(ref_path, hyp_path)
        raise SystemExit(0)

    raise SystemExit("ERROR: ref_path and hyp_path must both be files or both be folders.")
