import os
import glob
from pyannote.metrics.diarization import DiarizationErrorRate
from pyannote.core import Annotation, Segment

def load_rttm(path):
    ann = Annotation()
    with open(path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 9 or parts[0].upper() != "SPEAKER":
                continue
            _, file_id, _, start, dur, *_ , speaker, _ , _ = parts
            start = float(start)
            dur = float(dur)
            ann[Segment(start, start + dur), speaker] = 1
    return ann

def main(ref_dir, hyp_dir):
    metric = DiarizationErrorRate()
    ref_paths = sorted(glob.glob(os.path.join(ref_dir, "*.rttm")))
    ders = []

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

        print(f"{fid}: DER = {der:.2%}")

    if ders:
        avg = sum(ders) / len(ders)
        print(f"\nAverage DER: {avg:.2%}")
    else:
        print("No files evaluated.")

if __name__ == "__main__":
    import sys

    if len(sys.argv) != 3:
        print("Usage: py src\\evaluate.py <ref_path> <hyp_path>")
        print("  - If paths are folders: evaluates all .rttm in ref folder")
        print("  - If paths are files  : evaluates that single pair")
        raise SystemExit(2)

    ref_path = sys.argv[1]
    hyp_path = sys.argv[2]

    # ✅ single-file mode
    if os.path.isfile(ref_path) and os.path.isfile(hyp_path):
        metric = DiarizationErrorRate()
        ref = load_rttm(ref_path)
        hyp = load_rttm(hyp_path)
        der = metric(ref, hyp)
        fid = os.path.splitext(os.path.basename(ref_path))[0]
        print(f"{fid}: DER = {der:.2%}")
        raise SystemExit(0)

    # ✅ folder mode (your existing behavior)
    main(ref_path, hyp_path)

