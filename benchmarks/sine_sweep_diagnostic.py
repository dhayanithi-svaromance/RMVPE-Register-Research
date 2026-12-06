"""Reproducible synthetic sine & harmonic sweep for RMVPE register-cliff diagnosis.

Generates 2-second test tones at 16 kHz across 700–1998 Hz and evaluates any
RMVPE0Predictor checkpoint from a local Applio/RVC checkout.

Usage:
    python benchmarks/sine_sweep_diagnostic.py --applio-dir /path/to/Applio --model /path/to/rmvpe.pt
"""

import argparse
import sys
import numpy as np


def make_tone(freq_hz, duration_s=2.0, sr=16000, amp=0.5, h2_db=None):
    t = np.arange(int(duration_s * sr)) / sr
    y = amp * np.sin(2.0 * np.pi * freq_hz * t)
    if h2_db is not None:
        h2_amp = amp * (10.0 ** (h2_db / 20.0))
        y = y + h2_amp * np.sin(2.0 * np.pi * 2.0 * freq_hz * t)
    return y.astype(np.float32)


def evaluate_sweep(predictor, freqs, thred=0.03, h2_db=None):
    results = []
    for f in freqs:
        y = make_tone(f, h2_db=h2_db)
        f0 = predictor.infer_from_audio(y, thred=thred)
        voiced = f0[f0 > 0]
        if len(voiced) == 0:
            med = 0.0
            acc50 = 0.0
        else:
            med = float(np.median(voiced))
            cents = np.abs(1200.0 * np.log2(voiced / f))
            acc50 = float(np.mean(cents <= 50.0))
        results.append({"target_hz": float(f), "median_f0": round(med, 2), "acc_50c": round(acc50, 4)})
    return results


def main():
    parser = argparse.ArgumentParser(description="Diagnose RMVPE high-register octave cliff")
    parser.add_argument("--applio-dir", required=True, help="Path to Applio repo root")
    parser.add_argument("--model", required=True, help="Path to rmvpe.pt")
    parser.add_argument("--thred", type=float, default=0.03)
    parser.add_argument("--h2-db", type=float, default=None, help="Optional 2nd harmonic level in dB")
    args = parser.parse_args()

    sys.path.insert(0, args.applio_dir)
    from rvc.lib.predictors.RMVPE import RMVPE0Predictor

    pred = RMVPE0Predictor(args.model, device="cpu")
    freqs = list(range(700, 1100, 20)) + list(range(1100, 2000, 50))
    rows = evaluate_sweep(pred, freqs, thred=args.thred, h2_db=args.h2_db)
    for r in rows:
        print(f"{r['target_hz']:6.1f} Hz -> median {r['median_f0']:7.2f} Hz | within 50c: {r['acc_50c']:5.1%}")


if __name__ == "__main__":
    main()
