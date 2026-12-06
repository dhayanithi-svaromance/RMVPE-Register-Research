# RMVPE Register-Cliff Diagnosis, Multi-Rate F0 Correction & Hybrid pYIN

Empirical pitch-tracking study and upstream patches separated from [my Applio fork](https://github.com/dhayanithi-svaromance/Applio) to isolate original DSP/MIR research from upstream RVC code.

---

## 1. Research Summary

Neural F0 predictors trained primarily on vocal corpora fail systematically outside vocal registers—silently rewriting melodies on instruments (flute/bansuri, high violin, low bass) when used to drive neural vocoders such as RVC's NSF/RefineGAN. This repository documents four findings and their fixes:

1. **The ~1040 Hz High-Register Cliff (`patches/applio-rmvpe-high-register-full.patch`)**
   - **Finding:** On 2 s sine sweeps (16 kHz, `thred=0.03`), bundled `rmvpe.pt` tracks every tone in **700–1035 Hz** within $\pm 5\text{ cents}$, then drops to **0% correct frames from 1045 Hz to the 1998 Hz decode ceiling**, reporting $f/2$ (1045–1160, 1400–1600 Hz), $f/3$ (1200, 1950 Hz), or unvoiced (1800 Hz).
   - **Why thresholds cannot fix it:** Inspecting the 360-bin salience map reveals near-zero salience at the true fundamental bin above 1040 Hz ($0.001\text{–}0.003$ vs. $0.05\text{–}0.26$ at the subharmonic; $402\times$ margin at 1400 Hz).
   - **Root cause:** RMVPE (Wei et al., arXiv:2306.15412) is trained on vocal corpora (MIR-1K, MIR_ST500, Cmedia) whose upper pitch ceiling sits near $\text{C6} = 1046.5\text{ Hz}$ (consistent with `lars76/pitch-benchmark`: 96% vocal accuracy vs. 68.2% on NSynth instruments).
   - **Solution:** Multi-rate octave-down `soxr_vhq` resampling guides (half-speed and quarter-speed) used strictly to repair the octave class of the native 10 ms contour through a frequency-guarded 150-cent merge, with both `true_pitch` (training/full-gamut) and `fold` (compatibility for stock-trained vocoders) modes.

2. **Low-Register Weakness in Octaves 1–2 (`32–131 Hz`, `patches/rmvpe-guide-v2-full.patch`)**
   - **Finding:** Stock RMVPE drops to ~5% recall in octave 1 and ~74% accuracy in octave 2 on chromatic sweeps.
   - **Solution:** Dual-rate speed-up guides ($2\times$ and $4\times$) gated by three independent checks (dual-rate guide agreement, guide stability, and an original-audio harmonic-comb test measuring $> 4.6 \times 10^5$ on real tones vs. $< 1.7 \times 10^3$ on noise) plus safe short-slice padding.

3. **48 kHz pYIN Predictor & `hybrid[rmvpe+pyin]` Combiner (`patches/pyin-and-hybrid.patch`, `tests/test_pyin.py`)**
   - **Design:** Upsamples to 48 kHz (fixing $>2\text{ kHz}$ subharmonic errors), gates voicing on YIN's cumulative-mean normalized difference minimum ($\le 0.2$; measured $0.001\text{–}0.003$ on tones vs. $0.58\text{–}1.49$ on noise), and implements `hybrid[...]` per-frame consensus with pYIN voicing authority to preserve RMVPE transition sharpness while suppressing breath-band hallucinations ($0.000$ vs. $0.775$ stock RMVPE).

4. **RefineGAN Unvoiced-Rest Fix (`patches/refinegan-unvoiced-fix.patch`)**
   - Eliminates unvoiced noise hallucination during musical rests inside `SineGenerator`.

---

## 2. Visual Evidence (`figures/`)

| Figure | What it shows |
|---|---|
| `figures/boundary_plot_960_1998.png` | Stock RMVPE register cliff across 960–1998 Hz sine sweep |
| `figures/verify_mechanism_panels.png` | Sweep cliff, padding ablation, and ground-truth spectrum |
| `figures/methods_dt3_tail_overlay.png` | Corrected vs. stock vs. ground truth $f_0$ on high-register flute audio |
| `figures/dt3_pipeline_f0_zoom_tail.png` | End-to-end RVC pipeline pitch tracking zoom |
| `figures/f0_overlay_turbo.png` | Multi-method $f_0$ contour comparison |
| `figures/violin_register_histogram.png` | Harmonic shift of the effective cliff on bowed-string audio (~1150 Hz) |

![RMVPE register cliff sine sweep](figures/boundary_plot_960_1998.png)
![Corrected vs stock F0 overlay](figures/methods_dt3_tail_overlay.png)

---

## 3. Repository Layout & Reproduction

```text
patches/
  0001-rmvpe-high-register-fix.patch        # initial high-register PR patch
  0002-move-rmvpe-knobs-to-config.patch     # config-driven knob refactoring
  applio-rmvpe-high-register-full.patch     # combined PR patch against IAHispano/Applio
  rmvpe-guide-v2-full.patch                 # high + low register + quarter-speed guide diffs
  pyin-and-hybrid.patch                     # 48 kHz pYIN + hybrid[...] consensus combiner
  refinegan-unvoiced-fix.patch              # SineGenerator rest noise fix
figures/                                    # measured verification plots
tests/test_pyin.py                          # unit & contract tests for pYIN + hybrid combiner
benchmarks/sine_sweep_diagnostic.py         # reproducible 700-1998 Hz cliff sweep
```

To run the unit tests against an Applio checkout or run the synthetic cliff sweep:

```bash
pytest tests/test_pyin.py
python benchmarks/sine_sweep_diagnostic.py --applio-dir /path/to/Applio --model /path/to/rmvpe.pt
```

## References

- Wei, H., Cao, X., Dan, T., & Chen, Y. (2023). *RMVPE: A Robust Model for Vocal Pitch Estimation in Polyphonic Music*. Interspeech / arXiv:2306.15412.
- Mauch, M., & Dixon, S. (2014). *pYIN: A Fundamental Frequency Estimator Using Probabilistic Threshold Distributions*. IEEE ICASSP.
- `lars76/pitch-benchmark` — Cross-dataset evaluation showing RMVPE vocal vs. NSynth instrument accuracy gap.
