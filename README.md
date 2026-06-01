# rPPG-HRV — Heart Rate Variability via Camera (RPi 5)

Remote photoplethysmography (rPPG) pipeline for Raspberry Pi 5 + Camera v2.
Runs alongside PERCLOS and other algorithms; designed for low memory footprint.

---

## Architecture

```
hrv_rppg.py          ← main pipeline / CLI entry point
camera.py            ← Picamera2 / OpenCV abstraction
face_detector.py     ← Haar cascade + optional dlib landmarks
roi_extractor.py     ← forehead + cheek ROI extraction, motion & illumination rejection
signal_processor.py  ← CHROM / POS rPPG extraction + Butterworth bandpass
hrv_calculator.py    ← peak detection, RR intervals, time + frequency domain HRV
validator.py         ← SNR / physiological range gate-keeping
requirements.txt
models/              ← (optional) dlib .dat files
```

---

## Robustness features

| Threat                | Mitigation                                              |
|-----------------------|---------------------------------------------------------|
| Head movement         | Frame-differencing motion score → frame discard         |
| Lighting flicker      | Relative luminance change → frame discard               |
| Specular reflection   | CHROM/POS decompose RGB orthogonal to skin reflection   |
| Ectopic beats         | RR outlier removal (>20% deviation from median)         |
| Impossible HR         | RR physiological range filter (45–180 bpm)              |
| Low SNR               | Welch PSD SNR check before HRV output                   |
| Skin tone variation   | POS method normalises by per-channel mean               |

---

## Install

```bash
# On RPi OS Bookworm, picamera2 is pre-installed.
pip install numpy scipy opencv-python-headless --break-system-packages

# Optional: dlib (heavier, ~100 MB compiled)
pip install dlib --break-system-packages
# Download 5-point landmark model:
mkdir models
wget -P models/ \
  http://dlib.net/files/shape_predictor_5_face_landmarks.dat.bz2
bunzip2 models/shape_predictor_5_face_landmarks.dat.bz2
```

---

## Usage

```bash
# Default (CHROM, 30 fps)
python hrv_rppg.py

# Debug mode — verbose per-frame output
python hrv_rppg.py --debug

# Use POS method at 25 fps
python hrv_rppg.py --method pos --fps 25
```

---

## Integrating with other modules (PERCLOS, etc.)

Import `SignalProcessor` and `HRVCalculator` directly:

```python
from signal_processor import SignalProcessor
from hrv_calculator import HRVCalculator

sp = SignalProcessor(config)
hc = HRVCalculator(config)

# In your frame loop:
sp.push(roi_rgb)          # push each frame's mean RGB

# Periodically:
sig, ts = sp.extract_rppg()
metrics = hc.compute(sig, config["fps"])
```

---

## Memory footprint estimate (RPi 5, 1 GB)

| Component           | Approx. RAM  |
|---------------------|--------------|
| Python interpreter  | ~25 MB       |
| NumPy + SciPy       | ~60 MB       |
| OpenCV              | ~40 MB       |
| 30 s RGB buffer     | < 1 MB       |
| Haar cascade        | ~1.5 MB      |
| **Total (no dlib)** | **~130 MB**  |
| dlib (optional)     | +~80 MB      |

Leaves ample headroom alongside PERCLOS (typically 50–100 MB for OpenCV-based).

---

## Output (every 5 seconds)

```
─── HRV Report ───────────────────────────────
  HR (mean)   : 72.4 bpm
  SDNN        : 48.3 ms
  RMSSD       : 39.1 ms
  pNN50       : 18.5 %
  LF/HF ratio : 1.842
  SNR         : 7.3 dB
──────────────────────────────────────────────
```

---

## References

- de Haan & Jeanne (2013). *Robust Pulse Rate From Chrominance-Based rPPG.* IEEE TBME.
- Wang et al. (2017). *Algorithmic principles of remote-PPG.* IEEE TBME.
- Task Force of ESC/NASPE (1996). *Heart rate variability: Standards of measurement.* Eur Heart J.
