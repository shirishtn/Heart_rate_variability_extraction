"""
hrv_rppg.py — Main entry point for rPPG-based Heart Rate Variability estimation
Target: Raspberry Pi 5 (1GB RAM), RPi Camera v2
Technique: CHROM (de Haan & Jeanne, 2013) — motion+illumination robust
Author: generated for embedded use
"""

from __future__ import annotations
import time
import sys
import signal
import argparse

import numpy as np

from camera import CameraReader
from face_detector import FaceDetector
from roi_extractor import ROIExtractor
from signal_processor import SignalProcessor
from hrv_calculator import HRVCalculator
from validator import SignalValidator


# ── Configuration ─────────────────────────────────────────────────────────────

CONFIG = {
    # Camera
    "fps": 30,
    "frame_width": 640,
    "frame_height": 480,

    # Signal buffer (seconds of data kept in memory)
    "buffer_seconds": 30,

    # rPPG
    "rppg_method": "chrom",          # 'chrom' | 'pos'
    "bandpass_low": 0.7,             # Hz  (~42 bpm)
    "bandpass_high": 3.5,            # Hz  (~210 bpm)
    "bandpass_order": 4,

    # Motion rejection
    "motion_threshold": 0.15,        # normalised optical-flow magnitude
    "illumination_threshold": 0.20,  # relative frame luminance change

    # Validation
    "min_snr_db": 3.0,
    "min_hr_bpm": 45,
    "max_hr_bpm": 180,
    "min_buffer_seconds": 10,        # minimum data before computing HRV

    # HRV output interval (seconds)
    "output_interval": 5,
}

# ── Graceful shutdown ──────────────────────────────────────────────────────────

_running = True

def _signal_handler(sig, frame):
    global _running
    print("\n[main] Shutdown signal received. Stopping…")
    _running = False

signal.signal(signal.SIGINT, _signal_handler)
signal.signal(signal.SIGTERM, _signal_handler)


# ── Pipeline ──────────────────────────────────────────────────────────────────

def run(config: dict, debug: bool = False):
    print("[main] Initialising rPPG-HRV pipeline…")

    camera       = CameraReader(config, debug=debug)
    face_det     = FaceDetector(debug=debug)
    roi_ext      = ROIExtractor(debug=debug)
    sig_proc     = SignalProcessor(config, debug=debug)
    hrv_calc     = HRVCalculator(config, debug=debug)
    validator    = SignalValidator(config, debug=debug)

    camera.start()

    last_output_time = time.time()

    try:
        while _running:
            # 1. Grab frame
            frame = camera.read()
            if frame is None:
                if debug:
                    print("[main] Empty frame, skipping…")
                continue

            # 2. Detect face + landmarks
            face_bbox, landmarks = face_det.detect(frame)
            if face_bbox is None:
                if debug:
                    print("[main] No face detected, skipping frame.")
                continue

            # 3. Extract forehead / cheek ROI mean RGB
            roi_rgb, motion_flag, illum_flag = roi_ext.extract(
                frame, face_bbox, landmarks
            )
            if roi_rgb is None:
                continue

            if motion_flag:
                if debug:
                    print("[main] Motion artefact — frame discarded.")
                continue

            if illum_flag:
                if debug:
                    print("[main] Illumination artefact — frame discarded.")
                continue

            # 4. Append RGB sample to signal buffer
            sig_proc.push(roi_rgb)

            # 5. Periodic HRV output
            now = time.time()
            if now - last_output_time < config["output_interval"]:
                continue

            last_output_time = now

            # 6. Extract rPPG signal
            rppg_signal, timestamps = sig_proc.extract_rppg()
            if rppg_signal is None:
                print("[main] Insufficient data for HRV computation.")
                continue

            # 7. Validate signal quality
            ok, reason = validator.check(rppg_signal, config["fps"])
            if not ok:
                print(f"[main] Signal rejected: {reason}")
                continue

            # 8. Compute HRV metrics
            hrv_metrics = hrv_calc.compute(rppg_signal, config["fps"])
            if hrv_metrics is None:
                print("[main] HRV computation failed.")
                continue

            # 9. Print results
            _print_results(hrv_metrics)

    except Exception as exc:
        print(f"[main] Unhandled exception: {exc}", file=sys.stderr)
        raise
    finally:
        camera.stop()
        print("[main] Camera released. Pipeline stopped.")


def _print_results(m: dict):
    print("\n─── HRV Report ───────────────────────────────")
    print(f"  HR (mean)   : {m.get('hr_bpm', float('nan')):.1f} bpm")
    print(f"  SDNN        : {m.get('sdnn_ms', float('nan')):.1f} ms")
    print(f"  RMSSD       : {m.get('rmssd_ms', float('nan')):.1f} ms")
    print(f"  pNN50       : {m.get('pnn50_pct', float('nan')):.1f} %")
    print(f"  LF/HF ratio : {m.get('lf_hf', float('nan')):.3f}")
    print(f"  SNR         : {m.get('snr_db', float('nan')):.1f} dB")
    print("──────────────────────────────────────────────\n")


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="rPPG HRV estimator for RPi")
    parser.add_argument("--debug", action="store_true", help="Verbose debug output")
    parser.add_argument("--fps", type=int, default=CONFIG["fps"])
    parser.add_argument("--method", choices=["chrom", "pos"], default=CONFIG["rppg_method"])
    args = parser.parse_args()

    CONFIG["fps"] = args.fps
    CONFIG["rppg_method"] = args.method

    run(CONFIG, debug=args.debug)
