"""
validator.py — Gate-keep rPPG signal quality before HRV computation.

Checks:
  1. Minimum buffer length
  2. Signal is not flat / clipped
  3. SNR above threshold (via quick Welch estimate)
  4. Dominant frequency in physiological HR range
"""

import sys
import numpy as np

try:
    from scipy.signal import welch
except ImportError as exc:
    raise ImportError("[validator] scipy is required.") from exc


class SignalValidator:
    """Returns (ok: bool, reason: str)."""

    def __init__(self, config: dict, debug: bool = False):
        self.debug          = debug
        self.min_snr_db     = config.get("min_snr_db", 3.0)
        self.min_hr_bpm     = config.get("min_hr_bpm", 45)
        self.max_hr_bpm     = config.get("max_hr_bpm", 180)
        self.min_buf_sec    = config.get("min_buffer_seconds", 10)
        self.fps            = config.get("fps", 30)

    def check(self, signal: np.ndarray, fps: float) -> tuple[bool, str]:
        n = len(signal)

        # 1. Minimum duration
        min_samples = int(self.min_buf_sec * fps)
        if n < min_samples:
            return False, f"Buffer too short ({n} < {min_samples} samples)"

        # 2. Flat / near-zero signal
        std = signal.std()
        if std < 1e-5:
            return False, f"Signal is flat (std={std:.2e})"

        # 3. Clipping check
        p_low, p_high = np.percentile(signal, [1, 99])
        dynamic_range = p_high - p_low
        if dynamic_range < 1e-4:
            return False, f"Signal clipped or saturated (range={dynamic_range:.2e})"

        # 4. Dominant frequency in HR range
        nperseg = min(n, 512)
        try:
            freqs, psd = welch(signal, fs=fps, nperseg=nperseg)
        except Exception as exc:
            return False, f"Welch PSD failed: {exc}"

        hr_low  = self.min_hr_bpm / 60.0
        hr_high = self.max_hr_bpm / 60.0
        hr_idx  = (freqs >= hr_low) & (freqs <= hr_high)

        if not hr_idx.any():
            return False, "No frequency bins in HR range"

        dom_freq = freqs[psd.argmax()]
        if not (hr_low <= dom_freq <= hr_high):
            return False, (f"Dominant freq {dom_freq:.2f} Hz outside "
                           f"HR range [{hr_low:.2f}, {hr_high:.2f}] Hz")

        # 5. SNR check
        signal_power = psd[hr_idx].mean()
        noise_idx    = (freqs > hr_low * 0.5) & ~hr_idx
        if noise_idx.any():
            noise_power = psd[noise_idx].mean()
            snr_db = 10.0 * np.log10(signal_power / (noise_power + 1e-12))
            if self.debug:
                print(f"[validator] dom_freq={dom_freq:.2f} Hz  SNR={snr_db:.1f} dB")
            if snr_db < self.min_snr_db:
                return False, f"SNR too low ({snr_db:.1f} < {self.min_snr_db} dB)"

        return True, "OK"
