"""
camera.py — Lightweight camera reader for RPi Camera v2 via Picamera2
Falls back to OpenCV VideoCapture for testing on a desktop.
"""

import sys
import time
import numpy as np

try:
    from picamera2 import Picamera2
    _PICAMERA2_AVAILABLE = True
except ImportError:
    _PICAMERA2_AVAILABLE = False

try:
    import cv2
    _CV2_AVAILABLE = True
except ImportError:
    _CV2_AVAILABLE = False


class CameraReader:
    """
    Unified camera interface.
    Priority: Picamera2 → OpenCV VideoCapture → error
    """

    def __init__(self, config: dict, debug: bool = False):
        self.fps    = config["fps"]
        self.width  = config["frame_width"]
        self.height = config["frame_height"]
        self.debug  = debug

        self._cam    = None
        self._backend = None

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def start(self):
        if _PICAMERA2_AVAILABLE:
            self._start_picamera2()
        elif _CV2_AVAILABLE:
            print("[camera] picamera2 not found — falling back to OpenCV VideoCapture.")
            self._start_opencv()
        else:
            raise RuntimeError("[camera] Neither picamera2 nor opencv-python is installed.")

    def stop(self):
        try:
            if self._backend == "picamera2":
                self._cam.stop()
                if self.debug:
                    print("[camera] Picamera2 stopped.")
            elif self._backend == "opencv":
                self._cam.release()
                if self.debug:
                    print("[camera] OpenCV capture released.")
        except Exception as exc:
            print(f"[camera] Error during stop: {exc}", file=sys.stderr)

    # ── Frame read ────────────────────────────────────────────────────────────

    def read(self) -> np.ndarray | None:
        """Return BGR uint8 frame or None on failure."""
        try:
            if self._backend == "picamera2":
                return self._read_picamera2()
            elif self._backend == "opencv":
                return self._read_opencv()
        except Exception as exc:
            print(f"[camera] Frame read error: {exc}", file=sys.stderr)
            return None

    # ── Picamera2 back-end ────────────────────────────────────────────────────

    def _start_picamera2(self):
        print("[camera] Initialising Picamera2…")
        try:
            self._cam = Picamera2()
            cfg = self._cam.create_video_configuration(
                main={"size": (self.width, self.height), "format": "BGR888"},
                controls={"FrameRate": float(self.fps)},
            )
            self._cam.configure(cfg)
            self._cam.start()
            self._backend = "picamera2"
            time.sleep(0.5)          # warm-up
            print(f"[camera] Picamera2 ready @ {self.width}×{self.height} {self.fps}fps")
        except Exception as exc:
            print(f"[camera] Picamera2 init failed: {exc}", file=sys.stderr)
            if _CV2_AVAILABLE:
                print("[camera] Falling back to OpenCV.")
                self._start_opencv()
            else:
                raise

    def _read_picamera2(self) -> np.ndarray | None:
        frame = self._cam.capture_array("main")
        if frame is None or frame.size == 0:
            print("[camera] Picamera2 returned empty array.", file=sys.stderr)
            return None
        # Picamera2 with BGR888 gives H×W×3 BGR — consistent with OpenCV
        return frame

    # ── OpenCV back-end ───────────────────────────────────────────────────────

    def _start_opencv(self):
        print("[camera] Opening OpenCV VideoCapture(0)…")
        self._cam = cv2.VideoCapture(0)
        if not self._cam.isOpened():
            raise RuntimeError("[camera] Cannot open camera via OpenCV.")
        self._cam.set(cv2.CAP_PROP_FRAME_WIDTH,  self.width)
        self._cam.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self._cam.set(cv2.CAP_PROP_FPS,          self.fps)
        self._backend = "opencv"
        print(f"[camera] OpenCV capture ready @ {self.width}×{self.height} {self.fps}fps")

    def _read_opencv(self) -> np.ndarray | None:
        ret, frame = self._cam.read()
        if not ret or frame is None:
            print("[camera] OpenCV read failed.", file=sys.stderr)
            return None
        return frame
