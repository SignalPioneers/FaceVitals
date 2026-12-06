"""
enhanced_session.py - glue between facevitals_app.py and the facevitals_enhancements package.

Keep this file NEXT TO facevitals_app.py.  The package folder `facevitals_enhancements/`
(skin_tone.py, occlusion.py, lighting.py, resolution.py, pipeline.py, _common.py, __init__.py)
must also sit next to facevitals_app.py.

This module never raises on import.  If the package is missing or broken, AVAILABLE is False,
IMPORT_ERROR says why, and the app keeps running with its original POS + CHROM path.
"""
import os
import sys
from types import SimpleNamespace

import cv2
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

try:
    from facevitals_enhancements import (
        EnhancedFrontEnd, FaceRoiBuilder, FaceUpscaler, LightingCompensator,
        configure_capture, lock_auto_controls,
    )
    AVAILABLE = True
    IMPORT_ERROR = ""
except Exception as _error:  # missing folder, missing _common.py, version problems ...
    AVAILABLE = False
    IMPORT_ERROR = f"{type(_error).__name__}: {_error}"

# ------------------------------------------------------------------ settings
# Names used inside the enhancement package for the app's three regions.
ROI_KEYS = {"Forehead": "forehead", "Left Cheek": "left_cheek", "Right Cheek": "right_cheek"}

UPDATE_SECONDS = 1.0        # how often the enhanced BPM is recomputed
STALE_SECONDS = 2.0         # no fresh ROI data for this long -> stop re-estimating
HOLD_SECONDS = 5.0          # keep showing the last enhanced result this long after data stops
DIM_FRAME_LUMA = 90.0       # mean frame brightness (0-255) below which the face detector gets a boosted copy

CSV_COLUMNS = [
    "Enhanced_BPM", "Enhanced_Raw_BPM", "Enhanced_Method", "Enhanced_SNR_dB",
    "Enhanced_Confidence", "Enhanced_Usable", "Skin_Tone_Category", "Skin_Tone_ITA",
    "Lighting_Level", "Lighting_Quality", "Occlusion_Message", "Enhanced_Hints",
]


def empty_csv_fields():
    return {name: None for name in CSV_COLUMNS}


# ------------------------------------------------------------------ detector help for dim rooms
def needs_detection_boost(frame_bgr, threshold=DIM_FRAME_LUMA):
    """True when the whole frame is dim enough that the face detector may struggle."""
    if not AVAILABLE:
        return False
    small = cv2.resize(frame_bgr, (160, 90), interpolation=cv2.INTER_AREA)
    return float(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).mean()) < threshold


def boost_for_detection(frame_bgr):
    """Brightened COPY for the face detector only. The pulse is always measured on the original frame."""
    return LightingCompensator.enhance_for_detection(frame_bgr)


# ------------------------------------------------------------------ webcam helpers
def open_camera_settings(cap, width=1280, height=720, fps=30.0, lock_auto=True):
    """
    Ask for MJPG HD at 30 fps, then (optionally) freeze auto-exposure / white balance once they have settled.
    Returns (log_dict, short_text). Best effort: many drivers ignore some of these requests.
    """
    log = dict(configure_capture(cap, width, height, fps, "MJPG"))
    if lock_auto:
        log["lock"] = lock_auto_controls(cap)
    text = (f"{int(log.get('width', 0))}x{int(log.get('height', 0))} "
            f"{str(log.get('fourcc', '')).strip() or '?'} "
            f"{float(log.get('fps_reported', 0) or 0):.0f}fps")
    return log, text


def restore_auto_controls(cap):
    """Give auto-exposure / auto-white-balance back to the driver when the session ends (best effort)."""
    try:
        try:
            backend = str(cap.getBackendName()).upper()
        except Exception:
            backend = ""
        cap.set(cv2.CAP_PROP_AUTO_WB, 1)
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 3 if backend.startswith("V4L2") else 0.75)
    except Exception:
        pass


# ------------------------------------------------------------------ the session object
class EnhancedSession:
    """One measurement session = one EnhancedFrontEnd. Create a new one for every start / upload."""

    def __init__(self):
        if not AVAILABLE:
            raise RuntimeError(IMPORT_ERROR)
        self.fe = EnhancedFrontEnd(roi_names=tuple(ROI_KEYS.values()))
        self.builder = FaceRoiBuilder()
        # Detector-only upscaling; physiological RGB is always measured on original frames.
        self.face_upscaler = FaceUpscaler(target_face_px=192, max_scale=4.0, margin=0.35)
        self._last_face_bbox = None
        self._missed_face_frames = 0
        self._frames_since_full_scan = 0
        self.summary = None
        self.error = None
        self._summary_t = -1e9
        self._last_update_t = -1e9

    # ---------------------------------------------------------- detector upscaling
    def prepare_detection_frame(self, detector_frame):
        """Prepare a padded, enlarged crop from the previous face box for MediaPipe.

        The first frame is scanned full-frame. Periodic full-frame scans and crop-miss
        recovery prevent the detector from becoming permanently locked to a stale crop.
        The returned transform maps detector coordinates back to the original frame.
        """
        height, width = detector_frame.shape[:2]
        force_full = (
            self._last_face_bbox is None
            or self._missed_face_frames >= 2
            or self._frames_since_full_scan >= 44
        )
        if force_full:
            self._frames_since_full_scan = 0
            return detector_frame, FaceUpscaler.Transform(1.0, 0, 0)

        x0, y0, x1, y1 = self._last_face_bbox
        crop, transform = self.face_upscaler.prepare(
            detector_frame, (x0, y0, x1 - x0, y1 - y0)
        )
        self._frames_since_full_scan += 1
        return crop, transform

    @staticmethod
    def map_detection_landmarks(landmarks, transform, detector_shape, frame_shape):
        """Map MediaPipe crop landmarks into original-frame normalized coordinates."""
        detector_h, detector_w = detector_shape[:2]
        frame_h, frame_w = frame_shape[:2]
        mapped = []
        for point in landmarks:
            xy = np.array([[float(point.x) * detector_w,
                            float(point.y) * detector_h]], dtype=float)
            original_xy = transform.to_original(xy)[0]
            values = {
                "x": float(np.clip(original_xy[0] / frame_w, 0.0, 1.0)),
                "y": float(np.clip(original_xy[1] / frame_h, 0.0, 1.0)),
                "z": float(getattr(point, "z", 0.0)) * detector_w
                     / max(transform.scale, 1e-9) / frame_w,
            }
            for attr in ("visibility", "presence"):
                value = getattr(point, attr, None)
                if value is not None:
                    values[attr] = float(value)
            mapped.append(SimpleNamespace(**values))
        return mapped

    def update_face_detection(self, face_bbox):
        """Update the crop tracker with an original-frame (x0, y0, x1, y1) box."""
        if face_bbox is None:
            self._missed_face_frames += 1
            if self._missed_face_frames >= 4:
                self._last_face_bbox = None
            return
        x0, y0, x1, y1 = (int(v) for v in face_bbox)
        if x1 <= x0 or y1 <= y0:
            self.update_face_detection(None)
            return
        self._last_face_bbox = (x0, y0, x1, y1)
        self._missed_face_frames = 0

    # ---------------------------------------------------------- per frame
    def process(self, clean_frame_bgr, t, region_boxes, face_bbox, landmarks=None):
        """
        clean_frame_bgr : the camera frame BEFORE the app draws boxes or text on it.
        t               : real timestamp in seconds.
        region_boxes    : {"Forehead": (x1, y1, x2, y2), "Left Cheek": ..., "Right Cheek": ...}
                          (the rectangles the app already computes; None/missing = region not found)
        face_bbox       : (x_min, y_min, x_max, y_max) of the face.
        landmarks       : MediaPipe landmark list (optional; improves mask / sunglasses detection).
        """
        polys = {}
        for region, box in (region_boxes or {}).items():
            key = ROI_KEYS.get(region)
            if key is None or box is None:
                continue
            x1, y1, x2, y2 = box
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            polys[key] = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=float)
        if not polys:
            return None
        fx0, fy0, fx1, fy1 = face_bbox
        face_box = (float(fx0), float(fy0), float(fx1 - fx0), float(fy1 - fy0))
        polys.update(self._extra_polygons(landmarks, clean_frame_bgr.shape, face_box))
        try:
            return self.fe.process(clean_frame_bgr, float(t), roi_polygons=polys, face_box=face_box)
        except Exception as error:
            self._remember(error)
            return None

    def _extra_polygons(self, landmarks, frame_shape, face_box):
        """eye_band + lower_face polygons: they let the occlusion module spot sunglasses and masks."""
        polys = None
        if landmarks is not None:
            try:
                h, w = frame_shape[:2]
                pts = np.array([[p.x * w, p.y * h] for p in landmarks[:468]], dtype=float)
                if pts.shape == (468, 2) and np.isfinite(pts).all():
                    polys = self.builder.from_landmarks(pts)
            except Exception:
                polys = None
        if polys is None:
            polys = self.builder.from_face_box(face_box)
        extra = {}
        for name in ("eye_band", "lower_face"):
            poly = np.asarray(polys.get(name), dtype=float) if polys.get(name) is not None else None
            if poly is not None and poly.shape == (4, 2) and np.isfinite(poly).all():
                extra[name] = poly
        return extra

    # ---------------------------------------------------------- per second
    def estimate(self, t):
        """Recompute the enhanced BPM about once per UPDATE_SECONDS. Returns the latest summary or None."""
        t = float(t)
        if t - self._last_update_t >= UPDATE_SECONDS:
            self._last_update_t = t
            buf = self.fe.buf
            if buf and (t - buf[-1]["t"]) <= STALE_SECONDS:
                try:
                    summary = self.fe.estimate_hr()
                except Exception as error:
                    self._remember(error)
                    summary = None
                if summary is not None:
                    self.summary, self._summary_t = summary, t
        if self.summary is not None and (t - self._summary_t) > HOLD_SECONDS:
            self.summary = None
        return self.summary

    # ---------------------------------------------------------- reading results
    def usable(self):
        s = self.summary
        return (s is not None and s.bpm is not None and np.isfinite(s.bpm)
                and s.confidence >= self.fe.tracker.conf_min)

    def hints(self, limit=2):
        info = self.fe.last_info
        msgs = list(info.messages) if info is not None else []
        if self.summary is not None:
            msgs += [m for m in self.summary.messages if m not in msgs]
        return msgs[:limit]

    def ui_line(self):
        s = self.summary
        info = self.fe.last_info
        tone = info.tone.category if info is not None else "unknown"
        if s is None or s.bpm is None:
            return f"Enhanced: collecting signal... | skin tone: {tone}"
        flag = "" if self.usable() else " (weak)"
        return (f"Enhanced: {s.bpm:.1f} BPM{flag} | {s.method} | SNR {s.snr_db:.1f} dB | "
                f"conf {s.confidence:.2f} | tone: {tone}")

    def csv_fields(self):
        row = empty_csv_fields()
        s, info = self.summary, self.fe.last_info
        if s is not None:
            row["Enhanced_BPM"] = None if s.bpm is None else float(s.bpm)
            row["Enhanced_Raw_BPM"] = float(s.raw_bpm) if np.isfinite(s.raw_bpm) else None
            row["Enhanced_Method"] = s.method
            row["Enhanced_SNR_dB"] = float(s.snr_db)
            row["Enhanced_Confidence"] = float(s.confidence)
            row["Enhanced_Usable"] = bool(self.usable())
        if info is not None:
            row["Skin_Tone_Category"] = info.tone.category
            row["Skin_Tone_ITA"] = float(info.tone.ita) if np.isfinite(info.tone.ita) else None
            row["Lighting_Level"] = info.lighting.level
            row["Lighting_Quality"] = float(info.lighting.quality)
            row["Occlusion_Message"] = info.occlusion.message
        row["Enhanced_Hints"] = " | ".join(self.hints(limit=3))
        return row

    def _remember(self, error):
        text = f"{type(error).__name__}: {error}"
        if text != self.error:
            self.error = text
            print(f"[FaceVitals] enhancement error: {text}")