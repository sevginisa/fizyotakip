"""
pose_vision.py  -  MediaPipe poz tahmini + ekrana çizim
=======================================================

* PoseEstimator : BGR kareden 33 vücut noktası (piksel) çıkarır.
                  MediaPipe Tasks "PoseLandmarker" (BlazePose) kullanır.
* draw_overlay  : iskelet, açı, sayaç ve Türkçe uyarıları kareye çizer.

Not: cv2.putText Türkçe karakterleri (ğ, ş, ı, ö, ü, ç) çizemediği için
yazılar Pillow ile çizilir.
"""

from __future__ import annotations

import os
import time
import urllib.request
from typing import List, Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from exercise_core import MESSAGES, SKELETON, FrameResult, Landmark

MODEL_URLS = {
    "lite": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    "full": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
}
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")


def ensure_model(variant: str = "lite") -> str:
    """Modeli (yoksa) indirir ve dosya yolunu döndürür."""
    os.makedirs(MODEL_DIR, exist_ok=True)
    path = os.path.join(MODEL_DIR, f"pose_landmarker_{variant}.task")
    if not os.path.exists(path):
        print(f"Model indiriliyor: {variant} ...")
        urllib.request.urlretrieve(MODEL_URLS[variant], path)
    return path


class PoseEstimator:
    """MediaPipe PoseLandmarker sarmalayıcısı (VIDEO modu)."""

    def __init__(self, variant: str = "lite", min_conf: float = 0.5):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self._mp = mp
        # Modeli dosya yolu yerine BAYT olarak veriyoruz: Windows'ta yolda Türkçe
        # karakter (ör. "Masaüstü") olunca MediaPipe model dosyasını açamıyor.
        with open(ensure_model(variant), "rb") as f:
            model_bytes = f.read()
        opts = vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_buffer=model_bytes),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=min_conf,
            min_pose_presence_confidence=min_conf,
            min_tracking_confidence=min_conf,
        )
        self._lm = vision.PoseLandmarker.create_from_options(opts)
        self._last_ts = -1

    def process(self, bgr: np.ndarray, ts_ms: int) -> Optional[List[Landmark]]:
        """BGR kare -> 33 nokta (x_px, y_px, görünürlük) ya da None."""
        ts_ms = max(int(ts_ms), self._last_ts + 1)   # zaman damgası artmalı
        self._last_ts = ts_ms
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)    # MediaPipe RGB bekler
        img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        res = self._lm.detect_for_video(img, ts_ms)
        if not res.pose_landmarks:
            return None
        out = []
        for l in res.pose_landmarks[0]:
            v = l.visibility if l.visibility is not None else 1.0
            out.append((l.x * w, l.y * h, float(v)))
        return out

    def close(self):
        self._lm.close()


# --------------------------------------------------------------------------
# Kamera açma (Windows'ta siyah görüntü sorununa karşı)
# --------------------------------------------------------------------------
def open_camera(src="0", verbose=False):
    """Kamerayı açar. Sayı ise (0, 1...) farklı arka uçları dener ve SİYAH OLMAYAN
    görüntü vereni seçer. Bazı dizüstülerde DirectShow siyah kare döndürür.

    Döndürür: (cap, bilgi_metni, siyah_mi)
    """
    src = str(src).strip()
    if not src.isdigit():                       # IP kamera / video dosyası
        cap = cv2.VideoCapture(src)
        return cap, f"kaynak: {src}", False

    idx = int(src)
    if os.name == "nt":
        backends = [("MSMF", cv2.CAP_MSMF), ("DSHOW", cv2.CAP_DSHOW), ("ANY", cv2.CAP_ANY)]
    else:
        backends = [("ANY", cv2.CAP_ANY)]
    fallback = None
    for name, be in backends:
        cap = cv2.VideoCapture(idx, be)
        if not cap.isOpened():
            if verbose:
                print(f"    {name}: açılamadı")
            continue
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        best = 0.0
        for _ in range(40):                     # kameranın ısınması için birkaç kare bekle
            ok, fr = cap.read()
            if ok and fr is not None:
                best = max(best, float(fr.mean()))
                if best > 8:
                    break
            time.sleep(0.03)
        if verbose:
            print(f"    {name}: açıldı, ortalama parlaklık {best:.1f}")
        if best > 8:
            if fallback:
                fallback[0].release()
            return cap, f"kamera {idx} ({name})", False
        if fallback is None:
            fallback = (cap, name)
        else:
            cap.release()
    if fallback:
        return fallback[0], f"kamera {idx} ({fallback[1]})", True
    return cv2.VideoCapture(idx), f"kamera {idx}", True


# --------------------------------------------------------------------------
# Çizim
# --------------------------------------------------------------------------
_FONT_CACHE = {}
_FONT_CANDIDATES = [
    "DejaVuSans-Bold.ttf", "DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/arial.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/Library/Fonts/Arial.ttf",
]


def _font(size: int):
    if size in _FONT_CACHE:
        return _FONT_CACHE[size]
    f = None
    for c in _FONT_CANDIDATES:
        try:
            f = ImageFont.truetype(c, size)
            break
        except OSError:
            continue
    if f is None:
        try:
            f = ImageFont.load_default(size=size)
        except TypeError:
            f = ImageFont.load_default()
    _FONT_CACHE[size] = f
    return f


GREEN = (60, 200, 90)
RED = (40, 60, 230)      # BGR
YELLOW = (0, 210, 255)


def draw_skeleton(img: np.ndarray, lms: Optional[List[Landmark]], bad: bool):
    if not lms:
        return
    color = RED if bad else GREEN
    for a, b in SKELETON:
        if lms[a][2] > 0.5 and lms[b][2] > 0.5:
            cv2.line(img, (int(lms[a][0]), int(lms[a][1])), (int(lms[b][0]), int(lms[b][1])),
                     color, 3, cv2.LINE_AA)
    for i in set(sum(SKELETON, ())):
        if lms[i][2] > 0.5:
            cv2.circle(img, (int(lms[i][0]), int(lms[i][1])), 5, (255, 255, 255), -1, cv2.LINE_AA)


def draw_overlay(img: np.ndarray, lms, res: FrameResult, ex_name: str,
                 target_reps: int, target_sets: int) -> np.ndarray:
    """Kareye iskelet + bilgi paneli çizer. img yerinde değişir ve döndürülür."""
    h, w = img.shape[:2]
    draw_skeleton(img, lms, bad=bool(res.live_errors))

    # yarı saydam üst panel
    panel_h = max(70, h // 6)
    roi = img[0:panel_h, 0:w]
    img[0:panel_h, 0:w] = cv2.addWeighted(roi, 0.35, np.zeros_like(roi), 0.65, 0)

    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    s = max(14, h // 28)
    d.text((10, 6), ex_name, font=_font(s), fill=(255, 255, 255))
    d.text((10, 8 + s), f"Set {res.set_no}/{target_sets}", font=_font(s), fill=(255, 220, 0))
    big = max(28, h // 10)
    rep_txt = f"{res.reps_in_set}/{target_reps}"
    d.text((w - 10 - d.textlength(rep_txt, font=_font(big)), 4), rep_txt, font=_font(big),
           fill=(90, 230, 120))
    if res.angle is not None:
        d.text((10, 10 + 2 * s), f"Açı: {res.angle:.0f}°   Yanlış: {res.total_wrong}",
               font=_font(int(s * 0.8)), fill=(220, 220, 220))

    # uyarılar alt kısımda kırmızı bantta
    msgs = [MESSAGES[c] for c in res.live_errors if c in MESSAGES]
    if res.stage == "rest":
        msgs = [f"Dinlen: {res.rest_left:.0f} sn"]
    elif res.stage == "finished":
        msgs = ["Egzersiz tamamlandı!"]
    y = h - 10
    for m in reversed(msgs):
        f = _font(max(16, h // 22))
        tw = d.textlength(m, font=f)
        bh = f.size + 12 if hasattr(f, "size") else 30
        y -= bh
        color = (200, 30, 30) if res.stage == "exercise" else (30, 120, 200)
        d.rectangle([(w - tw) / 2 - 10, y, (w + tw) / 2 + 10, y + bh - 4], fill=color)
        d.text(((w - tw) / 2, y + 4), m, font=f, fill=(255, 255, 255))
        y -= 4
    img[:] = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
    return img
