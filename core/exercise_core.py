"""
exercise_core.py  -  Egzersiz takip sisteminin görüntü işleme çekirdeği
=======================================================================

Bu modül kameradan bağımsızdır. Girdi olarak bir karedeki 33 vücut noktasını
(MediaPipe Pose çıktısı, PİKSEL koordinatında) alır ve şunları üretir:

  * eklem açıları (diz, dirsek, omuz ...)
  * yumuşatılmış (EMA filtreli) noktalar
  * tekrar sayımı (durum makinesi)
  * form hataları (kural tabanlı sınıflandırma)
  * set / dinlenme takibi
  * konuşulacak / gösterilecek olaylar (events)

Hem Jupyter Notebook'ta hem de Streamlit uygulamasında aynen kullanılır.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

# --------------------------------------------------------------------------
# 1) MediaPipe Pose nokta indeksleri (33 noktanın kullandıklarımız)
# --------------------------------------------------------------------------
LM = {
    "nose": 0,
    "l_shoulder": 11, "r_shoulder": 12,
    "l_elbow": 13, "r_elbow": 14,
    "l_wrist": 15, "r_wrist": 16,
    "l_hip": 23, "r_hip": 24,
    "l_knee": 25, "r_knee": 26,
    "l_ankle": 27, "r_ankle": 28,
    "l_foot": 31, "r_foot": 32,
}

# İskelet çizimi için bağlantılar
SKELETON = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 31), (24, 26), (26, 28), (28, 32),
]

Point = Tuple[float, float]
# Bir nokta: (x_piksel, y_piksel, görünürlük 0..1)
Landmark = Tuple[float, float, float]

# --------------------------------------------------------------------------
# 2) Türkçe geri bildirim mesajları
# --------------------------------------------------------------------------
MESSAGES: Dict[str, str] = {
    # squat
    "squat_shallow": "Daha derin çömel",
    "torso_lean": "Gövdeni daha dik tut",
    "knee_over_toe": "Dizlerin ayak ucunu fazla geçiyor, kalçanı geriye it",
    # biceps curl
    "curl_shallow": "Kolunu tam bük",
    "elbow_swing": "Dirseğini gövdene sabitle",
    # omuz abdüksiyonu
    "abd_shallow": "Kollarını omuz hizasına kadar kaldır",
    "elbow_bent": "Dirseklerini düz tut",
    "asymmetric": "İki kolunu eşit kaldır",
    "trunk_lean": "Gövdeni yana eğme",
    "too_high": "Kollarını omuz hizasından yukarı kaldırma",
    # genel
    # oturarak diz ekstansiyonu
    "knee_ext_shallow": "Dizini tamamen düzleştir",
    "seated_lean": "Sırtını dik tut, arkaya yaslanma",
    # tüm egzersizler
    "too_fast": "Daha yavaş ve kontrollü yap",
    "not_visible": "Tüm vücudun kamerada görünsün",
}


# --------------------------------------------------------------------------
# 3) Geometri yardımcıları
# --------------------------------------------------------------------------
def angle_3p(a: Point, b: Point, c: Point) -> Optional[float]:
    """b noktasındaki açı (derece). a-b-c üç nokta.

    cos(θ) = (BA · BC) / (|BA| |BC|)
    """
    bax, bay = a[0] - b[0], a[1] - b[1]
    bcx, bcy = c[0] - b[0], c[1] - b[1]
    norm = math.hypot(bax, bay) * math.hypot(bcx, bcy)
    if norm < 1e-6:
        return None
    cos = (bax * bcx + bay * bcy) / norm
    cos = max(-1.0, min(1.0, cos))
    return math.degrees(math.acos(cos))


def angle_from_up(p_from: Point, p_to: Point) -> float:
    """p_from -> p_to vektörünün DİKEY YUKARI ile yaptığı açı (0..180).

    Görüntüde y aşağı doğru arttığı için yukarı vektör (0, -1)'dir.
    0  = tam yukarı, 90 = yatay, 180 = tam aşağı.
    """
    dx = p_to[0] - p_from[0]
    dy = p_to[1] - p_from[1]
    return math.degrees(math.atan2(abs(dx), -dy))


def dist(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def midpoint(a: Point, b: Point) -> Point:
    return ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0)


# --------------------------------------------------------------------------
# 4) Bir karedeki poz
# --------------------------------------------------------------------------
class PoseFrame:
    """33 noktalık bir pozu isimle sorgulamayı kolaylaştırır."""

    VIS_THRESHOLD = 0.5

    def __init__(self, landmarks: Sequence[Landmark]):
        self.lm = landmarks

    def p(self, name: str) -> Point:
        x, y, _ = self.lm[LM[name]]
        return (x, y)

    def vis(self, name: str) -> float:
        return self.lm[LM[name]][2]

    def visible(self, names: Sequence[str]) -> bool:
        return all(self.vis(n) >= self.VIS_THRESHOLD for n in names)

    def best_side(self, parts: Sequence[str]) -> Optional[str]:
        """Yandan çekimde kameraya daha iyi görünen tarafı seçer ('l' / 'r')."""
        cands = []
        for s in ("l", "r"):
            names = [f"{s}_{p}" for p in parts]
            if self.visible(names):
                cands.append((sum(self.vis(n) for n in names), s))
        if not cands:
            return None
        return max(cands)[1]


# --------------------------------------------------------------------------
# 5) Egzersiz tanımları
# --------------------------------------------------------------------------
@dataclass
class Measurement:
    primary: float                      # tekrarı belirleyen ana açı
    errors: Dict[str, bool]             # bu karede aktif olan hata koşulları
    extra: Dict[str, float] = field(default_factory=dict)  # gösterim için


class Exercise:
    """Bir egzersizin parametreleri.

    mode = "min": tekrar sırasında açı KÜÇÜLÜR (squat, curl)
    mode = "max": tekrar sırasında açı BÜYÜR (omuz abdüksiyonu)

    enter : açı bu eşiği geçince hareket başladı sayılır
    exit  : açı bu eşiğe geri dönünce tekrar biter
    peak  : tam tekrar için ulaşılması gereken uç değer
    """

    key = ""
    name = ""
    view = ""            # önerilen kamera açısı
    mode = "min"
    enter = 0.0
    exit = 0.0
    peak = 0.0
    shallow_code = ""
    description = ""

    def measure(self, P: PoseFrame) -> Optional[Measurement]:
        raise NotImplementedError

    # Eşik karşılaştırmaları mode'a göre
    def entered(self, a: float) -> bool:
        return a < self.enter if self.mode == "min" else a > self.enter

    def exited(self, a: float) -> bool:
        return a > self.exit if self.mode == "min" else a < self.exit

    def peak_ok(self, peak: float) -> bool:
        return peak <= self.peak if self.mode == "min" else peak >= self.peak

    def better(self, a: float, b: float) -> float:
        return min(a, b) if self.mode == "min" else max(a, b)


class Squat(Exercise):
    key = "squat"
    name = "Squat (Çömelme)"
    view = "Yandan, tüm vücut görünecek şekilde"
    mode = "min"
    enter, exit, peak = 140.0, 160.0, 100.0
    shallow_code = "squat_shallow"
    description = "Diz açısı (kalça-diz-ayak bileği) ile sayılır."

    def measure(self, P):
        s = P.best_side(["shoulder", "hip", "knee", "ankle", "foot"])
        if s is None:
            return None
        sh, hip = P.p(f"{s}_shoulder"), P.p(f"{s}_hip")
        knee, ank, foot = P.p(f"{s}_knee"), P.p(f"{s}_ankle"), P.p(f"{s}_foot")
        knee_ang = angle_3p(hip, knee, ank)
        if knee_ang is None:
            return None
        torso = angle_from_up(hip, sh)               # 0 = dik gövde
        facing = 1.0 if foot[0] > ank[0] else -1.0     # kişinin baktığı yön
        shin = max(dist(knee, ank), 1e-6)
        knee_fwd = (knee[0] - foot[0]) * facing        # dizin ayak ucunu geçme miktarı
        return Measurement(
            primary=knee_ang,
            errors={
                "torso_lean": torso > 50.0,
                "knee_over_toe": knee_fwd > 0.25 * shin,
            },
            extra={"diz": knee_ang, "govde": torso},
        )


class BicepsCurl(Exercise):
    key = "curl"
    name = "Biceps Curl (Dirsek Bükme)"
    view = "Yandan, üst vücut görünecek şekilde"
    mode = "min"
    enter, exit, peak = 120.0, 150.0, 60.0
    shallow_code = "curl_shallow"
    description = "Dirsek açısı (omuz-dirsek-bilek) ile sayılır."

    def measure(self, P):
        s = P.best_side(["shoulder", "elbow", "wrist", "hip"])
        if s is None:
            return None
        sh, el, wr = P.p(f"{s}_shoulder"), P.p(f"{s}_elbow"), P.p(f"{s}_wrist")
        elbow = angle_3p(sh, el, wr)
        if elbow is None:
            return None
        swing = 180.0 - angle_from_up(sh, el)   # üst kolun dikey-aşağıdan sapması
        return Measurement(
            primary=elbow,
            errors={"elbow_swing": swing > 35.0},
            extra={"dirsek": elbow, "ust_kol": swing},
        )


class ShoulderAbduction(Exercise):
    key = "abduction"
    name = "Omuz Abdüksiyonu (Kolları Yana Açma)"
    view = "Önden, belden yukarısı görünecek şekilde"
    mode = "max"
    enter, exit, peak = 40.0, 25.0, 80.0
    shallow_code = "abd_shallow"
    description = "Kol açısı (kalça-omuz-dirsek), iki kolun ortalaması ile sayılır."

    def measure(self, P):
        need = [f"{s}_{p}" for s in ("l", "r") for p in ("shoulder", "elbow", "wrist", "hip")]
        if not P.visible(need):
            return None
        arms, elbows = [], []
        for s in ("l", "r"):
            a = angle_3p(P.p(f"{s}_hip"), P.p(f"{s}_shoulder"), P.p(f"{s}_elbow"))
            e = angle_3p(P.p(f"{s}_shoulder"), P.p(f"{s}_elbow"), P.p(f"{s}_wrist"))
            if a is None or e is None:
                return None
            arms.append(a)
            elbows.append(e)
        primary = (arms[0] + arms[1]) / 2.0
        mid_hip = midpoint(P.p("l_hip"), P.p("r_hip"))
        mid_sh = midpoint(P.p("l_shoulder"), P.p("r_shoulder"))
        trunk = angle_from_up(mid_hip, mid_sh)
        return Measurement(
            primary=primary,
            errors={
                "elbow_bent": min(elbows) < 145.0,
                "asymmetric": abs(arms[0] - arms[1]) > 20.0,
                "trunk_lean": trunk > 12.0,
                "too_high": primary > 115.0,
            },
            extra={"sol_kol": arms[0], "sag_kol": arms[1], "govde": trunk},
        )


class KneeExtension(Exercise):
    """Oturarak diz ekstansiyonu: diz rehabilitasyonunun temel hareketi.
    Sandalyede otururken diz ~90° bükülü başlar, bacak öne doğru düzleştirilir."""
    key = "knee_ext"
    name = "Oturarak Diz Ekstansiyonu"
    view = "Yandan, sandalyede otururken tüm bacak görünecek şekilde"
    mode = "max"
    enter, exit, peak = 115.0, 100.0, 160.0
    shallow_code = "knee_ext_shallow"
    description = "Diz açısı (kalça-diz-ayak bileği) ile sayılır; bacak düzleşince açı büyür."

    def measure(self, P):
        s = P.best_side(["shoulder", "hip", "knee", "ankle"])
        if s is None:
            return None
        sh, hip = P.p(f"{s}_shoulder"), P.p(f"{s}_hip")
        knee, ank = P.p(f"{s}_knee"), P.p(f"{s}_ankle")
        knee_ang = angle_3p(hip, knee, ank)
        if knee_ang is None:
            return None
        torso = angle_from_up(hip, sh)          # oturuşta gövde dik olmalı
        return Measurement(
            primary=knee_ang,
            errors={"seated_lean": torso > 25.0},
            extra={"diz": knee_ang, "govde": torso},
        )


EXERCISES: Dict[str, Exercise] = {e.key: e for e in (Squat(), BicepsCurl(), ShoulderAbduction(),
                                                      KneeExtension())}

# Bir tekrar bundan kısa sürerse "çok hızlı" sayılır (saniye)
MIN_REP_SEC = 0.8


# --------------------------------------------------------------------------
# 6) Tekrar sayacı + form kontrolü + set takibi (durum makinesi)
# --------------------------------------------------------------------------
@dataclass
class FrameResult:
    stage: str                    # "exercise" | "rest" | "finished"
    phase: str                    # "start" | "active"
    angle: Optional[float]
    set_no: int
    reps_in_set: int              # bu setteki DOĞRU tekrar
    total_correct: int
    total_wrong: int
    live_errors: List[str]        # şu an ekranda gösterilecek hata kodları
    events: List[Tuple]           # konuşulacak olaylar
    rest_left: float = 0.0
    extra: Dict[str, float] = field(default_factory=dict)


class RepCounter:
    """
    Durum makinesi:

        [start] --(açı enter eşiğini geçti)--> [active]
        [active] --(açı exit eşiğine döndü)--> tekrar değerlendirilir --> [start]

    active sırasında:
        * uç açı (peak) kaydedilir  -> yeterince derin mi?
        * debounce'lu hatalar toplanır -> form doğru mu?
    Hatasız ve yeterli derinlikte tekrar = DOĞRU tekrar (sete sayılır).
    """

    def __init__(self, exercise: Exercise, target_reps: int = 10, target_sets: int = 3,
                 rest_sec: float = 30.0, ema_alpha: float = 0.5, debounce: int = 4,
                 lost_frames: int = 15):
        self.ex = exercise
        self.target_reps = target_reps
        self.target_sets = target_sets
        self.rest_sec = rest_sec
        self.alpha = ema_alpha
        self.debounce = debounce
        self.lost_frames = lost_frames
        self.reset()

    def reset(self):
        self.stage = "exercise"
        self.phase = "start"
        self.set_no = 1
        self.reps_in_set = 0
        self.total_correct = 0
        self.total_wrong = 0
        self.error_totals: Dict[str, int] = {}
        self.rep_log: List[dict] = []         # her tekrarın kaydı (rapor için)
        self.angle_log: List[Tuple[float, float]] = []  # (t, açı)  grafik için
        self._prev = None
        self._err_count: Dict[str, int] = {}
        self._rep_errs: set = set()
        self._peak = None
        self._rep_start_t = None
        self._lost = 0
        self._lost_announced = False
        self._rest_start = 0.0
        self._t0 = None
        self._last_t = 0.0

    # ---- EMA ile titreşim (jitter) giderme --------------------------------
    def _smooth(self, lms: Sequence[Landmark]) -> List[Landmark]:
        if self._prev is None or len(self._prev) != len(lms):
            self._prev = [tuple(l) for l in lms]
            return list(self._prev)
        a = self.alpha
        out = []
        for (x, y, v), (px, py, _) in zip(lms, self._prev):
            out.append((a * x + (1 - a) * px, a * y + (1 - a) * py, v))
        self._prev = out
        return out

    def _result(self, angle, live, events, extra=None, rest_left=0.0) -> FrameResult:
        return FrameResult(self.stage, self.phase, angle, self.set_no, self.reps_in_set,
                           self.total_correct, self.total_wrong, live, events,
                           rest_left, extra or {})

    # ---- ana fonksiyon: her karede çağrılır -------------------------------
    def update(self, landmarks: Optional[Sequence[Landmark]], t: float) -> FrameResult:
        """landmarks: 33 adet (x_px, y_px, vis) ya da kişi yoksa None. t: saniye."""
        events: List[Tuple] = []
        if self._t0 is None:
            self._t0 = t
        self._last_t = t

        if self.stage == "finished":
            return self._result(None, [], events)

        if self.stage == "rest":
            left = self.rest_sec - (t - self._rest_start)
            if left > 0:
                return self._result(None, [], events, rest_left=left)
            self.stage = "exercise"
            self.set_no += 1
            self.reps_in_set = 0
            self.phase = "start"
            events.append(("set_start", self.set_no))

        m = None
        if landmarks is not None:
            m = self.ex.measure(PoseFrame(self._smooth(landmarks)))

        if m is None:
            self._lost += 1
            live = []
            if self._lost >= self.lost_frames:
                live = ["not_visible"]
                if not self._lost_announced:
                    events.append(("error", "not_visible"))
                    self._lost_announced = True
            return self._result(None, live, events)

        self._lost = 0
        self._lost_announced = False
        ang = m.primary
        self.angle_log.append((t - self._t0, ang))

        # debounce: hata en az N ardışık karede görülmeli
        active = set()
        for code, on in m.errors.items():
            self._err_count[code] = self._err_count.get(code, 0) + 1 if on else 0
            if self._err_count[code] >= self.debounce:
                active.add(code)

        live: List[str] = []
        if self.phase == "start":
            if self.ex.entered(ang):
                self.phase = "active"
                self._peak = ang
                self._rep_errs = set()
                self._rep_start_t = t
        if self.phase == "active":
            self._peak = self.ex.better(self._peak, ang)
            for c in sorted(active - self._rep_errs):
                events.append(("error", c))           # hatayı ANINDA söyle
            self._rep_errs |= active
            live = sorted(active)

            if self.ex.exited(ang):
                self._finish_rep(t, events)

        return self._result(ang, live, events, m.extra)

    def _finish_rep(self, t, events):
        if not self.ex.peak_ok(self._peak):
            self._rep_errs.add(self.ex.shallow_code)
        if t - self._rep_start_t < MIN_REP_SEC:         # tempo kontrolü
            self._rep_errs.add("too_fast")
        errs = sorted(self._rep_errs)
        ok = not errs
        self.rep_log.append({
            "set": self.set_no,
            "t": round(t - self._t0, 2),
            "sure": round(t - self._rep_start_t, 2),
            "uc_aci": round(self._peak, 1),
            "dogru": ok,
            "hatalar": errs,
        })
        if ok:
            self.reps_in_set += 1
            self.total_correct += 1
            events.append(("rep_correct", self.reps_in_set))
        else:
            self.total_wrong += 1
            for c in errs:
                self.error_totals[c] = self.error_totals.get(c, 0) + 1
            events.append(("rep_wrong", errs))
        self.phase = "start"
        self._peak = None

        if self.reps_in_set >= self.target_reps:
            if self.set_no >= self.target_sets:
                self.stage = "finished"
                events.append(("finished",))
            else:
                self.stage = "rest"
                self._rest_start = t
                events.append(("set_done", self.set_no))

    # ---- oturum özeti (veritabanına kaydedilir) ----------------------------
    def summary(self) -> dict:
        dur = (self._last_t - self._t0) if self._t0 is not None else 0.0
        total = self.total_correct + self.total_wrong
        return {
            "egzersiz": self.ex.key,
            "hedef_tekrar": self.target_reps,
            "hedef_set": self.target_sets,
            "tamamlanan_set": self.set_no if self.stage == "finished" else self.set_no - 1,
            "dogru": self.total_correct,
            "yanlis": self.total_wrong,
            "basari_orani": round(100.0 * self.total_correct / total, 1) if total else 0.0,
            "hatalar": dict(self.error_totals),
            "sure_sn": round(dur, 1),
            "bitti": self.stage == "finished",
            "tekrarlar": self.rep_log,
        }


# --------------------------------------------------------------------------
# 7) Olay -> konuşma metni
# --------------------------------------------------------------------------
def event_to_speech(ev: Tuple, counter: Optional[RepCounter] = None) -> Optional[str]:
    kind = ev[0]
    if kind == "rep_correct":
        return str(ev[1])
    if kind == "rep_wrong":
        codes = ev[1]
        shallow = [c for c in codes if c.endswith("_shallow")]
        # Diğer hatalar hareket sırasında zaten söylendi; sığ tekrarı burada söyle
        if shallow:
            return f"Sayılmadı. {MESSAGES[shallow[0]]}"
        if "too_fast" in codes:   # tempo hatası tekrar bitince anlaşılır, burada söylenir
            return f"Sayılmadı. {MESSAGES['too_fast']}"
        return "Bu tekrar sayılmadı"
    if kind == "error":
        return MESSAGES.get(ev[1])
    if kind == "set_done":
        rest = int(counter.rest_sec) if counter else 30
        return f"{ev[1]}. set tamamlandı. {rest} saniye dinlen"
    if kind == "set_start":
        return f"{ev[1]}. set başlıyor"
    if kind == "finished":
        return "Tebrikler, egzersiz tamamlandı"
    return None


def mediapipe_to_pixels(norm_landmarks, width: int, height: int) -> List[Landmark]:
    """MediaPipe normalize (0..1) noktalarını piksel koordinatına çevirir.
    Açıların doğru hesaplanması için en-boy oranı korunmalıdır."""
    out = []
    for l in norm_landmarks:
        v = getattr(l, "visibility", None)
        out.append((l.x * width, l.y * height, 1.0 if v is None else float(v)))
    return out
