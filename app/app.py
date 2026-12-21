"""
FizyoTakip  -  Telefondan açılan egzersiz takip uygulaması (Streamlit)
=====================================================================
Çalıştırma:   streamlit run app/app.py
Telefondan:   HTTPS adresini telefonun tarayıcısında açın (README'ye bakın).

Hasta        : programını görür, kamerayla egzersiz yapar, anlık sesli/yazılı uyarı alır,
               oturumları kaydedilir, fizyoterapist notlarını okur.
Fizyoterapist: hastalarını, başarı grafiklerini, hata dağılımlarını görür,
               program atar, not yazar.
"""
import os
import sys
import threading
import time
import traceback
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "core"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import av
import cv2
import pandas as pd
import streamlit as st
from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer

import db
from exercise_core import EXERCISES, MESSAGES, RepCounter, event_to_speech
from pose_vision import PoseEstimator, draw_overlay, ensure_model, open_camera
from tts import prewarm, tts_mp3

st.set_page_config(page_title="FizyoTakip", page_icon="🏋️", layout="centered")
st.markdown("""
<style>
 .block-container {padding-top: 1.2rem; padding-bottom: 2rem;}
 [data-testid="stMetricValue"] {font-size: 1.9rem;}
 .bigmsg {font-size: 1.35rem; font-weight: 700; padding: .6rem .9rem; border-radius: .6rem;
          color: white; text-align: center; margin: .3rem 0;}
 .err {background: #d63a3a;} .ok {background: #2f9e55;} .info {background: #2b6cb0;}
</style>""", unsafe_allow_html=True)

db.init_db()


@st.cache_resource(show_spinner="Poz modeli hazırlanıyor...")
def _model_ready():
    return ensure_model("lite")


_model_ready()

EX_NAMES = {k: e.name for k, e in EXERCISES.items()}


def msg_box(text, kind="err"):
    return f'<div class="bigmsg {kind}">{text}</div>'


# =====================================================================
#  Görüntü işleme: WebRTC'den gelen her kare burada işlenir
# =====================================================================
class Shared:
    """Video iş parçacığı ile arayüz arasında paylaşılan durum."""

    def __init__(self, counter: RepCounter):
        self.counter = counter
        self.lock = threading.Lock()
        self.events = []
        self.last = None
        self.saved_id = None
        self.error = None          # video iş parçacığındaki hata (ekranda gösterilir)
        self.frames = 0
        self.pose_frames = 0


def process_frame(img, est: PoseEstimator, shared: Shared, mirror: bool):
    """Tek bir kareyi işler: aynala, küçült, poz bul, say, çiz. img'yi döndürür."""
    if mirror:
        img = cv2.flip(img, 1)                             # ön kamerada ayna görüntüsü
    h, w = img.shape[:2]
    if w > 640:                                             # hız için küçült
        img = cv2.resize(img, (640, int(h * 640 / w)), interpolation=cv2.INTER_AREA)
    t = time.time()
    lms = est.process(img, int(t * 1000))                   # 33 nokta (piksel)
    with shared.lock:
        shared.frames += 1
        shared.pose_frames += lms is not None
        res = shared.counter.update(lms, t)                 # açı + form + sayım
        shared.events.extend(res.events)
        shared.last = res
        c = shared.counter
        draw_overlay(img, lms, res, c.ex.name, c.target_reps, c.target_sets)
    return img


class PoseProcessor(VideoProcessorBase):
    def __init__(self, shared: Shared, mirror: bool):
        self.shared = shared
        self.mirror = mirror
        self.est = None

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        try:
            if self.est is None:
                self.est = PoseEstimator("lite")
            img = process_frame(img, self.est, self.shared, self.mirror)
            self.shared.error = None
        except Exception as e:                              # hatayı yut ama ekrana bildir
            traceback.print_exc()
            self.shared.error = f"{type(e).__name__}: {e}"
            cv2.putText(img, "Poz hatasi - sayfadaki mesaja bakin", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        return av.VideoFrame.from_ndarray(img, format="bgr24")


@st.cache_resource(show_spinner="Poz modeli yükleniyor...")
def local_estimator():
    """OpenCV modunda ana iş parçacığında kullanılan tek model örneği."""
    return PoseEstimator("lite")


def open_capture(src: str):
    cap, info, black = open_camera(src)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap, info, black


def rtc_config():
    servers = [{"urls": ["stun:stun.l.google.com:19302", "stun:stun1.l.google.com:19302"]}]
    try:
        if "turn" in st.secrets:                            # mobil veride gerekebilir
            t = st.secrets["turn"]
            servers.append({"urls": t["urls"], "username": t["username"], "credential": t["credential"]})
    except Exception:
        pass
    return {"iceServers": servers}


PRIORITY = {"finished": 5, "set_done": 4, "set_start": 3, "rep_wrong": 2, "rep_correct": 2, "error": 1}


def pick_event(events, last_spoken):
    """Aynı anda birden çok olay varsa en önemlisini seçer; aynı hatayı 3 sn tekrar etmez."""
    best = None
    for ev in events:
        if ev[0] == "error" and time.time() - last_spoken.get(ev[1], 0) < 3:
            continue
        if best is None or PRIORITY[ev[0]] >= PRIORITY[best[0]]:
            best = ev
    if best and best[0] == "error":
        last_spoken[best[1]] = time.time()
    return best


# =====================================================================
#  Giriş / kayıt
# =====================================================================
def auth_page():
    st.title("🏋️ FizyoTakip")
    st.caption("Görüntü işleme ile ev egzersizi ve fizyoterapi takibi")
    t1, t2 = st.tabs(["Giriş", "Kayıt ol"])
    with t1:
        with st.form("login"):
            u = st.text_input("Kullanıcı adı")
            p = st.text_input("Şifre", type="password")
            if st.form_submit_button("Giriş yap", width="stretch"):
                user = db.login(u, p)
                if user:
                    st.session_state.uid = user["id"]
                    st.rerun()
                st.error("Kullanıcı adı veya şifre hatalı.")
        st.info("Deneme hesapları:  **hasta / 1234**  ve  **fizyo / 1234**")
    with t2:
        with st.form("register"):
            name = st.text_input("Ad Soyad")
            u = st.text_input("Kullanıcı adı ")
            p = st.text_input("Şifre ", type="password")
            role = st.radio("Rol", ["hasta", "fizyoterapist"], horizontal=True,
                            format_func=lambda r: "Hasta / Sporcu" if r == "hasta" else "Fizyoterapist")
            code = st.text_input("Fizyoterapist kodu (hastalar için, isteğe bağlı)")
            if st.form_submit_button("Kayıt ol", width="stretch"):
                if not name.strip():
                    st.error("Ad soyad girin.")
                else:
                    ok, m = db.create_user(u, p, name, role, code)
                    (st.success if ok else st.error)(m)


# =====================================================================
#  Hasta ekranları
# =====================================================================
def patient_page(user):
    st.subheader(f"Merhaba {user['full_name'].split()[0]} 👋")
    t_ex, t_hist, t_notes = st.tabs(["🏃 Egzersiz", "📈 Geçmişim", "💬 Fizyoterapistim"])
    # Not: canlı döngü sayfanın en sonunda çalıştığı için önce diğer sekmeler doldurulur.
    with t_hist:
        patient_history(user)
    with t_notes:
        patient_notes(user)
    with t_ex:
        exercise_tab(user)


def patient_history(user):
    sess = db.sessions_of(user["id"])
    if not sess:
        st.info("Henüz kayıtlı oturum yok.")
        return
    df = pd.DataFrame(sess)
    c1, c2, c3 = st.columns(3)
    c1.metric("Oturum", len(df))
    c2.metric("Doğru tekrar", int(df["correct"].sum()))
    c3.metric("Ort. başarı", f"%{df['success_rate'].mean():.0f}")
    chart = df.iloc[::-1].copy()
    chart["egzersiz"] = chart["exercise"].map(EX_NAMES)
    st.line_chart(chart.pivot_table(index="created_at", columns="egzersiz", values="success_rate"),
                  y_label="Başarı %")
    show = df[["created_at", "exercise", "correct", "wrong", "success_rate", "completed_sets"]].copy()
    show["exercise"] = show["exercise"].map(EX_NAMES)
    show.columns = ["Tarih", "Egzersiz", "Doğru", "Yanlış", "Başarı %", "Set"]
    st.dataframe(show, hide_index=True, width="stretch")


def patient_notes(user):
    if not user["physio_id"]:
        st.info("Henüz bir fizyoterapiste bağlı değilsiniz.")
        with st.form("link"):
            code = st.text_input("Fizyoterapist kodu")
            if st.form_submit_button("Bağlan"):
                ok, m = db.link_physio(user["id"], code)
                (st.success if ok else st.error)(m)
        return
    ph = db.get_user(user["physio_id"])
    st.write(f"Fizyoterapistiniz: **{ph['full_name']}**")
    notes = db.notes_for(user["id"])
    if not notes:
        st.caption("Henüz not yok.")
    for n in notes:
        st.chat_message("assistant", avatar="🩺").write(f"**{n['created_at']}**  \n{n['text']}")


def exercise_tab(user):
    prog = db.program_of(user["id"])
    if prog:
        labels = [f"{EX_NAMES[p['exercise']]} — {p['sets']} set × {p['reps']} tekrar" for p in prog]
        i = st.selectbox("Programınız", range(len(prog)), format_func=lambda k: labels[k])
        item = prog[i]
        ex_key, reps, sets, rest = item["exercise"], item["reps"], item["sets"], item["rest_sec"]
        if item.get("note"):
            st.caption(f"🩺 Not: {item['note']}")
    else:
        st.caption("Fizyoterapistiniz henüz program atamadı, serbest egzersiz seçebilirsiniz.")
        ex_key = st.selectbox("Egzersiz", list(EXERCISES), format_func=EX_NAMES.get)
        c1, c2 = st.columns(2)
        reps = c1.number_input("Tekrar", 1, 50, 10)
        sets = c2.number_input("Set", 1, 10, 3)
        rest = 30
    ex = EXERCISES[ex_key]
    st.markdown(f"📷 **Kamera:** {ex.view}.  Kameradan 2–3 m uzaklaşın.")

    mode = st.radio(
        "Kamera kaynağı", ["opencv", "webrtc"], horizontal=True,
        format_func=lambda m: "💻 Bilgisayar / IP kamerası" if m == "opencv" else "📱 Tarayıcı kamerası (telefon)",
        help="Bilgisayarda çalışırken 'Bilgisayar / IP kamerası' en sorunsuz yoldur. "
             "Telefonun kamerasını tarayıcıdan kullanmak için HTTPS ve WebRTC gerekir.")
    c1, c2 = st.columns(2)
    sound = c2.toggle("Sesli yönlendirme", value=True)
    if mode == "webrtc":
        cam = c1.radio("Kamera", ["Ön", "Arka"], horizontal=True)
        mirror = cam == "Ön"
    else:
        src = c1.text_input("Kaynak", "0",
                            help="0 = bilgisayar kamerası, 1 = ikinci kamera. Telefonu kamera olarak "
                                 "kullanmak için DroidCam adresi: http://TELEFON_IP:4747/video")
        mirror = c2.checkbox("Aynala", value=src.strip().isdigit())

    cfg = (ex_key, int(reps), int(sets), int(rest))
    if st.session_state.get("cfg") != cfg or "shared" not in st.session_state:
        st.session_state.cfg = cfg
        st.session_state.shared = Shared(RepCounter(ex, int(reps), int(sets), float(rest)))
    shared: Shared = st.session_state.shared
    if st.button("🔄 Sayacı sıfırla", width="stretch"):
        st.session_state.shared = shared = Shared(RepCounter(ex, int(reps), int(sets), float(rest)))

    # ---- kamera alanı ----
    ctx, run, frame_ph = None, False, None
    if mode == "webrtc":
        webrtc_args = dict(
            key=f"egz-{ex_key}-{cam}",
            mode=WebRtcMode.SENDRECV,
            rtc_configuration=rtc_config(),
            media_stream_constraints={"video": {"facingMode": "user" if mirror else "environment",
                                                "width": {"ideal": 640}, "height": {"ideal": 480}},
                                      "audio": False},
            video_processor_factory=lambda: PoseProcessor(shared, mirror),
            async_processing=True,
        )
        tr = {"start": "BAŞLA", "stop": "DURDUR", "select_device": "Kamera seç",
              "media_api_not_available": "Kamera kullanılamıyor (HTTPS gerekli)",
              "device_ask_permission": "Kamera izni verin",
              "device_not_available": "Kamera bulunamadı",
              "device_access_denied": "Kamera izni reddedildi"}
        try:
            ctx = webrtc_streamer(translations=tr, **webrtc_args)
        except TypeError:                       # eski streamlit-webrtc sürümleri için
            ctx = webrtc_streamer(**webrtc_args)
    else:
        run = st.toggle("📷 Kamerayı başlat")
        frame_ph = st.empty()

    c1, c2, c3 = st.columns(3)
    m_set, m_rep, m_wrong = c1.empty(), c2.empty(), c3.empty()
    msg = st.empty()
    err_ph = st.empty()
    audio = st.empty()
    last_spoken = st.session_state.setdefault("last_spoken", {})

    def render():
        with shared.lock:
            c = shared.counter
            res = shared.last
            m_set.metric("Set", f"{c.set_no}/{c.target_sets}")
            m_rep.metric("Doğru", f"{c.reps_in_set}/{c.target_reps}")
            m_wrong.metric("Sayılmayan", c.total_wrong)
            if res is None:
                msg.markdown(msg_box("Kamerayı başlatın ve pozisyon alın", "info"), unsafe_allow_html=True)
            elif res.stage == "rest":
                msg.markdown(msg_box(f"Dinlen: {res.rest_left:.0f} sn", "info"), unsafe_allow_html=True)
            elif res.stage == "finished":
                msg.markdown(msg_box("🎉 Egzersiz tamamlandı!", "ok"), unsafe_allow_html=True)
            elif res.live_errors:
                msg.markdown(msg_box(MESSAGES[res.live_errors[0]]), unsafe_allow_html=True)
            else:
                msg.markdown(msg_box("Harika, devam!", "ok"), unsafe_allow_html=True)
        if shared.error:
            err_ph.error(f"Poz modeli hatası: {shared.error}\n\nTerminaldeki ayrıntıyı ve "
                         "`python core/kamera_testi.py` çıktısını kontrol edin.")
        else:
            err_ph.empty()

    def tick():
        """Olayları sese çevirir, program bitince oturumu kaydeder."""
        with shared.lock:
            evs = shared.events[:]
            shared.events.clear()
            c = shared.counter
        ev = pick_event(evs, last_spoken)
        if ev and sound:
            mp3 = tts_mp3(event_to_speech(ev, c))
            if mp3:
                # Her sese benzersiz anahtar: aynı cümle tekrar söylenince
                # StreamlitDuplicateElementId hatası olmasın.
                n = st.session_state.get("tts_n", 0) + 1
                st.session_state.tts_n = n
                try:
                    audio.audio(mp3, format="audio/mp3", autoplay=True, key=f"tts_{n}")
                except TypeError:                     # key desteklemeyen eski sürümler
                    audio.empty()
                    audio.audio(mp3 + b"\0" * (n % 7 + 1), format="audio/mp3", autoplay=True)
        if any(e[0] == "finished" for e in evs) and shared.saved_id is None:
            with shared.lock:
                shared.saved_id = db.save_session(user["id"], c.summary())
            st.toast("Oturum kaydedildi, fizyoterapistiniz görebilir ✅")

    def warm():
        if sound:
            prewarm([str(i) for i in range(1, int(reps) + 1)] + list(MESSAGES.values()) +
                    [event_to_speech(("rep_wrong", [ex.shallow_code])), "Bu tekrar sayılmadı",
                     event_to_speech(("finished",))])

    # ---- 1) Tarayıcı kamerası (WebRTC) ----
    if ctx is not None and ctx.state.playing:
        warm()
        t_start = time.time()
        while ctx.state.playing:
            tick()
            render()
            if shared.frames == 0 and time.time() - t_start > 8:
                msg.markdown(msg_box("Görüntü sunucuya ulaşmıyor (WebRTC). Bilgisayardaysanız "
                                     "'Bilgisayar / IP kamerası' modunu seçin.", "err"),
                             unsafe_allow_html=True)
            time.sleep(0.2)

    # ---- 2) Bilgisayar / IP kamerası (OpenCV, WebRTC yok) ----
    if run:
        est = None
        try:
            est = local_estimator()
        except Exception as e:
            traceback.print_exc()
            st.error(f"Poz modeli yüklenemedi: {type(e).__name__}: {e}")
        cap, cam_info, black = open_capture(src) if est else (None, "", False)
        if cap is not None and cap.isOpened():
            st.caption(f"📷 {cam_info}")
            if black:
                st.warning("Kamera görüntüsü SİYAH geliyor. Kameranın kapağını (shutter) / klavyedeki kamera "
                           "tuşunu ve Ayarlar > Gizlilik > Kamera > 'Masaüstü uygulamalarına izin ver' "
                           "seçeneğini kontrol edin ya da kaynağa 1 yazın.")
        if cap is not None and not cap.isOpened():
            st.error("Kamera açılamadı. Zoom/Teams/tarayıcı gibi kamerayı kullanan programları kapatın "
                     "ya da kaynağa 1 veya 2 yazmayı deneyin.")
        elif cap is not None:
            warm()
            try:
                fails, last_ui = 0, 0.0
                while True:
                    ok, img = cap.read()
                    if not ok or img is None:
                        fails += 1
                        if fails > 50:
                            st.error("Kameradan görüntü gelmiyor.")
                            break
                        time.sleep(0.05)
                        continue
                    fails = 0
                    try:
                        img = process_frame(img, est, shared, mirror)
                        shared.error = None
                    except Exception as e:
                        traceback.print_exc()
                        shared.error = f"{type(e).__name__}: {e}"
                    frame_ph.image(img, channels="BGR")
                    if time.time() - last_ui > 0.25:
                        tick()
                        render()
                        last_ui = time.time()
            finally:
                cap.release()
    render()

    # ---- oturum özeti ve kayıt ----
    with shared.lock:
        s = shared.counter.summary()
    if s["dogru"] + s["yanlis"] > 0:
        st.divider()
        st.markdown("#### Oturum özeti")
        c1, c2, c3 = st.columns(3)
        c1.metric("Doğru", s["dogru"])
        c2.metric("Yanlış", s["yanlis"])
        c3.metric("Başarı", f"%{s['basari_orani']:.0f}")
        for code, n in s["hatalar"].items():
            st.write(f"• {MESSAGES[code]} — **{n}** kez")
        if shared.saved_id:
            st.success("Bu oturum kaydedildi.")
        elif st.button("💾 Oturumu kaydet", type="primary", width="stretch"):
            with shared.lock:
                shared.saved_id = db.save_session(user["id"], shared.counter.summary())
            st.success("Kaydedildi. Fizyoterapistiniz sonuçları görebilir.")


# =====================================================================
#  Fizyoterapist ekranları
# =====================================================================
def physio_page(user):
    st.subheader(f"🩺 {user['full_name']}")
    patients = db.patients_of(user["id"])
    t1, t2, t3 = st.tabs(["👥 Hastalarım", "📋 Program", "🔑 Kodum"])
    with t3:
        st.markdown(f"Hastalarınız kayıt olurken bu kodu girsin:\n\n## `{user['physio_code']}`")
    if not patients:
        with t1:
            st.info("Henüz hastanız yok. 'Kodum' sekmesindeki kodu hastanızla paylaşın.")
        return
    names = {p["id"]: p["full_name"] for p in patients}
    with t1:
        ov = pd.DataFrame(patients)[["full_name", "oturum", "son_oturum", "ort_basari"]]
        ov.columns = ["Hasta", "Oturum", "Son oturum", "Ort. başarı %"]
        st.dataframe(ov, hide_index=True, width="stretch")
        pid = st.selectbox("Hasta detayı", list(names), format_func=names.get)
        patient_detail(user, pid)
    with t2:
        program_editor(names)


def patient_detail(user, pid):
    sess = db.sessions_of(pid)
    if not sess:
        st.info("Bu hastanın kayıtlı oturumu yok.")
    else:
        df = pd.DataFrame(sess)
        c1, c2, c3 = st.columns(3)
        c1.metric("Oturum", len(df))
        c2.metric("Ort. başarı", f"%{df['success_rate'].mean():.0f}")
        c3.metric("Son oturum", df["created_at"].iloc[0][5:])

        st.markdown("**Başarı oranı (zamana göre)**")
        chart = df.iloc[::-1].copy()
        chart["egzersiz"] = chart["exercise"].map(EX_NAMES)
        st.line_chart(chart.pivot_table(index="created_at", columns="egzersiz", values="success_rate"),
                      y_label="Başarı %")

        tot = Counter()
        for e in df["errors"]:
            tot.update(e)
        if tot:
            st.markdown("**En sık yapılan hatalar**")
            st.bar_chart(pd.Series({MESSAGES[k]: v for k, v in tot.most_common()}, name="adet"),
                         horizontal=True)

        show = df[["id", "created_at", "exercise", "correct", "wrong", "success_rate",
                   "completed_sets", "target_sets", "duration_sec"]].copy()
        show["exercise"] = show["exercise"].map(EX_NAMES)
        show.columns = ["#", "Tarih", "Egzersiz", "Doğru", "Yanlış", "Başarı %", "Set", "Hedef set", "Süre sn"]
        st.dataframe(show, hide_index=True, width="stretch")

        sid = st.selectbox("Oturum ayrıntısı", df["id"].tolist(),
                           format_func=lambda i: f"#{i} – {df.set_index('id').loc[i, 'created_at']}")
        reps = df.set_index("id").loc[sid, "reps"]
        if reps:
            rdf = pd.DataFrame(reps)
            rdf["hatalar"] = rdf["hatalar"].apply(lambda l: ", ".join(MESSAGES[c] for c in l))
            rdf["dogru"] = rdf["dogru"].map({True: "✅", False: "❌"})
            rdf.columns = ["Set", "Zaman sn", "Süre sn", "Uç açı °", "Doğru", "Hatalar"]
            st.dataframe(rdf, hide_index=True, width="stretch")

    with st.form(f"note-{pid}", clear_on_submit=True):
        txt = st.text_area("Hastaya not / geri bildirim")
        if st.form_submit_button("Gönder") and txt.strip():
            db.add_note(user["id"], pid, txt)
            st.success("Not gönderildi.")


def program_editor(names):
    pid = st.selectbox("Hasta", list(names), format_func=names.get, key="prog_patient")
    for p in db.program_of(pid):
        c1, c2 = st.columns([5, 1])
        c1.write(f"**{EX_NAMES[p['exercise']]}** — {p['sets']}×{p['reps']}, dinlenme {p['rest_sec']} sn"
                 + (f"  \n_{p['note']}_" if p["note"] else ""))
        if c2.button("🗑️", key=f"del{p['id']}"):
            db.delete_program(p["id"])
            st.rerun()
    with st.form("add_prog", clear_on_submit=True):
        st.markdown("**Egzersiz ekle**")
        ex = st.selectbox("Egzersiz", list(EXERCISES), format_func=EX_NAMES.get)
        c1, c2, c3 = st.columns(3)
        reps = c1.number_input("Tekrar", 1, 50, 10)
        sets = c2.number_input("Set", 1, 10, 3)
        rest = c3.number_input("Dinlenme sn", 5, 300, 30)
        note = st.text_input("Not (ör. ağrı olursa dur)")
        if st.form_submit_button("Ekle", width="stretch"):
            db.add_program(pid, ex, int(reps), int(sets), int(rest), note)
            st.rerun()


# =====================================================================
def main():
    uid = st.session_state.get("uid")
    user = db.get_user(uid) if uid else None
    if not user:
        auth_page()
        return
    with st.sidebar:
        st.write(f"**{user['full_name']}**  \n_{user['role']}_")
        if st.button("Çıkış yap"):
            st.session_state.clear()
            st.rerun()
    if user["role"] == "fizyoterapist":
        physio_page(user)
    else:
        patient_page(user)


main()
