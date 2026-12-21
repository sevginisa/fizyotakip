"""
kamera_testi.py  -  Kamera / MediaPipe sorunlarını adım adım bulur.
Çalıştırma:   python core/kamera_testi.py          (bilgisayar kamerası)
              python core/kamera_testi.py 1        (ikinci kamera)
              python core/kamera_testi.py http://192.168.1.5:4747/video   (telefon IP kamera)
Çıktının tamamını kopyalayıp paylaşın.
"""
import os
import platform
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
src = sys.argv[1] if len(sys.argv) > 1 else "0"


def adim(no, ad, fn):
    print(f"\n[{no}] {ad} ...", flush=True)
    try:
        r = fn()
        kisa = r if isinstance(r, (str, int, float)) else ""
        print(f"    TAMAM {kisa}")
        return r
    except Exception:
        print("    HATA:")
        traceback.print_exc()
        print("\nBu adımda durdu. Yukarıdaki hatayı paylaşın.")
        sys.exit(1)


print("Python:", sys.version.split()[0], "|", platform.platform())
print("Klasör:", os.path.abspath(__file__))
if any(ord(ch) > 127 for ch in os.path.abspath(__file__)):
    print("  ! Yolda Türkçe/ASCII dışı karakter var (model bayt olarak yüklendiği için sorun olmamalı)")

cv2 = adim(1, "OpenCV yükleniyor", lambda: __import__("cv2"))
print("    sürüm:", cv2.__version__)
mp = adim(2, "MediaPipe yükleniyor", lambda: __import__("mediapipe"))
print("    sürüm:", getattr(mp, "__version__", "?"))

from pose_vision import PoseEstimator, ensure_model, open_camera  # noqa: E402

path = adim(3, "Model dosyası (gerekirse indirilir)", lambda: ensure_model("lite"))
print("    boyut:", os.path.getsize(path), "bayt")
est = adim(4, "Poz modeli başlatılıyor", lambda: PoseEstimator("lite"))


def kamera_ac():
    cap, info, siyah = open_camera(src, verbose=True)
    if not cap.isOpened():
        raise RuntimeError("Kamera açılamadı. Başka bir program (Zoom, Teams, tarayıcı) kullanıyor olabilir "
                           "ya da kamera numarası yanlış (0, 1, 2 deneyin).")
    print("    seçilen:", info)
    if siyah:
        print("    ! GÖRÜNTÜ SİYAH. Kontrol edin:\n"
              "      - Kameranın üstündeki kapak (shutter) açık mı? HP'lerde klavyede kamera tuşu da olabilir.\n"
              "      - Ayarlar > Gizlilik ve güvenlik > Kamera > 'Masaüstü uygulamalarının erişimine izin ver' AÇIK mı?\n"
              "      - Windows 'Kamera' uygulamasında görüntü geliyor mu?\n"
              "      - Başka kamera numarası: py core/kamera_testi.py 1")
    return cap


cap = adim(5, f"Kamera açılıyor (kaynak: {src})", kamera_ac)


def kare_oku():
    for _ in range(20):
        ok, fr = cap.read()
        if ok and fr is not None:
            return fr
        time.sleep(0.1)
    raise RuntimeError("Kamera açıldı ama kare gelmiyor.")


fr = adim(6, "Kare okunuyor", kare_oku)
print("    çözünürlük:", fr.shape[1], "x", fr.shape[0], "| parlaklık:", round(float(fr.mean()), 1))

print("\n[7] 60 karede poz aranıyor (kameranın karşısında tüm vücudunuz görünsün) ...")
bulunan, t0 = 0, time.time()
for i in range(60):
    ok, fr = cap.read()
    if not ok:
        continue
    fr = cv2.resize(fr, (640, int(fr.shape[0] * 640 / fr.shape[1])))
    lms = est.process(fr, int(time.time() * 1000))
    if lms:
        bulunan += 1
        for x, y, v in lms:
            if v > 0.5:
                cv2.circle(fr, (int(x), int(y)), 4, (0, 255, 0), -1)
    cv2.imshow("kamera testi (q)", fr)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
fps = 60 / (time.time() - t0)
cap.release()
cv2.destroyAllWindows()
print(f"    poz bulunan kare: {bulunan}/60   hız: {fps:.1f} FPS")
if bulunan == 0:
    print("    ! Hiç poz bulunamadı: ışığı artırın, kameradan 2-3 m uzaklaşın, tüm vücut kadrajda olsun.")
elif fps < 8:
    print("    ! Yavaş. Uygulamada 'lite' model kullanılıyor; diğer programları kapatın.")
else:
    print("\nHER ŞEY ÇALIŞIYOR. Sorun yalnızca tarayıcı/WebRTC tarafında; uygulamada "
          "'Bilgisayar / IP kamerası' modunu kullanın.")
