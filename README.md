# FizyoTakip: Görüntü İşleme ile Ev Egzersizi ve Fizyoterapi Takibi

Telefon kamerası kişiyi izler, **33 vücut noktasını** bulur, eklem açılarından **tekrar sayar**,
**yanlış yapılan hareketi anında sesli ve yazılı olarak söyler**, set ve dinlenmeyi yönetir.
Fizyoterapist hastalarının sonuçlarını, başarı grafiklerini ve en sık yaptıkları hataları görür,
program atar ve not yazar. **Tamamı Python.**

---

## 1. Proje yapısı

```
egzersiz_takip/
├── core/                        ← GÖRÜNTÜ İŞLEME ÇEKİRDEĞİ (her yerde aynı kod)
│   ├── exercise_core.py         açı hesabı, EMA filtre, form kuralları, tekrar/set durum makinesi
│   ├── pose_vision.py           MediaPipe poz tahmini + iskelet/uyarı çizimi
│   └── test_exercise_core.py    kamerasız testler (yapay iskeletlerle)
├── notebook/
│   └── egzersiz_takip.ipynb     Jupyter: adım adım anlatım, web kamerası ile canlı deneme, grafikler
├── app/                         ← TELEFONDAN AÇILAN UYGULAMA (Streamlit)
│   ├── app.py                   arayüz: giriş, hasta ekranı, canlı kamera, fizyoterapist paneli
│   ├── db.py                    SQLite veritabanı (kullanıcı, program, oturum, not)
│   └── tts.py                   Türkçe sesli geri bildirim (gTTS)
├── requirements.txt             Python paketleri
└── packages.txt                 Streamlit Cloud için sistem paketleri
```

## 2. Sistem nasıl çalışıyor? (Mimari)

```
 Telefon kamerası ──WebRTC──►  Python sunucu (Streamlit + streamlit-webrtc)
                                 │
                                 ├─ 1. Kare al, ön kamerada aynala, 640 px'e küçült   (OpenCV)
                                 ├─ 2. BGR → RGB renk dönüşümü
                                 ├─ 3. MediaPipe BlazePose → 33 nokta (x, y, görünürlük)
                                 ├─ 4. EMA filtresi ile titreşim giderme
                                 ├─ 5. Eklem açıları / gövde eğimi / simetri hesapla
                                 ├─ 6. Kural tabanlı form kontrolü (+ debounce)
                                 ├─ 7. Durum makinesi: tekrar → set → dinlenme → bitiş
                                 └─ 8. İskelet + sayaç + uyarıyı kareye çiz ──WebRTC──► Telefon ekranı
                                          │
                                          ├─ Sesli uyarı (gTTS mp3) ───────────────► Telefon hoparlörü
                                          └─ Oturum özeti ─► SQLite ─► Fizyoterapist paneli
```

## 3. Aşama aşama proje

### Aşama 1: Poz tahmini (Pose Estimation)
MediaPipe **PoseLandmarker** (BlazePose CNN modeli) her karede 33 nokta verir. Bizim kullandıklarımız:
omuz (11, 12), dirsek (13, 14), bilek (15, 16), kalça (23, 24), diz (25, 26), ayak bileği (27, 28), ayak ucu (31, 32).
Koordinatlar 0–1 arası gelir. Bunları **piksele çeviriyoruz**, yoksa en-boy oranı açıları bozar.

### Aşama 2: Gürültü giderme
Model her karede noktaları birkaç piksel oynatır. **Üstel hareketli ortalama** uygulanır:
`p_yeni = α·p_ölçülen + (1−α)·p_önceki`, α = 0.5.

### Aşama 3: Öznitelik çıkarımı (açılar)
Üç nokta A–B–C için B'deki açı: `θ = arccos( (BA·BC) / (|BA||BC|) )`.
Ayrıca bir vektörün dikeyle yaptığı açı (gövde eğimi, üst kol salınımı) ve sol/sağ kol farkı (simetri) hesaplanır.

### Aşama 4: Tekrar sayımı (durum makinesi)
```
 [BAŞLANGIÇ] ──açı "başlama" eşiğini geçti──► [HAREKET]
 [HAREKET]   ──açı "bitiş" eşiğine döndü────► tekrarı değerlendir ──► [BAŞLANGIÇ]
```
Başlama ve bitiş eşikleri farklıdır (**histerezis**). Böylece eşik çevresindeki titreşim sahte tekrar saydırmaz.
Hareket sırasında ulaşılan **uç açı** kaydedilir; hedefe ulaşmadıysa "Daha derin çömel" gibi uyarı verilir.

### Aşama 5: Form kontrolü
Bir hata en az **4 ardışık karede** görülürse geçerli sayılır (debounce). Hata hareket sırasında **anında söylenir**.
Hatalı tekrar sete **sayılmaz**, yalnızca doğru tekrarlar hedefe ilerler.

| Egzersiz | Kamera | Ana açı | Başlama | Bitiş | Tam tekrar | Kontrol edilen hatalar |
|---|---|---|---|---|---|---|
| Squat | yandan | kalça–diz–ayak bileği | < 140° | > 160° | ≤ 100° | gövde dikeyden > 50°, diz ayak ucunu baldırın %25'inden fazla geçiyor, sığ çömelme |
| Biceps curl | yandan | omuz–dirsek–bilek | < 120° | > 150° | ≤ 60° | üst kol dikeyden > 35° (dirsek oynuyor), tam bükmeme |
| Omuz abdüksiyonu | önden | kalça–omuz–dirsek (2 kol ort.) | > 40° | < 25° | ≥ 80° | dirsek < 145°, kollar arası fark > 20°, gövde yana > 12°, kol > 115°, yetersiz kaldırma |
| Oturarak diz ekstansiyonu | yandan | kalça–diz–ayak bileği | > 115° | < 100° | ≥ 160° | gövde dikeyden > 25° (arkaya yaslanma), dizi tam düzleştirmeme |

**Tempo kontrolü (tüm egzersizler):** bir tekrar 0,8 saniyeden kısa sürerse "Daha yavaş ve kontrollü yap" denir ve tekrar sayılmaz.

Yandan çekimde kameraya daha iyi görünen taraf (sol/sağ) otomatik seçilir. Kişi kadrajdan çıkarsa "Tüm vücudun kamerada görünsün" denir.

### Aşama 6: Set ve dinlenme
Doğru tekrar sayısı hedefe ulaşınca "1. set tamamlandı, 30 saniye dinlen" denir. Dinlenmede yapılan hareketler sayılmaz, süre bitince yeni set başlar.

### Aşama 7: Geri bildirim
* **Ekranda:** iskelet (doğruysa yeşil, hatalıysa kırmızı), set, doğru tekrar, açı ve kırmızı uyarı bandı.
* **Sesli:** doğru tekrarda sayı ("3"), hatada uyarı cümlesi, set sonu ve bitiş anonsu.

### Aşama 8: Fizyoterapist takibi
* Fizyoterapist kayıt olunca 6 haneli bir **kod** alır. Hasta bu kodla kendisine bağlanır.
* Fizyoterapist **program atar** (egzersiz, set, tekrar, dinlenme, not).
* Her oturum veritabanına kaydedilir: doğru/yanlış sayısı, başarı oranı, hata dağılımı, **her tekrarın uç açısı ve hataları**.
* Panelde: hasta listesi, başarı oranı grafiği, en sık hatalar grafiği, oturum ve tekrar ayrıntıları, hastaya not gönderme.

---

## 4. Kurulum (bilgisayar)

Python **3.10, 3.11 veya 3.12** kullanın (MediaPipe yeni sürümlerde sorun çıkarabilir).

```bash
cd egzersiz_takip
python -m venv venv
venv\Scripts\activate            # Windows   (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt
pip install jupyter matplotlib pyttsx3
```

### 4a. Önce testler (kamera gerekmez)
```bash
cd core
python test_exercise_core.py      # "TÜM TESTLER GEÇTİ" yazmalı
```

### 4b. Jupyter Notebook ile web kamerasından deneme
```bash
cd notebook
jupyter notebook egzersiz_takip.ipynb
```
Hücreleri sırayla çalıştırın. 5. bölümde kamera penceresi açılır, **q** ile çıkılır. 6. bölüm raporu ve grafikleri çizer.
İlk çalıştırmada model (~6–9 MB) otomatik iner.

### 4c. Uygulamayı bilgisayarda açma
```bash
streamlit run app/app.py
```
Tarayıcıda `http://localhost:8501` açılır. Hazır hesaplar: **hasta / 1234** ve **fizyo / 1234** (fizyoterapist kodu `DEMO01`).

## 5. Telefondan açma

Tarayıcılar kamerayı yalnızca **HTTPS** adreslerinde açar. Üç yol var:

**Yol 1: Streamlit Community Cloud (ücretsiz, önerilen)**
1. Klasörü GitHub'a yükleyin (`.gitignore` hazır).
2. https://share.streamlit.io → *Create app* → reponuzu seçin, **Main file path: `app/app.py`**.
3. *Advanced settings* → **Python 3.11** seçin → *Deploy*.
4. Verilen `https://....streamlit.app` adresini telefonda açın.
   > Not: Bulutta SQLite dosyası uygulama yeniden başlayınca sıfırlanabilir. Sunum için yeterlidir.

**Yol 2: ngrok (bilgisayar sunucu, telefon istemci)**
```bash
streamlit run app/app.py
ngrok http 8501          # verdiği https adresini telefonda açın
```

**Yol 3: Aynı Wi-Fi + kendinden imzalı sertifika**
```bash
openssl req -x509 -newkey rsa:2048 -nodes -keyout key.pem -out cert.pem -days 30 -subj "/CN=local"
streamlit run app/app.py --server.sslCertFile cert.pem --server.sslKeyFile key.pem --server.address 0.0.0.0
```
Telefonda `https://BILGISAYAR_IP:8501` açın, güvenlik uyarısında "yine de devam et" deyin.

**Bağlantı kurulmuyorsa** (özellikle mobil veride): WebRTC için TURN sunucusu gerekir. Ücretsiz bir TURN hesabı
(ör. Metered, Twilio) alıp `.streamlit/secrets.toml` dosyasına yazın:
```toml
[turn]
urls = ["turn:SUNUCU:3478"]
username = "kullanici"
credential = "sifre"
```

### Telefonda kullanım
1. **hasta / 1234** ile giriş → *Egzersiz* sekmesi → programdan egzersizi seçin.
2. Telefonu sabitleyin (squat ve curl için **yandan**, abdüksiyon için **önden**), 2–3 m geri çekilin.
3. **BAŞLA**'ya basın, kamera izni verin. Ekranda iskelet, sayaç ve uyarılar görünür. Sesli yönlendirme açıksa sayılar ve uyarılar okunur.
4. Program bitince oturum otomatik kaydedilir (yarıda bırakırsanız **Oturumu kaydet**).
5. Çıkış yapıp **fizyo / 1234** ile girin → *Hastalarım* → grafikler, hatalar, tekrar ayrıntıları, not gönderme.

> Ses: Android Chrome'da çalışır. iPhone Safari otomatik ses çalmayı engelleyebilir. Yazılı uyarılar her cihazda görünür.

## 6. Sunum önerisi (5 dakika)
1. Mimari şeması (bölüm 2) ve görüntü işleme adımları.
2. Notebook: açı formülü, testlerin geçmesi, açı–zaman grafiği (yeşil = doğru, kırmızı = sayılmayan tekrar).
3. Telefonda canlı demo: 2 doğru squat, 1 sığ squat ("Daha derin çömel"), 1 öne eğilerek ("Gövdeni dik tut").
4. Fizyoterapist paneli: oturumun düştüğünü, hata grafiğini ve tekrar tablosunu göster.

## 7. Sınırlılıklar ve geliştirme fikirleri
* Kurallar eşik tabanlıdır. Eşikler hastaya göre fizyoterapist tarafından ayarlanabilir hale getirilebilir.
* Tek kamera 2B açı ölçer, kameraya göre duruş açısı sonucu etkiler. MediaPipe'ın `world_landmarks` (3B) çıktısı kullanılabilir.
* Toplanan açı serileriyle makine öğrenmesi (ör. DTW, LSTM) tabanlı hata sınıflandırma eklenebilir.
* Daha fazla egzersiz: `core/exercise_core.py` içinde yeni bir `Exercise` sınıfı yazıp `EXERCISES`'e eklemek yeterli.
