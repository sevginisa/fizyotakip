"""
tts.py  -  Türkçe sesli geri bildirim (gTTS -> mp3)
Üretilen sesler bellekte önbelleklenir; sık kullanılanlar oturum başında
arka planda hazırlanır ki konuşma gecikmesin.
"""
import io
import threading

_cache: dict = {}
_lock = threading.Lock()


def tts_mp3(text: str):
    with _lock:
        if text in _cache:
            return _cache[text]
    data = None
    try:
        from gtts import gTTS
        buf = io.BytesIO()
        gTTS(text, lang="tr").write_to_fp(buf)
        data = buf.getvalue()
    except Exception as e:  # internet yoksa ya da gTTS kurulu değilse
        print("TTS hatası:", e)
    with _lock:
        _cache[text] = data
    return data


def prewarm(texts):
    def work():
        for t in texts:
            if t:
                tts_mp3(t)
    threading.Thread(target=work, daemon=True).start()
