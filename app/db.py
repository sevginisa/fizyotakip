"""
db.py  -  SQLite veritabanı katmanı
Tablolar: users, programs, sessions, notes
"""
from __future__ import annotations

import hashlib
import json
import os
import secrets
import sqlite3
import string
from datetime import datetime
from typing import Optional

DB_PATH = os.environ.get("EGZERSIZ_DB", os.path.join(os.path.dirname(os.path.abspath(__file__)), "egzersiz.db"))

SCHEMA = """
CREATE TABLE IF NOT EXISTS users(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE NOT NULL,
    pw_hash TEXT NOT NULL,
    salt TEXT NOT NULL,
    full_name TEXT NOT NULL,
    role TEXT NOT NULL CHECK(role IN ('hasta','fizyoterapist')),
    physio_id INTEGER REFERENCES users(id),
    physio_code TEXT UNIQUE,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS programs(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id INTEGER NOT NULL REFERENCES users(id),
    exercise TEXT NOT NULL,
    reps INTEGER NOT NULL,
    sets INTEGER NOT NULL,
    rest_sec INTEGER NOT NULL,
    note TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id INTEGER NOT NULL REFERENCES users(id),
    exercise TEXT NOT NULL,
    created_at TEXT NOT NULL,
    target_reps INTEGER, target_sets INTEGER, completed_sets INTEGER,
    correct INTEGER, wrong INTEGER, success_rate REAL, duration_sec REAL,
    finished INTEGER, errors_json TEXT, reps_json TEXT
);
CREATE TABLE IF NOT EXISTS notes(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    physio_id INTEGER NOT NULL REFERENCES users(id),
    patient_id INTEGER NOT NULL REFERENCES users(id),
    text TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M")


def conn() -> sqlite3.Connection:
    c = sqlite3.connect(DB_PATH, check_same_thread=False)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA foreign_keys = ON")
    return c


def init_db():
    with conn() as c:
        c.executescript(SCHEMA)
        if c.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 0:
            _seed(c)


def _hash(pw: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", pw.encode(), salt.encode(), 120_000).hex()


def _new_code(c) -> str:
    while True:
        code = "".join(secrets.choice(string.ascii_uppercase + string.digits) for _ in range(6))
        if not c.execute("SELECT 1 FROM users WHERE physio_code=?", (code,)).fetchone():
            return code


# ------------------------------------------------------------------ kullanıcı
def create_user(username, password, full_name, role, physio_code: str = "") -> tuple[bool, str]:
    username = username.strip().lower()
    if len(username) < 3 or len(password) < 4:
        return False, "Kullanıcı adı en az 3, şifre en az 4 karakter olmalı."
    with conn() as c:
        if c.execute("SELECT 1 FROM users WHERE username=?", (username,)).fetchone():
            return False, "Bu kullanıcı adı alınmış."
        physio_id, code = None, None
        if role == "hasta" and physio_code.strip():
            r = c.execute("SELECT id FROM users WHERE physio_code=? AND role='fizyoterapist'",
                          (physio_code.strip().upper(),)).fetchone()
            if not r:
                return False, "Fizyoterapist kodu bulunamadı."
            physio_id = r["id"]
        if role == "fizyoterapist":
            code = _new_code(c)
        salt = secrets.token_hex(8)
        c.execute("INSERT INTO users(username,pw_hash,salt,full_name,role,physio_id,physio_code,created_at)"
                  " VALUES(?,?,?,?,?,?,?,?)",
                  (username, _hash(password, salt), salt, full_name.strip(), role, physio_id, code, _now()))
    return True, "Kayıt başarılı, giriş yapabilirsiniz."


def login(username, password) -> Optional[dict]:
    with conn() as c:
        r = c.execute("SELECT * FROM users WHERE username=?", (username.strip().lower(),)).fetchone()
    if r and secrets.compare_digest(r["pw_hash"], _hash(password, r["salt"])):
        return dict(r)
    return None


def get_user(uid) -> Optional[dict]:
    with conn() as c:
        r = c.execute("SELECT * FROM users WHERE id=?", (uid,)).fetchone()
    return dict(r) if r else None


def link_physio(patient_id, code) -> tuple[bool, str]:
    with conn() as c:
        r = c.execute("SELECT id, full_name FROM users WHERE physio_code=? AND role='fizyoterapist'",
                      (code.strip().upper(),)).fetchone()
        if not r:
            return False, "Kod bulunamadı."
        c.execute("UPDATE users SET physio_id=? WHERE id=?", (r["id"], patient_id))
    return True, f"{r['full_name']} artık fizyoterapistiniz."


def patients_of(physio_id) -> list[dict]:
    with conn() as c:
        rows = c.execute("""
            SELECT u.id, u.full_name, u.username,
                   COUNT(s.id) AS oturum, MAX(s.created_at) AS son_oturum,
                   ROUND(AVG(s.success_rate),1) AS ort_basari
            FROM users u LEFT JOIN sessions s ON s.patient_id = u.id
            WHERE u.physio_id=? GROUP BY u.id ORDER BY u.full_name""", (physio_id,)).fetchall()
    return [dict(r) for r in rows]


# ------------------------------------------------------------------ program
def add_program(patient_id, exercise, reps, sets, rest_sec, note=""):
    with conn() as c:
        c.execute("INSERT INTO programs(patient_id,exercise,reps,sets,rest_sec,note,created_at)"
                  " VALUES(?,?,?,?,?,?,?)", (patient_id, exercise, reps, sets, rest_sec, note, _now()))


def delete_program(pid):
    with conn() as c:
        c.execute("DELETE FROM programs WHERE id=?", (pid,))


def program_of(patient_id) -> list[dict]:
    with conn() as c:
        rows = c.execute("SELECT * FROM programs WHERE patient_id=? ORDER BY id", (patient_id,)).fetchall()
    return [dict(r) for r in rows]


# ------------------------------------------------------------------ oturum
def save_session(patient_id, s: dict) -> int:
    with conn() as c:
        cur = c.execute("""INSERT INTO sessions(patient_id,exercise,created_at,target_reps,target_sets,
                completed_sets,correct,wrong,success_rate,duration_sec,finished,errors_json,reps_json)
                VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                        (patient_id, s["egzersiz"], _now(), s["hedef_tekrar"], s["hedef_set"],
                         s["tamamlanan_set"], s["dogru"], s["yanlis"], s["basari_orani"], s["sure_sn"],
                         int(s["bitti"]), json.dumps(s["hatalar"], ensure_ascii=False),
                         json.dumps(s["tekrarlar"], ensure_ascii=False)))
        return cur.lastrowid


def sessions_of(patient_id) -> list[dict]:
    with conn() as c:
        rows = c.execute("SELECT * FROM sessions WHERE patient_id=? ORDER BY id DESC", (patient_id,)).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["errors"] = json.loads(d.pop("errors_json") or "{}")
        d["reps"] = json.loads(d.pop("reps_json") or "[]")
        out.append(d)
    return out


# ------------------------------------------------------------------ notlar
def add_note(physio_id, patient_id, text):
    with conn() as c:
        c.execute("INSERT INTO notes(physio_id,patient_id,text,created_at) VALUES(?,?,?,?)",
                  (physio_id, patient_id, text.strip(), _now()))


def notes_for(patient_id) -> list[dict]:
    with conn() as c:
        rows = c.execute("""SELECT n.*, u.full_name AS fizyo FROM notes n JOIN users u ON u.id=n.physio_id
                            WHERE n.patient_id=? ORDER BY n.id DESC""", (patient_id,)).fetchall()
    return [dict(r) for r in rows]


# ------------------------------------------------------------------ demo verisi
def _seed(c):
    """Sunum için hazır hesaplar: fizyo/1234 ve hasta/1234"""
    s1, s2 = secrets.token_hex(8), secrets.token_hex(8)
    c.execute("INSERT INTO users(username,pw_hash,salt,full_name,role,physio_code,created_at)"
              " VALUES('fizyo',?,?,'Dr. Fzt. Ayşe Yılmaz','fizyoterapist','DEMO01',?)",
              (_hash("1234", s1), s1, _now()))
    fid = c.execute("SELECT id FROM users WHERE username='fizyo'").fetchone()[0]
    c.execute("INSERT INTO users(username,pw_hash,salt,full_name,role,physio_id,created_at)"
              " VALUES('hasta',?,?,'Mehmet Demir','hasta',?,?)", (_hash("1234", s2), s2, fid, _now()))
    hid = c.execute("SELECT id FROM users WHERE username='hasta'").fetchone()[0]
    for ex, r, s in [("squat", 10, 3), ("abduction", 12, 2), ("curl", 10, 3)]:
        c.execute("INSERT INTO programs(patient_id,exercise,reps,sets,rest_sec,note,created_at)"
                  " VALUES(?,?,?,?,30,'',?)", (hid, ex, r, s, _now()))
