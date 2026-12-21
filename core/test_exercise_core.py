"""
Çekirdeğin sentetik (yapay) pozlarla testi.
Kamera/MediaPipe olmadan, açısı bilinen iskeletler üretip sayacı doğrularız.
Çalıştırma:  python test_exercise_core.py
"""
import math
from exercise_core import EXERCISES, LM, RepCounter, angle_3p, event_to_speech

FPS = 30


def blank():
    return [(0.0, 0.0, 0.0)] * 33


def put(lms, name, p, vis=0.99):
    lms[LM[name]] = (p[0], p[1], vis)


def rot_pick(origin, u, theta_deg, length, prefer_x=+1):
    """u yönünü ±theta döndürüp, x yönü tercihine uyan noktayı döndürür."""
    base = math.atan2(u[1], u[0])
    best = None
    for sgn in (1, -1):
        a = base + sgn * math.radians(theta_deg)
        q = (origin[0] + length * math.cos(a), origin[1] + length * math.sin(a))
        if best is None or (q[0] - origin[0]) * prefer_x > (best[0] - origin[0]) * prefer_x:
            best = q
    return best


def squat_pose(knee_angle, lean=25.0, shin_factor=0.3):
    lms = blank()
    ankle, foot = (300.0, 800.0), (360.0, 800.0)
    phi = math.radians((180 - knee_angle) * shin_factor)
    knee = (ankle[0] + 200 * math.sin(phi), ankle[1] - 200 * math.cos(phi))
    u = (ankle[0] - knee[0], ankle[1] - knee[1])
    hip = rot_pick(knee, u, knee_angle, 200, prefer_x=-1)  # kalça geride
    sh = (hip[0] + 250 * math.sin(math.radians(lean)), hip[1] - 250 * math.cos(math.radians(lean)))
    for n, p in [("r_ankle", ankle), ("r_foot", foot), ("r_knee", knee), ("r_hip", hip), ("r_shoulder", sh)]:
        put(lms, n, p)
    assert abs(angle_3p(hip, knee, ankle) - knee_angle) < 0.5
    return lms


def curl_pose(elbow_angle, swing=5.0):
    lms = blank()
    sh, hip = (300.0, 300.0), (300.0, 600.0)
    s = math.radians(swing)
    el = (sh[0] + 150 * math.sin(s), sh[1] + 150 * math.cos(s))
    u = (sh[0] - el[0], sh[1] - el[1])
    wr = rot_pick(el, u, elbow_angle, 130, prefer_x=+1)
    for n, p in [("r_shoulder", sh), ("r_hip", hip), ("r_elbow", el), ("r_wrist", wr)]:
        put(lms, n, p)
    return lms


def abd_pose(arm_angle, right_offset=0.0, elbow_bend=0.0, trunk=0.0):
    lms = blank()
    t = math.radians(trunk)
    for side, sx, hx, sign, off in [("l", 250, 270, -1, 0.0), ("r", 350, 330, +1, right_offset)]:
        hip = (hx, 600.0)
        sh = (sx + 300 * math.sin(t), 300.0)
        a = math.radians(arm_angle + off)
        el = (sh[0] + sign * 140 * math.sin(a), sh[1] + 140 * math.cos(a))
        a2 = a + math.radians(elbow_bend)
        wr = (el[0] + sign * 130 * math.sin(a2), el[1] + 130 * math.cos(a2))
        for n, p in [("shoulder", sh), ("hip", hip), ("elbow", el), ("wrist", wr)]:
            put(lms, f"{side}_{n}", p)
    return lms


def knee_ext_pose(knee_angle, lean=5.0):
    """Sandalyede oturan kişi: uyluk yatay, kaval kemiği diz açısına göre öne kalkar."""
    lms = blank()
    hip, knee = (300.0, 500.0), (450.0, 500.0)
    u = (hip[0] - knee[0], hip[1] - knee[1])
    base = math.atan2(u[1], u[0])
    cands = []
    for sgn in (1, -1):
        a = base + sgn * math.radians(knee_angle)
        cands.append((knee[0] + 160 * math.cos(a), knee[1] + 160 * math.sin(a)))
    ankle = max(cands, key=lambda q: q[1])            # ayak aşağıda/önde
    sh = (hip[0] + 250 * math.sin(math.radians(-lean)), hip[1] - 250 * math.cos(math.radians(lean)))
    for n, p in [("r_hip", hip), ("r_knee", knee), ("r_ankle", ankle), ("r_shoulder", sh)]:
        put(lms, n, p)
    assert abs(angle_3p(hip, knee, ankle) - knee_angle) < 0.5
    return lms


def sweep(a_from, a_to, sec=1.0):
    n = int(sec * FPS)
    return [a_from + (a_to - a_from) * i / (n - 1) for i in range(n)]


def run(counter, frames, t0=0.0):
    t = t0
    events = []
    res = None
    for lms in frames:
        res = counter.update(lms, t)
        events += res.events
        t += 1.0 / FPS
    return res, events, t


def reps(pose_fn, rest, peak, n, sec=1.0, **kw):
    frames = []
    for _ in range(n):
        frames += [pose_fn(a, **kw) for a in sweep(rest, peak, sec) + sweep(peak, rest, sec)]
        frames += [pose_fn(rest, **kw)] * 10
    return frames


def test_squat():
    c = RepCounter(EXERCISES["squat"], target_reps=5, target_sets=1)
    res, ev, _ = run(c, reps(squat_pose, 175, 85, 5))
    assert c.total_correct == 5 and c.total_wrong == 0, c.summary()
    assert res.stage == "finished"
    # sığ squat
    c = RepCounter(EXERCISES["squat"], target_reps=5, target_sets=1)
    run(c, reps(squat_pose, 175, 120, 3))
    assert c.total_correct == 0 and c.total_wrong == 3
    assert c.error_totals == {"squat_shallow": 3}, c.error_totals
    # öne eğilme
    c = RepCounter(EXERCISES["squat"], target_reps=5, target_sets=1)
    run(c, reps(squat_pose, 175, 85, 2, lean=65))
    assert c.error_totals.get("torso_lean") == 2, c.error_totals
    # diz ayak ucunu geçiyor
    c = RepCounter(EXERCISES["squat"], target_reps=5, target_sets=1)
    run(c, reps(squat_pose, 175, 85, 2, shin_factor=0.6))
    assert c.error_totals.get("knee_over_toe") == 2, c.error_totals
    print("squat OK")


def test_curl():
    c = RepCounter(EXERCISES["curl"], target_reps=4, target_sets=1)
    run(c, reps(curl_pose, 170, 40, 4))
    assert c.total_correct == 4, c.summary()
    c = RepCounter(EXERCISES["curl"], target_reps=4, target_sets=1)
    run(c, reps(curl_pose, 170, 40, 2, swing=50))
    assert c.error_totals.get("elbow_swing") == 2, c.error_totals
    c = RepCounter(EXERCISES["curl"], target_reps=4, target_sets=1)
    run(c, reps(curl_pose, 170, 90, 2))
    assert c.error_totals == {"curl_shallow": 2}, c.error_totals
    print("curl OK")


def test_abduction():
    c = RepCounter(EXERCISES["abduction"], target_reps=3, target_sets=1)
    run(c, reps(abd_pose, 10, 90, 3))
    assert c.total_correct == 3, c.summary()
    for kw, code in [({"right_offset": -30}, "asymmetric"), ({"elbow_bend": 60}, "elbow_bent"),
                     ({"trunk": 20}, "trunk_lean")]:
        c = RepCounter(EXERCISES["abduction"], target_reps=3, target_sets=1)
        run(c, reps(abd_pose, 10, 90, 2, **kw))
        assert c.error_totals.get(code) == 2, (code, c.error_totals)
    c = RepCounter(EXERCISES["abduction"], target_reps=3, target_sets=1)
    run(c, reps(abd_pose, 10, 130, 1))
    assert "too_high" in c.error_totals
    c = RepCounter(EXERCISES["abduction"], target_reps=3, target_sets=1)
    run(c, reps(abd_pose, 10, 60, 1))
    assert c.error_totals == {"abd_shallow": 1}
    print("abduction OK")


def test_knee_extension():
    c = RepCounter(EXERCISES["knee_ext"], target_reps=3, target_sets=1)
    run(c, reps(knee_ext_pose, 90, 172, 3))
    assert c.total_correct == 3, c.summary()
    c = RepCounter(EXERCISES["knee_ext"], target_reps=3, target_sets=1)
    run(c, reps(knee_ext_pose, 90, 140, 2))
    assert c.error_totals == {"knee_ext_shallow": 2}, c.error_totals
    c = RepCounter(EXERCISES["knee_ext"], target_reps=3, target_sets=1)
    run(c, reps(knee_ext_pose, 90, 172, 2, lean=40))
    assert c.error_totals.get("seated_lean") == 2, c.error_totals
    print("diz ekstansiyonu OK")


def test_tempo():
    # 0.25 sn iniş + 0.25 sn çıkış = çok hızlı tekrar
    c = RepCounter(EXERCISES["squat"], target_reps=5, target_sets=1)
    run(c, reps(squat_pose, 175, 85, 2, sec=0.25))
    assert c.total_correct == 0 and c.error_totals.get("too_fast") == 2, c.error_totals
    # normal tempo sayılır
    c = RepCounter(EXERCISES["curl"], target_reps=5, target_sets=1)
    run(c, reps(curl_pose, 170, 40, 2, sec=1.0))
    assert c.total_correct == 2
    print("tempo OK")


def test_sets_rest_and_visibility():
    c = RepCounter(EXERCISES["squat"], target_reps=2, target_sets=2, rest_sec=5)
    res, ev, t = run(c, reps(squat_pose, 175, 85, 2))
    assert res.stage == "rest" and ("set_done", 1) in ev
    # dinlenmede yapılan tekrar sayılmaz
    res, ev, t = run(c, reps(squat_pose, 175, 85, 1), t0=t)
    assert c.total_correct == 2
    res, ev, t = run(c, [squat_pose(175)] * (5 * FPS), t0=t)
    assert ("set_start", 2) in ev and res.stage == "exercise"
    res, ev, t = run(c, reps(squat_pose, 175, 85, 2), t0=t)
    assert res.stage == "finished" and ("finished",) in ev
    s = c.summary()
    assert s["tamamlanan_set"] == 2 and s["dogru"] == 4 and s["basari_orani"] == 100.0
    # kişi kadrajdan çıkınca
    c = RepCounter(EXERCISES["squat"])
    res, ev, _ = run(c, [None] * 20)
    assert res.live_errors == ["not_visible"] and ("error", "not_visible") in ev
    print("set/dinlenme/görünürlük OK")


def test_speech():
    assert event_to_speech(("rep_correct", 3)) == "3"
    assert event_to_speech(("rep_wrong", ["squat_shallow"])).startswith("Sayılmadı")
    assert event_to_speech(("error", "torso_lean")) == "Gövdeni daha dik tut"
    assert event_to_speech(("rep_wrong", ["too_fast"])) == "Sayılmadı. Daha yavaş ve kontrollü yap"
    print("konuşma OK")


if __name__ == "__main__":
    test_squat()
    test_curl()
    test_abduction()
    test_knee_extension()
    test_tempo()
    test_sets_rest_and_visibility()
    test_speech()
    print("\nTÜM TESTLER GEÇTİ")
