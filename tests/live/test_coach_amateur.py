"""Aceptación de las frases de la ola 4 (ESPEC_AMATEUR §3.1, §3.3, §3.4 y §3.5) que no dependen de las hojas nuevas.

Cada frase nueva tiene su error inyectado en el sintético (estados verdad + 2 cm de ruido): se exige que se avise en
≥ 90 % de los intentos (10 tramos distintos), en ≤ 2,5 s (≤ 1,5 s las de seguridad), y que no se avise antes.
"""
from __future__ import annotations

import numpy as np
import pytest

from roca.data import synth
from roca.live.contracts import N_H, PRIORITY_SAFETY
from roca.core.skeleton import HORSE_KP, RIDER_KP
from tests.live.conftest import gt_state

coach_mod = pytest.importorskip("roca.live.coach")
catalog_mod = pytest.importorskip("roca.live.catalog")

FPS = 25.0
# mundo de alevines con el jinete sintético a dos manos: ver la nota de ALEVINES en test_coach.py
ALEVINES = {"categoria": "alevines", "anticipar": False}


def _kw(kw):
    """Opciones del Coach: las de alevines, salvo que el test pida otra categoría o riendas."""
    kw = dict(kw or {})
    base = {"anticipar": False} if ("categoria" in kw or "riendas" in kw) else dict(ALEVINES)
    if "riendas" in kw and "categoria" not in kw:
        base["categoria"] = "alevines"
    return {**base, **kw}
PRE_S = 6.5        # el Coach arranca 6,5 s antes del error (arranque + ventanas largas)
ERR_S = 3.5        # el error dura 3,5 s
N_TRIALS = 10


def R(n):
    return N_H + RIDER_KP.index(n)


def Hx(n):
    return HORSE_KP.index(n)


UPPER = [R(n) for n in ("head", "neck", "L_shoulder", "R_shoulder", "L_elbow", "R_elbow", "L_hand", "R_hand")]
HEAD = [Hx(n) for n in ("poll", "nose", "eye", "throat")]
FOOT = [R(n) for n in ("L_ankle", "R_ankle", "L_heel", "R_heel", "L_toe", "R_toe")]
TORSO = [Hx(n) for n in ("withers", "chest", "mid_back", "croup", "tail_base", "LF_shoulder", "RF_shoulder",
                         "LH_hip", "RH_hip")]
HIND = [Hx(n) for n in ("croup", "tail_base", "tail_tip", "LH_hip", "LH_hock", "LH_fetlock", "LH_hoof",
                        "RH_hip", "RH_hock", "RH_fetlock", "RH_hoof")]
UP = np.array([0, 0, 1.0])


def frames_of(w):
    yaw = w["gt"]["gt"]["yaw"]
    fam = np.array([synth.family(g) for g in w["gt"]["gt"]["gait"]])
    turn = np.degrees(np.gradient(np.unwrap(yaw))) * FPS
    return fam, turn


def onsets(w, gait, kind, n=N_TRIALS, need_s=PRE_S + ERR_S + 1.0, start_s=0.0):
    """Instantes de inicio (frame del error) en tramos de `gait` y de tipo "recta" | "curva" | "cualquiera"."""
    fam, turn = frames_of(w)
    pre, need = int(PRE_S * FPS), int(need_s * FPS)
    ok = fam == gait
    if kind == "recta":
        ok &= np.abs(turn) < 2.0
    elif kind == "curva":
        ok &= np.abs(turn) > 18.0
    # la ventana [f-pre, f-pre+need) entera en el mismo aire, y la zona del error del tipo pedido
    good = []
    F = len(fam)
    f = int(start_s * FPS) + pre
    while f + need - pre < F and len(good) < 4 * n:
        a, b = f - pre, f - pre + need
        if (fam[a:b] == gait).all() and ok[f:f + int(ERR_S * FPS)].all():
            good.append(f)
            f += int(1.2 * FPS)      # tramos que se solapan: el error empieza en otro punto del recorrido
        else:
            f += 5
    assert len(good) >= n, f"solo hay {len(good)} tramos de {gait}/{kind}"
    idx = np.linspace(0, len(good) - 1, n).round().astype(int)
    return [good[i] for i in idx]


def run(w, X, on, coach_kw=None, mutate=None, seed=0, pre_s=PRE_S, post_s=ERR_S + 1.0):
    coach = coach_mod.Coach(FPS, **_kw(coach_kw))
    rng = np.random.default_rng(seed)
    cues = []
    for f in range(on - int(pre_s * FPS), min(on + int(post_s * FPS), len(X))):
        st = gt_state(w, f, 0.02, rng, X)
        if mutate:
            mutate(st, f)
        cues += coach.update(st)
    return coach, cues


def detection(w, key, inject, gait, kind, coach_kw=None, mutate_factory=None, max_delay=2.5, base_X=None):
    """Proporción de intentos con el aviso `key` a ≤ max_delay s del inicio del error, sin avisarlo antes."""
    hits, delays, early = 0, [], []
    for i, on in enumerate(onsets(w, gait, kind)):
        X = (w["X"] if base_X is None else base_X).copy()
        rng = np.random.default_rng(100 + i)
        inject(X, on, on + int(ERR_S * FPS), rng)
        mut = mutate_factory(on) if mutate_factory else None
        _, cues = run(w, X, on, coach_kw, mut, seed=i)
        t_on = on / FPS
        before = [c for c in cues if c.key == key and c.t < t_on]
        after = [c for c in cues if c.key == key and t_on <= c.t <= t_on + max_delay + 1e-6]
        if before:
            early.append(round(before[0].t - t_on, 2))
        if after and not before:
            hits += 1
            delays.append(round(after[0].t - t_on, 2))
    print(f"{key}: {hits}/{N_TRIALS}, retardos {delays}, antes {early}")
    return hits / N_TRIALS, delays


# ----------------------------------------------------------------------------- inyecciones
def _fwd_left(w, f):
    yaw = w["gt"]["gt"]["yaw"][f]
    return np.array([np.cos(yaw), np.sin(yaw), 0.0]), np.array([-np.sin(yaw), np.cos(yaw), 0.0])


def _rot_about(p, c, axis, ang):
    """Rota el punto p alrededor del eje `axis` (unitario) que pasa por c."""
    v = p - c
    k = axis / np.linalg.norm(axis)
    return c + v * np.cos(ang) + np.cross(k, v) * np.sin(ang) + k * (k @ v) * (1 - np.cos(ang))


def inj_lateral_lean(w, deg):
    def f(X, a, b, rng):
        for i in range(a, b):
            fwd, _ = _fwd_left(w, i)
            pel = (X[i, R("L_hip")] + X[i, R("R_hip")]) / 2
            for j in UPPER:
                X[i, j] = _rot_about(X[i, j], pel, fwd, np.radians(-deg))
    return f


def inj_collapse(X, a, b, rng):
    for j in (R("L_shoulder"), R("L_elbow"), R("L_hand")):
        X[a:b, j] -= 0.09 * UP


def inj_shoulders_out(w, deg=16.0):
    def f(X, a, b, rng):
        fam, turn = frames_of(w)
        for i in range(a, b):
            neck = X[i, R("neck")]
            ang = -np.sign(turn[i]) * np.radians(deg)
            for j in (R("L_shoulder"), R("R_shoulder"), R("L_elbow"), R("R_elbow")):
                X[i, j] = _rot_about(X[i, j], neck, UP, ang)
    return f


def inj_hands_high(X, a, b, rng):
    # las dos manos (y los codos) 22 cm más altas: con el jinete sintético a dos manos (V4), subir solo la izquierda
    # es «Manos a la misma altura», que gana con razón; el error de «Manos más bajas» es llevar las dos altas
    for j in (R("L_hand"), R("L_elbow"), R("R_hand"), R("R_elbow")):
        X[a:b, j] += 0.22 * UP


def two_hands_X(w, gap=0.12, drop=0.0):
    """Jinete a dos manos: la derecha junto a la izquierda, `gap` m a su derecha."""
    X = w["X"].copy()
    yaw = w["gt"]["gt"]["yaw"]
    left = np.column_stack([-np.sin(yaw), np.cos(yaw), np.zeros(len(yaw))])
    X[:, R("R_hand")] = X[:, R("L_hand")] - gap * left - drop * UP
    return X


def inj_hands_apart(w):
    def f(X, a, b, rng):
        for i in range(a, b):
            _, left = _fwd_left(w, i)
            X[i, R("R_hand")] = X[i, R("L_hand")] - 0.42 * left
    return f


def inj_hands_unlevel(X, a, b, rng):
    X[a:b, R("R_hand")] -= 0.14 * UP


def inj_elbow_out(w):
    def f(X, a, b, rng):
        for i in range(a, b):
            _, left = _fwd_left(w, i)
            X[i, R("L_elbow")] += 0.16 * left       # los dos codos hacia fuera
            X[i, R("R_elbow")] -= 0.16 * left
    return f


def inj_leg_jitter(w):
    def f(X, a, b, rng):
        t = np.arange(b - a) / FPS
        osc = 0.14 * np.sin(2 * np.pi * 1.6 * t) + rng.normal(0, 0.02, len(t))
        for k, i in enumerate(range(a, b)):
            fwd, _ = _fwd_left(w, i)
            for j in FOOT:
                X[i, j] += osc[k] * fwd
    return f


def inj_low_poll(X, a, b, rng):
    for i in range(a, b):
        drop = (X[i, Hx("poll"), 2] - X[i, Hx("withers"), 2]) - 0.12
        for j in HEAD:
            X[i, j] -= drop * UP


def inj_head_high(w, deg=32.0):
    def f(X, a, b, rng):
        for i in range(a, b):
            _, left = _fwd_left(w, i)
            poll = X[i, Hx("poll")]
            for j in (Hx("nose"), Hx("eye"), Hx("throat")):
                X[i, j] = _rot_about(X[i, j], poll, left, -np.radians(deg))   # hacia delante y arriba
    return f


def inj_head_out(w, deg=16.0):
    def f(X, a, b, rng):
        fam, turn = frames_of(w)
        for i in range(a, b):
            wi = X[i, Hx("withers")]
            ang = -np.sign(turn[i]) * np.radians(deg)
            for j in HEAD:
                X[i, j] = _rot_about(X[i, j], wi, UP, ang)
    return f


def inj_haunches(w):
    def f(X, a, b, rng):
        for i in range(a, b):
            _, left = _fwd_left(w, i)
            for j in HIND:
                X[i, j] += 0.22 * left
    return f


def _bob_warp(X, a, b, warp):
    """Cambia el ritmo del movimiento vertical del tronco: z_bob(t) -> z_bob(warp(t)) (el jinete lo sigue)."""
    from scipy.ndimage import uniform_filter1d
    z = X[:, Hx("mid_back"), 2]
    base = uniform_filter1d(z, int(FPS))
    bob = z - base
    t = np.arange(len(z), dtype=float)
    seg = np.arange(a, b)
    new = np.interp(warp(seg.astype(float)), t, bob)
    d = new - bob[seg]
    for j in TORSO + [R(n) for n in RIDER_KP]:
        X[seg, j, 2] += d


def inj_tempo(factor):
    def f(X, a, b, rng):
        _bob_warp(X, a, b, lambda s: a + (s - a) * factor)
    return f


def inj_irregular(X, a, b, rng):
    # media zancada larga y la siguiente corta, alternando (como un caballo que "cojea"): fase deformada a la
    # mitad de la frecuencia del movimiento vertical del trote (~1,35 Hz)
    _bob_warp(X, a, b, lambda s: s + 0.06 * FPS * np.sin(2 * np.pi * 1.35 * (s - a) / FPS))


def inj_right_hand_on_reins(w):
    def f(X, a, b, rng):
        for i in range(a, b):
            _, left = _fwd_left(w, i)
            X[i, R("R_hand")] = X[i, R("L_hand")] - 0.05 * left
    return f


def inj_out_of_arena(w):
    def f(X, a, b, rng):
        for i in range(a, b):
            y = X[i, Hx("withers"), 1]
            X[i, :, 1] += 0.95 * np.sign(y)
    return f


def inj_rider_slip(w):
    def f(X, a, b, rng):
        for i in range(a, b):
            _, left = _fwd_left(w, i)
            X[i, N_H:] += 0.25 * left
    return f


def long_side_onsets(w, n=N_TRIALS):
    """Tramos en un lado largo de la pista, junto a la valla (|y| > 9 m), para 'Cuidado, la pista'."""
    y = w["X"][:, Hx("withers"), 1]
    fam, turn = frames_of(w)
    pre, err = int(PRE_S * FPS), int(ERR_S * FPS)
    good, f = [], pre
    while f + err + int(FPS) < len(y) and len(good) < 4 * n:
        if (np.abs(y[f - pre:f + err]) > 9.0).all() and (np.abs(turn[f:f + err]) < 2).all():
            good.append(f)
            f += int(1.2 * FPS)
        else:
            f += 5
    assert len(good) >= n, f"solo {len(good)} tramos junto a la valla"
    return [good[i] for i in np.linspace(0, len(good) - 1, n).round().astype(int)]


# ----------------------------------------------------------------------------- catálogo
def test_catalogo_amateur():
    cat = catalog_mod.CATALOG
    assert len(cat) >= 35, f"{len(cat)} frases < 35 (ESPEC_AMATEUR §3.1)"
    for k, c in cat.items():
        assert c.get("fuente"), f"'{k}' sin fuente"
        assert c.get("area"), f"'{k}' sin área"
        assert 1 <= len(c["text"].split()) <= 6, k
    for k in ("suelta_derecha", "cuidado_pista", "jinete_descolocado"):
        assert cat[k]["priority"] == PRIORITY_SAFETY, k
    assert cat["bien"]["tipo"] == "refuerzo"


# ----------------------------------------------------------------------------- una prueba por frase
CASES = [
    # clave, inyección (w -> f), aire, tramo, kwargs del Coach, base
    ("hombros_nivelados", lambda w: inj_lateral_lean(w, 12.0), "trot", "recta", None),
    ("cadera_colapsada", lambda w: inj_collapse, "trot", "recta", None),
    ("mira_dentro", lambda w: inj_shoulders_out(w), "trot", "curva", None),
    ("manos_altas", lambda w: inj_hands_high, "trot", "recta", None),
    ("codos_pegados", lambda w: inj_elbow_out(w), "trot", "recta", None),
    ("pierna_quieta", lambda w: inj_leg_jitter(w), "trot", "recta", None),
    ("nuca_arriba", lambda w: inj_low_poll, "trot", "recta", None),
    ("cabeza_alta", lambda w: inj_head_high(w), "trot", "recta", None),
    ("incurva_dentro", lambda w: inj_head_out(w), "trot", "curva", None),
    ("grupa_recta", lambda w: inj_haunches(w), "trot", "recta", None),
    ("jinete_descolocado", lambda w: inj_rider_slip(w), "trot", "recta", None),
]


@pytest.mark.parametrize("key,inj,gait,kind,kw", CASES, ids=[c[0] for c in CASES])
def test_frase_con_error_inyectado(ideal_world, key, inj, gait, kind, kw):
    w = ideal_world
    safety = catalog_mod.CATALOG[key]["priority"] == PRIORITY_SAFETY
    rate, delays = detection(w, key, inj(w), gait, kind, kw, max_delay=1.5 if safety else 2.5)
    assert rate >= 0.9, f"'{key}' detectado en {rate:.0%} (< 90 %)"


def test_manos_a_dos_manos(ideal_world):
    w = ideal_world
    base = two_hands_X(w)
    kw = {"riendas": "dos_manos"}
    r1, _ = detection(w, "manos_juntas", inj_hands_apart(w), "trot", "recta", kw, base_X=base)
    r2, _ = detection(w, "manos_nivel", inj_hands_unlevel, "trot", "recta", kw, base_X=base)
    assert r1 >= 0.9 and r2 >= 0.9, (r1, r2)


def test_suelta_la_derecha_solo_a_una_mano(ideal_world):
    w = ideal_world
    r, delays = detection(w, "suelta_derecha", inj_right_hand_on_reins(w), "trot", "recta",
                          {"categoria": "senior_domados"}, max_delay=1.5)
    assert r >= 0.9 and max(delays) <= 1.5, (r, delays)
    # a dos manos (iniciados) nunca: ni con la derecha en las riendas todo el recorrido
    X = two_hands_X(w, gap=0.05)
    coach = coach_mod.Coach(FPS, categoria="senior_iniciados")
    rng = np.random.default_rng(0)
    keys = []
    for f in range(0, len(X), 2):
        keys += [c.key for c in coach.update(gt_state(w, f, 0.02, rng, X))]
    assert "suelta_derecha" not in keys, keys


def test_cuidado_la_pista(ideal_world):
    w = ideal_world
    hits, delays = 0, []
    for i, on in enumerate(long_side_onsets(w)):
        X = w["X"].copy()
        inj_out_of_arena(w)(X, on, on + int(ERR_S * FPS), None)
        _, cues = run(w, X, on, seed=i)
        hit = [c for c in cues if c.key == "cuidado_pista"]
        if hit and on / FPS <= hit[0].t <= on / FPS + 1.5:
            hits += 1
            delays.append(round(hit[0].t - on / FPS, 2))
    print(f"cuidado_pista: {hits}/{N_TRIALS}, retardos {delays}")
    assert hits >= 9


def _baseline(w, gait):
    fam, turn = frames_of(w)
    from roca.live.metrics import LiveMetrics
    m = LiveMetrics(FPS)
    rng = np.random.default_rng(5)
    fq, sp = [], []
    for f in range(len(fam)):
        o = m.update(gt_state(w, f, 0.02, rng))
        if fam[f] == gait and abs(turn[f]) < 2 and o["gait_freq_hz"] and o["speed_ms"]:
            fq.append(o["gait_freq_hz"])
            sp.append(o["speed_ms"])
    return {gait: {"freq_hz": float(np.median(fq)), "speed_ms": float(np.median(sp))}}


def test_tempo_e_irregularidad(ideal_world):
    w = ideal_world
    kw = {"linea_base": _baseline(w, "trot")}
    r1, _ = detection(w, "ritmo_tranquilo", inj_tempo(1.2), "trot", "recta", kw)

    def slow(on):
        def mut(st, f):
            if on <= f < on + int(ERR_S * FPS):
                st.horse_speed *= 0.8
        return mut
    r2, _ = detection(w, "mas_actividad", inj_tempo(0.8), "trot", "recta", kw, mutate_factory=slow)
    r3, _ = detection(w, "ritmo_regular", inj_irregular, "trot", "recta", kw)
    assert r1 >= 0.9 and r2 >= 0.9 and r3 >= 0.9, (r1, r2, r3)


def test_linea_base_se_aprende_en_la_sesion(ideal_world):
    w = ideal_world
    coach = coach_mod.Coach(FPS, **ALEVINES)
    rng = np.random.default_rng(0)
    for f in range(int(130 * FPS)):
        coach.update(gt_state(w, f, 0.02, rng))
    lb = coach.linea_base()
    ref = _baseline(w, "trot")["trot"]
    print("línea base aprendida:", lb)
    assert "trot" in lb
    assert abs(lb["trot"]["freq_hz"] / ref["freq_hz"] - 1) < 0.05
    assert abs(lb["trot"]["speed_ms"] / ref["speed_ms"] - 1) < 0.05


# ----------------------------------------------------------------------------- modos, refuerzo, prioridad
def _two_errors(w, on, X):
    """Tronco 15° atrás y nariz 10° detrás de la vertical, a la vez."""
    from tests.live.conftest import inject_lean
    X[:] = inject_lean(w, on, on + int(ERR_S * FPS), -15.0)
    inj_head_high(w, -15.0)(X, on, on + int(ERR_S * FPS), None)      # gira la cara hacia atrás: nariz detrás


def test_prioridad_caballo_antes_que_jinete(ideal_world):
    w = ideal_world
    firsts = []
    for i, on in enumerate(onsets(w, "trot", "recta", n=5)):
        X = w["X"].copy()
        _two_errors(w, on, X)
        _, cues = run(w, X, on, seed=i)
        after = [c for c in cues if c.t >= on / FPS]
        firsts.append(after[0].key if after else None)
    print("primero:", firsts)
    assert all(k == "nariz_adelante" for k in firsts), firsts


def test_modo_foco_y_nivel(ideal_world):
    w = ideal_world
    on = onsets(w, "trot", "recta", n=1)[0]
    X = w["X"].copy()
    _two_errors(w, on, X)
    _, cues = run(w, X, on, {"modo": "foco", "foco": ["tronco"]})
    assert [c.key for c in cues if c.t >= on / FPS][:1] == ["tronco_atras"], [c.key for c in cues]
    assert "nariz_adelante" not in [c.key for c in cues]
    # nivel: tronco 9,5° adelante: lo avisa "avanzado" (8°), no "inicio" (10°)
    from tests.live.conftest import inject_lean
    X = inject_lean(w, on, on + int(ERR_S * FPS), 8.5)
    _, adv = run(w, X, on, {"nivel": "avanzado"})
    _, ini = run(w, X, on, {"nivel": "inicio"})
    assert "tronco_adelante" in [c.key for c in adv]
    assert "tronco_adelante" not in [c.key for c in ini]
    with pytest.raises(ValueError):
        coach_mod.Coach(FPS, modo="foco")


def test_refuerzo_tras_corregir(ideal_world):
    w = ideal_world
    from tests.live.conftest import inject_lean
    f0 = onsets(w, "trot", "recta", n=1, need_s=PRE_S + 30.0)[0]
    on1 = f0
    on2 = f0 + int(9 * FPS)       # segundo error 9 s después: el refuerzo no se repite antes de 20 s
    X = inject_lean(w, on1, on1 + int(2.5 * FPS), -15.0)
    X2 = inject_lean({**w, "X": X}, on2, on2 + int(2.5 * FPS), -15.0)
    coach, cues = run(w, X2, on1, post_s=20.0)
    keys = [(round(c.t - on1 / FPS, 1), c.key) for c in cues]
    print("refuerzo:", keys)
    ref = [c for c in cues if c.key in catalog_mod.REFUERZOS]
    assert ref, f"no hubo refuerzo: {keys}"
    assert ref[0].evidence["tipo"] == "refuerzo" and ref[0].evidence["corrige"] == "tronco_atras"
    assert ref[0].t - on1 / FPS <= 2.5 + 6.0 + 2.0 + 1.0
    assert len(ref) == 1, "el refuerzo no se repite antes de 20 s"


def test_sin_avisos_falsos_con_las_opciones(ideal_world):
    """0 avisos en el ideal con cada combinación de opciones (a dos manos, con la derecha junto a la izquierda)."""
    w = ideal_world
    X2 = two_hands_X(w)
    combos = [({"categoria": "senior_domados"}, w["X"]), ({"categoria": "senior_iniciados"}, X2),
              ({"modo": "libre", "nivel": "inicio"}, w["X"]), ({"modo": "foco", "foco": ["manos", "contacto"]}, X2)]
    for kw, X in combos:
        coach = coach_mod.Coach(FPS, **_kw(kw))
        rng = np.random.default_rng(0)
        cues = []
        for f in range(len(X)):
            cues += coach.update(gt_state(w, f, 0.02, rng, X))
        print(kw, [(round(c.t, 1), c.key) for c in cues])
        assert cues == [], f"{kw}: {[(round(c.t, 1), c.key) for c in cues]}"


def test_f8_no_pisa_la_frase_anterior(ideal_world):
    """Verificación F8: un aviso de seguridad justo después de una frase larga espera a que termine de sonar."""
    w = ideal_world
    from tests.live.conftest import inject_lean
    on = onsets(w, "trot", "recta", n=1)[0]
    X = inject_lean(w, on, on + int(ERR_S * FPS), -15.0)
    coach, cues = run(w, X, on)
    first = [c for c in cues if c.key == "tronco_atras"][0]
    # el jinete se descoloca 0,1 s después del primer aviso: el de seguridad sale en cuanto puede
    slip = int(round(first.t * FPS)) + 2
    inj_rider_slip(w)(X, slip, slip + int(3 * FPS), None)
    coach, cues = run(w, X, on)
    a = [c for c in cues if c.key == "tronco_atras"][0]
    b = [c for c in cues if c.key == "jinete_descolocado"][0]
    need = coach_mod.speech_s(a.text)
    print(f"'{a.text}' a {a.t:.2f} s, '{b.text}' a {b.t:.2f} s (hueco {b.t - a.t:.2f} s, frase {need:.2f} s)")
    assert b.t - a.t >= need - 1e-6, "el segundo aviso pisa la frase anterior"
    assert b.t - a.t <= need + 0.5, "y sale en cuanto termina"
