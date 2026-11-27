"""Una prueba por frase para las que no la tenían (verificación V3 de la ola 4), el orden de gravedad de la seguridad
(V1) y la regla de la grupa con datos dudosos (V5).

Mismo criterio que `test_coach_amateur.py` (ESPEC_AMATEUR §3.5): cada error inyectado se avisa en ≥ 90 % de los
intentos (10 tramos o 3 semillas), en ≤ 2,5 s (≤ 1,5 s las de seguridad), y no antes de que empiece.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pytest

from roca.data import synth
from roca.live.contracts import N_H, SRC_PREDICTED
from roca.reglas.hojas.alevines import IDEAL_PROFILE, build_route
from roca.reglas.hojas.comun import Segment
from tests.live.conftest import gt_state
from tests.live.test_coach_amateur import (ERR_S, FPS, FOOT, UP, Hx, R, _fwd_left, _rot_about, detection,
                                           inj_haunches, inj_rider_slip, onsets, run)

coach_mod = pytest.importorskip("roca.live.coach")
catalog_mod = pytest.importorskip("roca.live.catalog")


# ----------------------------------------------------------------------------- inyecciones
def inj_fall(w):
    """Caída: el jinete entero se va 1,6 m de lado y 1,2 m abajo en 0,3 s (reproducción del verificador, V1)."""
    def f(X, a, b, rng):
        for i in range(a, b):
            k = min((i - a + 1) / (0.3 * FPS), 1.0)
            _, left = _fwd_left(w, i)
            X[i, N_H:] += k * (1.6 * left - 1.2 * UP)
    return f


BOLT_MS = 4.0      # trote (~3 m/s) + 4 m/s: ~7 m/s, más que cualquier galope de la prueba


def _bolt_extra(i, a):
    return BOLT_MS * min((i - a) / (0.5 * FPS), 1.0)       # acelera en 0,5 s


def inj_bolt(w):
    """Caballo desbocado: avanza BOLT_MS más rápido (posiciones), con la velocidad del filtro a juego (`bolt_speed`)."""
    def f(X, a, b, rng):
        d = 0.0
        for i in range(a, b):
            d += _bolt_extra(i, a) / FPS
            fwd, _ = _fwd_left(w, i)
            X[i] += d * fwd
    return f


def bolt_speed(on):
    def mut(st, f):
        if on <= f < on + int(ERR_S * FPS):
            st.horse_speed += _bolt_extra(f, on)
    return mut


def inj_head_down(w, deg=35.0):
    """El jinete mira al suelo: la cabeza gira `deg` hacia delante alrededor del cuello."""
    def f(X, a, b, rng):
        for i in range(a, b):
            _, left = _fwd_left(w, i)
            X[i, R("head")] = _rot_about(X[i, R("head")], X[i, R("neck")], left, np.radians(deg))
    return f


def inj_leg(w, d_m):
    """Pie entero (tobillo, talón y punta) `d_m` hacia delante (+) o hacia atrás (-) respecto a la cadera."""
    def f(X, a, b, rng):
        for i in range(a, b):
            fwd, _ = _fwd_left(w, i)
            for j in FOOT:
                X[i, j] += d_m * fwd
    return f


def inj_seat_bounce(X, a, b, rng):
    """El jinete rebota en la silla al ritmo del trote: su altura sigue al movimiento vertical del dorso, amplificado
    (como `bounce_movs` del sintético, ~4,5 cm), en vez de acompañarlo."""
    from scipy.ndimage import uniform_filter1d
    z = X[:, Hx("mid_back"), 2]
    bob = z - uniform_filter1d(z, int(FPS))
    seg = np.arange(a, b)
    amp = np.percentile(np.abs(bob[seg]), 95)
    X[seg, N_H:, 2] += (0.045 / max(amp, 1e-3) * bob[seg])[:, None]


def with_slip_before(w, inj, lead_s=2.5):
    """El jinete ya va descolocado (0,25 m de lado) los `lead_s` anteriores al error: «Al centro de la silla» ya se
    ha dicho o está a punto (V1)."""
    def f(X, a, b, rng):
        inj_rider_slip(w)(X, a - int(lead_s * FPS), a, rng)
        inj(X, a, b, rng)
    return f


# ----------------------------------------------------------------------------- postura y seguridad
CASES = [
    # clave, inyección, aire, tramo
    ("mira_adelante", lambda w: inj_head_down(w), "trot", "recta"),
    ("pierna_atras", lambda w: inj_leg(w, 0.20), "trot", "recta"),
    ("pierna_cincha", lambda w: inj_leg(w, -0.20), "trot", "recta"),
    ("acompana_cadera", lambda w: inj_seat_bounce, "trot", "recta"),
    ("jinete_fuera", lambda w: inj_fall(w), "trot", "recta"),
    ("jinete_fuera", lambda w: with_slip_before(w, inj_fall(w)), "trot", "recta"),
]


@pytest.mark.parametrize("key,inj,gait,kind", CASES,
                         ids=[c[0] + ("_tras_descolocado" if i == 5 else "") for i, c in enumerate(CASES)])
def test_frase_con_error_inyectado(ideal_world, key, inj, gait, kind):
    w = ideal_world
    safety = catalog_mod.CATALOG[key]["priority"] == 0
    rate, delays = detection(w, key, inj(w), gait, kind, max_delay=1.5 if safety else 2.5)
    assert rate >= 0.9, f"'{key}' detectado en {rate:.0%} (< 90 %), retardos {delays}"


@pytest.mark.parametrize("antes", [False, True], ids=["solo", "tras_descolocado"])
def test_caballo_rapido(ideal_world, antes):
    w = ideal_world
    inj = with_slip_before(w, inj_bolt(w)) if antes else inj_bolt(w)
    rate, delays = detection(w, "caballo_rapido", inj, "trot", "recta", mutate_factory=bolt_speed, max_delay=1.5)
    assert rate >= 0.9, (rate, delays)


def test_caida_calla_al_centro_de_la_silla(ideal_world):
    """V1: con el jinete cayendo, «Al centro de la silla» no sale; si ya había salido, la caída la corta."""
    w = ideal_world
    for i, on in enumerate(onsets(w, "trot", "recta", n=5)):
        X = w["X"].copy()
        inj_fall(w)(X, on, on + int(ERR_S * FPS), None)
        coach, cues = run(w, X, on, seed=i)
        keys = [c.key for c in cues if c.t >= on / FPS]
        assert keys[:1] == ["jinete_fuera"] and "jinete_descolocado" not in keys, keys
        assert any(e["key"] == "jinete_descolocado" and e["motivo"] == "silencio_caida" for e in coach.log)
        X = w["X"].copy()
        with_slip_before(w, inj_fall(w))(X, on, on + int(ERR_S * FPS), None)
        _, cues = run(w, X, on, seed=i)
        prev = [c for c in cues if c.key == "jinete_descolocado"]
        fall = [c for c in cues if c.key == "jinete_fuera"]
        assert prev and fall and fall[0].t - on / FPS <= 1.5, [(round(c.t - on / FPS, 2), c.key) for c in cues]
        # «Al centro de la silla» aún suena cuando la caída está lista: la caída la corta (sin `if`, V10)
        assert fall[0].t - prev[-1].t < coach_mod.speech_s(prev[-1].text), (prev[-1].t, fall[0].t)
        assert fall[0].evidence.get("corta") == "jinete_descolocado", fall[0].evidence


def test_caida_corta_al_centro_de_la_silla_reciente(ideal_world):
    """V10: «Al centro de la silla» sale 0,2-0,3 s antes de que empiece la caída (1,3 s antes de que esté lista).
    Si la caída no la cortara, esperaría a que terminara de sonar (2,5 s) y saldría a más de 1,5 s."""
    w = ideal_world
    for i, on in enumerate(onsets(w, "trot", "recta", n=5)):
        X = w["X"].copy()
        with_slip_before(w, inj_fall(w), lead_s=1.6)(X, on, on + int(ERR_S * FPS), None)
        _, cues = run(w, X, on, seed=i)
        seq = [(round(c.t - on / FPS, 2), c.key) for c in cues]
        prev = [c for c in cues if c.key == "jinete_descolocado"]
        fall = [c for c in cues if c.key == "jinete_fuera"]
        print("descolocado y caída:", seq)
        assert prev and fall and 0.0 <= on / FPS - prev[-1].t <= 0.8, seq
        assert fall[0].t - on / FPS <= 1.5, seq
        assert fall[0].evidence.get("corta") == "jinete_descolocado", fall[0].evidence


def _correction_then(w, i, on, inj_factory, offset_s, mutate_factory=None, lead_s=2.0):
    """Tronco 15° atrás desde `lead_s` antes de `on`; el error urgente empieza `offset_s` después de que salga
    «Hombros sobre la cadera» (negativo: antes). Devuelve (corrección, inicio del urgente, avisos)."""
    from tests.live.conftest import inject_lean
    a = on - int(lead_s * FPS)
    X = inject_lean(w, a, a + int(6 * FPS), -15.0)
    _, cues = run(w, X, a, seed=i, post_s=lead_s + 6.0)
    corr = [c for c in cues if c.key == "tronco_atras"][0]
    f0 = int(round(corr.t * FPS)) + int(round(offset_s * FPS))
    inj_factory(w)(X, f0, f0 + int(ERR_S * FPS), None)
    _, cues = run(w, X, a, mutate=mutate_factory(f0) if mutate_factory else None, seed=i, post_s=lead_s + 6.0)
    return corr, f0 / FPS, cues


@pytest.mark.parametrize("key,inj,offset_s,mut", [("jinete_fuera", inj_fall, 0.04, None),
                                                   ("caballo_rapido", inj_bolt, -0.28, bolt_speed)],
                         ids=["caida_justo_despues", "desbocado_0.3s_antes"])
def test_urgente_tras_una_correccion(ideal_world, key, inj, offset_s, mut):
    """V9a: la caída (o el desbocado) justo después de una corrección sale a ≤ 1,5 s en ≥ 90 % de los tramos y corta
    la corrección, que aún suena. Antes esperaba 1,5 s desde la corrección (GAIT_GAP_S) y salía a 1,60-1,78 s."""
    w = ideal_world
    hits, delays = 0, []
    for i, on in enumerate(onsets(w, "trot", "recta", n=10)):
        corr, t0, cues = _correction_then(w, i, on, inj, offset_s, mut)
        mine = [c for c in cues if c.key == key and c.t >= t0]
        assert any(c.key == corr.key and c.t == corr.t for c in cues), \
            "la corrección tiene que salir igual (es anterior al error o a su detección)"
        if mine and mine[0].t - t0 <= 1.5 + 1e-6:
            hits += 1
            delays.append(round(mine[0].t - t0, 2))
            # la corrección aún suena: el urgente la corta, sin esperar a la separación
            assert mine[0].t - corr.t < coach_mod.speech_s(corr.text)
            assert mine[0].evidence.get("corta") == "tronco_atras", mine[0].evidence
    print(f"{key} tras una corrección: {hits}/10, retardos {delays}")
    assert hits >= 9, delays


def _long_side_trot(w, n=5):
    """Tramos al trote (durante el error) en un lado largo, junto a la valla (|y| > 9 m desde 1 s antes) y en recta."""
    from tests.live.test_coach_amateur import frames_of
    y = w["X"][:, Hx("withers"), 1]
    fam, turn = frames_of(w)
    pre, err = int(6.5 * FPS), int(ERR_S * FPS)
    good, f = [], pre
    while f + err + int(FPS) < len(y):
        if (np.abs(y[f - int(FPS):f + err]) > 9.0).all() and (np.abs(turn[f:f + err]) < 2).all() \
                and (fam[f:f + err] == "trot").all():
            good.append(f)
            f += int(1.2 * FPS)
        else:
            f += 5
    assert len(good) >= n, f"solo {len(good)} tramos al trote junto a la valla"
    return [good[i] for i in np.linspace(0, len(good) - 1, n).round().astype(int)]


def test_seguridad_espera_a_la_mas_grave(ideal_world):
    """V10: el caballo se desboca junto a la valla y, 0,3 s después, pisa la valla. «Cuidado, la pista» está lista
    antes que el desbocado (su persistencia es más corta), pero el desbocado ya está en su persistencia: la frase
    menos grave espera a la más grave (SAFETY_RANK), que sale primero y a ≤ 1,5 s."""
    from tests.live.test_coach_amateur import inj_out_of_arena
    w = ideal_world
    for i, on in enumerate(_long_side_trot(w, n=4)):     # los 4 que hay en el ideal
        X = w["X"].copy()
        inj_bolt(w)(X, on, on + int(ERR_S * FPS), None)
        e0 = on + int(0.3 * FPS)
        inj_out_of_arena(w)(X, e0, on + int(ERR_S * FPS), None)
        coach, cues = run(w, X, on, mutate=bolt_speed(on), seed=i)
        after = [(round(c.t - on / FPS, 2), c.key) for c in cues if c.t >= on / FPS]
        print("desbocado + valla:", after)
        assert after and after[0][1] == "caballo_rapido" and after[0][0] <= 1.5, after
        waited = [e for e in coach.log if e["key"] == "cuidado_pista" and e["motivo"] == "prioridad"
                  and e["t"] < on / FPS + after[0][0]]
        assert waited, "«Cuidado, la pista» tenía que estar lista y esperar a la más grave"


def test_gravedad_dentro_de_la_seguridad(ideal_world):
    """Caída y caballo desbocado a la vez: primero la caída (jinete_fuera > caballo_rapido > ... > descolocado)."""
    w = ideal_world
    order = coach_mod.SAFETY_RANK
    assert sorted(order, key=order.get) == ["jinete_fuera", "caballo_rapido", "cuidado_pista", "suelta_derecha",
                                            "jinete_descolocado"]
    for i, on in enumerate(onsets(w, "trot", "recta", n=5)):
        X = w["X"].copy()
        inj_bolt(w)(X, on, on + int(ERR_S * FPS), None)
        inj_fall(w)(X, on, on + int(ERR_S * FPS), None)
        _, cues = run(w, X, on, mutate=bolt_speed(on), seed=i)
        after = [(round(c.t - on / FPS, 2), c.key) for c in cues if c.t >= on / FPS]
        print("caída + desbocado:", after)
        assert after and after[0][1] == "jinete_fuera" and after[0][0] <= 1.5, after
        # el desbocado sale después sin esperar los 4,5 s de separación (es seguridad), pero no antes de la caída
        assert [k for _, k in after].count("caballo_rapido") <= 1


# ----------------------------------------------------------------------------- impulsión y refuerzo
def test_mas_impulsion(ideal_world):
    """`mas_impulsion` va desactivada por defecto (depende del caballo, `THRESHOLDS["trot_speed_ms"] = None`): se
    prueba con el umbral que le pondría el jinete, 0,3 m/s por debajo de su trote de trabajo."""
    w = ideal_world
    assert coach_mod.THRESHOLDS["trot_speed_ms"] is None
    fam, sp = np.array([synth.family(g) for g in w["gt"]["gt"]["gait"]]), w["gt"]["gt"]["speed"]
    v_trot = float(np.median(sp[fam == "trot"]))
    kw = {"thresholds": {"trot_speed_ms": (v_trot - 0.3, v_trot - 0.1)}}

    def slow(on):
        def mut(st, f):
            if on <= f < on + int(ERR_S * FPS):
                st.horse_speed -= 0.55          # trote más corto y sin empuje: 0,55 m/s menos (sin pasar al paso)
        return mut
    rate, delays = detection(w, "mas_impulsion", lambda X, a, b, rng: None, "trot", "recta", kw,
                             mutate_factory=slow)
    assert rate >= 0.9, (rate, delays)


def test_refuerzo_alterna_bien_y_muy_bien(ideal_world):
    """§3.4: el segundo refuerzo (más de 20 s después del primero) es «Así, muy bien»."""
    from tests.live.conftest import inject_lean
    w = ideal_world
    f0 = onsets(w, "trot", "recta", n=1, need_s=6.5 + 32.0)[0]
    on2 = f0 + int(24 * FPS)
    X = inject_lean(w, f0, f0 + int(2.5 * FPS), -15.0)
    X = inject_lean({**w, "X": X}, on2, on2 + int(2.5 * FPS), -15.0)
    coach, cues = run(w, X, f0, post_s=32.0)
    keys = [(round(c.t - f0 / FPS, 1), c.key) for c in cues]
    print("refuerzos:", keys)
    ref = [c for c in cues if c.key in catalog_mod.REFUERZOS]
    assert [c.key for c in ref] == ["bien", "muy_bien"], keys
    second = [c for c in cues if c.key == "tronco_atras" and c.t >= on2 / FPS][0]
    assert ref[1].evidence["corrige"] == "tronco_atras" and ref[1].t - second.t <= 6.0 + 2.0 + 1.0


# ----------------------------------------------------------------------------- rupturas de aire (hoja de alevines)
def _split(segs, mov, gait, s0, s1, new):
    """Parte el primer tramo (`mov`, `gait`) y hace [s0, s1] m de su recorrido en el aire `new`."""
    i = next(k for k, s in enumerate(segs) if s.mov == mov and s.gait == gait and len(s.pts) > 1)
    P = np.asarray(segs[i].pts, float)
    d = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))])

    def at(x):
        return np.array([np.interp(x, d, P[:, 0]), np.interp(x, d, P[:, 1])])
    a, b = at(s0), at(s1)
    tag = segs[i].tag
    segs[i:i + 1] = [Segment(mov, gait, np.vstack([P[d < s0], a]), tag=tag),
                     Segment(mov, new, np.vstack([a, P[(d > s0) & (d < s1)], b])),
                     Segment(mov, gait, np.vstack([b, P[d > s1]]), tag=tag)]
    return segs


GAIT_CASES = {
    # clave: (ejercicio de alevines, aire pedido, metros del tramo con el aire equivocado, aire equivocado)
    "mantener_trote": (4, "trot", (12.0, 20.0), "walk"),         # se pone al paso en un ejercicio de trote
    "vuelve_trote": (4, "trot", (12.0, 26.0), "canter_L"),      # se arranca al galope en un ejercicio de trote
    "vuelve_paso": (6, "walk", (3.0, 12.0), "trot"),            # trota en un ejercicio de paso
    "mantener_galope": (8, "canter_L", (20.0, 34.0), "trot"),   # rompe el galope en el círculo de 20 m
}


@lru_cache(maxsize=16)
def _gait_break(key: str, seed: int):
    mov, gait, (s0, s1), new = GAIT_CASES[key]
    segs = _split(build_route(IDEAL_PROFILE), mov, gait, s0, s1, new)
    gt = synth.simulate_ride(IDEAL_PROFILE, fps=FPS, seed=seed, route=segs)
    w = {"gt": gt, "X": np.concatenate([gt["horse"], gt["rider"]], axis=1), "fps": FPS}
    fam = np.array([synth.family(g) for g in gt["gt"]["gait"]])
    on = int(np.where((gt["gt"]["mov"] == mov) & (fam == synth.family(new)))[0][0])
    # el seguimiento de la hoja necesita la reprise desde la entrada: se recorre desde el principio hasta 4 s después
    coach = coach_mod.Coach(FPS, categoria="alevines", anticipar=False)
    rng = np.random.default_rng(seed)
    cues = []
    for f in range(min(on + int(4 * FPS), len(w["X"]))):
        cues += coach.update(gt_state(w, f, 0.02, rng))
    return on / FPS, tuple(cues)


@pytest.mark.parametrize("key", list(GAIT_CASES))
def test_ruptura_de_aire(key):
    hits, delays = 0, []
    for seed in (7, 8, 9):
        t_on, cues = _gait_break(key, seed)
        mine = [c for c in cues if c.key == key]
        if mine and t_on <= mine[0].t <= t_on + 2.5 + 1e-6:
            hits += 1
            delays.append(round(mine[0].t - t_on, 2))
        # ningún otro aviso de aire (ni este antes de tiempo) alrededor del error
        others = [(round(c.t - t_on, 2), c.key) for c in cues if c.key in coach_mod._GAIT_BREAK and c.key != key]
        assert not others and not [c for c in mine if c.t < t_on], (seed, others)
    print(f"{key}: {hits}/3, retardos {delays}")
    assert hits == 3, (key, delays)


# ----------------------------------------------------------------------------- V5: grupa con datos dudosos
def _grupa_hits(w, mutate=None):
    hits = 0
    for i, on in enumerate(onsets(w, "trot", "recta", n=5)):
        X = w["X"].copy()
        inj_haunches(w)(X, on, on + int(ERR_S * FPS), None)
        _, cues = run(w, X, on, mutate=mutate(on) if mutate else None, seed=i)
        hits += any(c.key == "grupa_recta" for c in cues)
    return hits


def test_grupa_solo_con_datos_seguros(ideal_world):
    """V5 (12-11: «Endereza, grupa en la línea» con la posición 1,2 m fuera de la pista y junto a una esquina).
    La grupa desviada 22 cm se avisa con los datos buenos y se calla si: la grupa no está triangulada, la posición
    sale del tronco (no de la cruz triangulada), la posición cae fuera de la pista o está junto a una esquina."""
    w = ideal_world
    assert _grupa_hits(w) == 5

    def during(on, fn):
        def mut(st, f):
            if on - int(6.5 * FPS) <= f < on + int(ERR_S * FPS):
                fn(st)
        return mut

    def croup_predicted(st):
        st.source[Hx("croup")] = SRC_PREDICTED

    def xy_from_trunk(st):
        st.meta["horse_xy_src"] = "tronco_3d"

    def outside(st):
        st.horse_xy = np.array([st.horse_xy[0], np.sign(st.horse_xy[1] or 1.0) * 11.2])

    def corner(st):
        st.horse_xy = np.array([2.5, 7.5])        # a 3,5 m de la esquina (0, 10)
    for name, fn in (("grupa_no_triangulada", croup_predicted), ("posicion_del_tronco", xy_from_trunk),
                     ("fuera_de_la_pista", outside), ("junto_a_una_esquina", corner)):
        n = _grupa_hits(w, lambda on, fn=fn: during(on, fn))
        print(f"grupa_recta con {name}: {n}/5")
        assert n == 0, name


def test_grupa_espera_dos_segundos_de_recta(ideal_world):
    """V5: «Endereza» solo tras 2 s seguidos en recta (rumbo de los últimos 2 s en ≤ 8°). Con el rumbo girando
    4,5°/s (por debajo de los 5°/s del giro instantáneo que se toma por recta: una curva muy abierta, o el rumbo
    medido derivando), la grupa parece desviada pero no se juzga."""
    w = ideal_world
    assert coach_mod.GRUPA_HEADING_RANGE_DEG < 2 * 4.5 <= 2 * coach_mod.STRAIGHT_DPS
    yaw = w["gt"]["gt"]["yaw"]
    for i, on in enumerate(onsets(w, "trot", "recta", n=5)):
        X = w["X"].copy()
        inj_haunches(w)(X, on, on + int(ERR_S * FPS), None)
        f0 = on - int(2.5 * FPS)       # el rumbo empieza a derivar 2,5 s antes del error

        def drift(st, f, f0=f0):
            st.heading = float(yaw[f] + np.radians(4.5) * max(f - f0, 0) / FPS)
        coach, cues = run(w, X, on, mutate=drift, seed=i)
        assert not [c for c in cues if c.key == "grupa_recta"], [(round(c.t - on / FPS, 2), c.key) for c in cues]
        assert any(e["key"] == "grupa_recta" and e["motivo"] == "recta_corta" for e in coach.log)


# ----------------------------------------------------------------------------- V13: codo a una mano
def inj_one_elbow(w, side, d_m=0.20):
    """Un solo codo `d_m` hacia fuera ("L" el izquierdo, a la izquierda; "R" el derecho, a la derecha)."""
    def f(X, a, b, rng):
        for i in range(a, b):
            _, left = _fwd_left(w, i)
            if side == "L":
                X[i, R("L_elbow")] += d_m * left
            else:
                X[i, R("R_elbow")] -= d_m * left
    return f


def test_codo_a_una_mano_solo_el_izquierdo(ideal_world):
    """V13: a una mano (senior domados) el brazo derecho no lleva riendas: el codo derecho abierto 20 cm no es
    «Codos pegados»; el izquierdo, sí (≥ 90 %, ≤ 2,5 s). A dos manos (iniciados) cuenta también el derecho."""
    w = ideal_world
    una = {"categoria": "senior_domados"}
    for i, on in enumerate(onsets(w, "trot", "recta", n=5)):
        X = w["X"].copy()
        inj_one_elbow(w, "R")(X, on, on + int(ERR_S * FPS), None)
        _, cues = run(w, X, on, una, seed=i)
        assert "codos_pegados" not in [c.key for c in cues], [(round(c.t - on / FPS, 2), c.key) for c in cues]
    rate, delays = detection(w, "codos_pegados", inj_one_elbow(w, "L"), "trot", "recta", una)
    assert rate >= 0.9, (rate, delays)
    rate, delays = detection(w, "codos_pegados", inj_one_elbow(w, "R"), "trot", "recta", {"categoria": "alevines"})
    assert rate >= 0.9, (rate, delays)


# ----------------------------------------------------------------------------- V11 y V12: lateral con datos dudosos
def _lateral_keys(w, mutate_factory, inj=None, n=5):
    """Claves laterales («Hombros nivelados», «Al centro de la silla») que salen en `n` tramos de trote en recta con
    los estados alterados por `mutate_factory(on)` durante el error (y la inyección `inj`, si la hay)."""
    out = []
    for i, on in enumerate(onsets(w, "trot", "recta", n=n)):
        X = w["X"].copy()
        if inj is not None:
            inj(X, on, on + int(ERR_S * FPS), None)
        _, cues = run(w, X, on, mutate=mutate_factory(on), seed=i)
        out.append([c.key for c in cues if c.key in ("hombros_nivelados", "jinete_descolocado")])
    return out


def test_una_cadera_no_mide_lo_lateral(ideal_world):
    """V12: con 2 cámaras, una cadera vista por una sola cámara es lo normal. La «pelvis» de una sola cadera está a
    media anchura (~16 cm) del centro: el tronco parecía ~16° inclinado de lado y el jinete, 16 cm descolocado (7-8
    «Hombros nivelados» falsos en 5,6 min de ideal por la `Fusion` de 2 cámaras). Las medidas laterales piden las dos
    caderas: con la izquierda de una cámara en 2 de cada 3 estados, durante el error, no sale ninguna."""
    from roca.live.contracts import SRC_SINGLE

    def one_hip(on):
        def mut(st, f):
            if on <= f < on + int(ERR_S * FPS) and f % 3:
                st.source[R("L_hip")] = SRC_SINGLE
        return mut
    keys = _lateral_keys(ideal_world, one_hip)
    print("con una cadera:", keys)
    assert all(k == [] for k in keys), keys


def test_descolocado_con_el_eje_del_caballo_mal(ideal_world):
    """V11 (12-11, 276,7 s): la cruz mal triangulada desplaza el eje cruz-grupa y el jinete entero (centrado) parece
    0,2-0,3 m a un lado. Con la cruz 0,45 m de lado durante el error, el dorso queda fuera de la línea cruz-grupa y la
    desviación no se mide: ningún «Al centro de la silla». Con el eje bien, el jinete descolocado sí se avisa."""
    from tests.live.test_coach_amateur import inj_rider_slip
    w = ideal_world

    def withers_off(on):
        def mut(st, f):
            if on <= f < on + int(ERR_S * FPS):
                yaw = w["gt"]["gt"]["yaw"][f]
                st.X[Hx("withers")] += 0.45 * np.array([-np.sin(yaw), np.cos(yaw), 0.0])
        return mut
    keys = _lateral_keys(w, withers_off)
    print("cruz desplazada:", keys)
    assert all("jinete_descolocado" not in k for k in keys), keys
    rate, _ = detection(w, "jinete_descolocado", inj_rider_slip(w), "trot", "recta", max_delay=1.5)
    assert rate >= 0.9


def test_descolocado_umbral_segun_incertidumbre(ideal_world):
    """V11: «Al centro de la silla» pide pasar la salida (0,10 m) en 3 sigmas de la medida (X_std propagada). El
    jinete 0,18 m a un lado se avisa con σ de los puntos de 2 cm (umbral 0,16 m) y no con σ de 4,5 cm (umbral ~0,23
    m: el ruido de la pista, ~3,5 cm, daba 0,177 m con el jinete centrado)."""
    w = ideal_world

    def slip(X, a, b, rng):
        for i in range(a, b):
            _, left = _fwd_left(w, i)
            X[i, N_H:] += 0.18 * left

    def noisy_std(on):
        def mut(st, f):
            for j in (Hx("withers"), Hx("croup"), Hx("mid_back"), R("L_hip"), R("R_hip")):
                st.X_std[j] = 0.045
        return mut
    # 0,18 m queda justo por encima del umbral: la media de 0,6 s tarda más en pasarlo que con los 0,25 m del test de
    # la frase (1,36-1,40 s); aquí se prueba el umbral, no el retardo
    rate, delays = detection(w, "jinete_descolocado", slip, "trot", "recta", max_delay=2.0)
    assert rate >= 0.9, (rate, delays)
    rate, delays = detection(w, "jinete_descolocado", slip, "trot", "recta", max_delay=2.5, mutate_factory=noisy_std)
    assert rate == 0.0, (rate, delays)


def test_descolocado_solo_con_puntos_triangulados(ideal_world):
    """V11: la desviación del jinete pide caderas, cruz, grupa y dorso triangulados. Con la cruz predicha por el filtro
    (ninguna cámara la ve) durante el error, el jinete descolocado 0,25 m no se avisa: mejor callar."""
    from tests.live.test_coach_amateur import inj_rider_slip

    def withers_predicted(on):
        def mut(st, f):
            if on - int(1.0 * FPS) <= f < on + int(ERR_S * FPS):
                st.source[Hx("withers")] = SRC_PREDICTED
        return mut
    keys = _lateral_keys(ideal_world, withers_predicted, inj=inj_rider_slip(ideal_world))
    print("cruz predicha:", keys)
    assert all("jinete_descolocado" not in k for k in keys), keys


def test_causa_antes_que_sintoma(ideal_world):
    """V14 (`coach._CAUSAS`): bajar el hombro izquierdo baja la mano, y mover el pie de sitio se ve también como
    pierna que se mueve. En los 10 tramos sale la causa («Cadera colapsada», «Pierna a la cincha») y nunca antes el
    síntoma («Manos a la misma altura», «Pierna quieta»)."""
    from tests.live.test_coach_amateur import inj_collapse
    w = ideal_world
    for cause, symptom, inj in (("cadera_colapsada", "manos_nivel", inj_collapse),
                                ("pierna_cincha", "pierna_quieta", inj_leg(w, -0.20))):
        firsts = []
        for i, on in enumerate(onsets(w, "trot", "recta")):
            X = w["X"].copy()
            inj(X, on, on + int(ERR_S * FPS), np.random.default_rng(100 + i))
            _, cues = run(w, X, on, seed=i)
            keys = [c.key for c in cues if c.t >= on / FPS and c.key in (cause, symptom)]
            firsts.append(keys[0] if keys else None)
        print(f"{cause} / {symptom}:", firsts)
        assert firsts == [cause] * 10, firsts


def test_ninguna_correccion_mientras_cae(ideal_world):
    """V9a: con el jinete cayendo (o la caída en su persistencia) no sale ninguna corrección, aunque estuviera lista:
    la caída empieza 0,3 s antes del momento en que habría salido «Hombros sobre la cadera». El Coach sigue la hoja
    desde la entrada (dentro de un ejercicio la espera va por puntos recuperables, que no miran la seguridad: sin esta
    regla la corrección salía a 0,28 s de empezar la caída)."""
    from tests.live.conftest import inject_lean
    w = ideal_world

    def full(X, f_end, seed):
        coach = coach_mod.Coach(FPS, categoria="alevines", anticipar=False)
        rng = np.random.default_rng(seed)
        cues, mv = [], {}
        for f in range(f_end):
            cues += coach.update(gt_state(w, f, 0.02, rng, X))
            mv[f] = coach.m.get("movement")
        return cues, mv
    ons = onsets(w, "trot", "recta", n=10)
    for i in (0, 3, 5, 9):
        on = ons[i]
        a = on - int(2.0 * FPS)
        X = inject_lean(w, a, a + int(6 * FPS), -15.0)
        cues, mv = full(X, on + int(6 * FPS), i)
        tc = [c for c in cues if c.key == "tronco_atras" and c.t >= a / FPS][0].t
        f0 = int(round(tc * FPS)) - int(round(0.3 * FPS))
        assert mv[int(round(tc * FPS))] is not None, "el tramo tiene que caer dentro de un ejercicio de la hoja"
        inj_fall(w)(X, f0, f0 + int(ERR_S * FPS), None)
        cues, _ = full(X, on + int(6 * FPS), i)
        t0 = f0 / FPS
        fall = [c for c in cues if c.key == "jinete_fuera" and c.t >= t0]
        assert fall and fall[0].t - t0 <= 1.5, [(round(c.t - t0, 2), c.key) for c in cues if c.t >= t0]
        between = [(round(c.t - t0, 2), c.key) for c in cues if t0 <= c.t < fall[0].t]
        assert between == [], between
