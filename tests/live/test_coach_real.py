"""Regresión con datos reales (verificación F1/F4): sesión del 12-11, 60–210 s, por la Fusion real y el Coach.

Usa las detecciones completas ya guardadas en sesiones/pista_2026-11-12/work/detections/ (no ejecuta el detector).
Es un entrenamiento libre (no la reprise), con dos móviles bajos: el 3D es ruidoso y a ratos de una sola cámara.
Lo que se exige es que el Coach no hable sin datos (verificación F1, F4 y F10): nada medido en None detrás de un aviso,
ningún estado dentro de un ejercicio de la hoja, ningún aviso de aire, como mucho 2 avisos, el talón casi siempre sin
dato y como mucho 1 aviso por minuto sin respaldo.
"""
from __future__ import annotations

import glob
import warnings
from pathlib import Path

import numpy as np
import pytest

from roca.live.contracts import PRIORITY_GAIT, SRC_NONE, Detection2D
from tests.live.conftest import ROOT, SESSION_1211

DET_DIR = ROOT / "sesiones" / "pista_2026-11-12" / "work" / "detections"
T0_S, T1_S = 60.0, 210.0


def _caches(name: str):
    h = glob.glob(str(DET_DIR / f"{name}_horse_*.npz"))
    r = glob.glob(str(DET_DIR / f"{name}_rider_*.npz"))
    return (h[0], r[0]) if h and r else None


@pytest.fixture(scope="module")
def real_run():
    if not SESSION_1211.exists() or not DET_DIR.exists():
        pytest.skip("no están la sesión del 12-11 ni sus detecciones en caché")
    from roca.live.coach import Coach
    from roca.live.fusion import Fusion, load_session_rig

    rig, dists, fps = load_session_rig(str(SESSION_1211))
    data = []
    for cam in rig:
        paths = _caches(cam.name)
        if paths is None:
            pytest.skip(f"faltan las detecciones en caché de {cam.name}")
        with np.load(paths[0]) as h, np.load(paths[1]) as r:      # cada npz se carga una sola vez
            hk, hc, fr = h["kp"], h["conf"], h["frames"]
            rk, rc = r["kp"], r["conf"]
        data.append((hk, hc, rk, rc, {int(f): i for i, f in enumerate(fr)}))
    fusion = Fusion(rig, dists, fps)
    coach = Coach(fps)
    cues, coverage, snap = [], {}, {}
    movements, heel_ok, n_states = set(), 0, 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for f in range(int(T0_S * fps), int(T1_S * fps)):
            dets = []
            for c, (hk, hc, rk, rc, idx) in enumerate(data):
                i = idx.get(f)
                if i is not None:
                    dets.append(Detection2D(c, f, f / fps, 0.0, hk[i].copy(), hc[i].copy(), rk[i].copy(), rc[i].copy()))
            st = fusion.update(dets)
            out = coach.update(st)
            n_states += 1
            if coach.m.get("movement") is not None:
                movements.add(coach.m["movement"])
            heel_ok += coach.m.get("heel_down_deg") is not None
            for cue in out:
                coverage[id(cue)] = (float(np.mean(np.asarray(st.source) != SRC_NONE)),
                                     coach.m.get(cue.evidence.get("metrica")))
                snap[id(cue)] = dict(coach.m)       # lo que medía el Coach al decidir (no la evidencia filtrada)
            cues += out
    return {"cues": cues, "coverage": coverage, "snap": snap, "minutes": (T1_S - T0_S) / 60,
            "movements": movements, "heel_frac": heel_ok / max(n_states, 1)}


def test_real_sin_none_en_lo_medido(real_run):
    """Verificación F10: no basta con mirar la evidencia (el Coach omite los campos None). Se comprueba lo que medía
    el Coach en el instante del aviso: la métrica del aviso y, en los de aire, la velocidad y la frecuencia."""
    cues = real_run["cues"]
    print(f"real 60–210 s: {len(cues)} avisos: {[(round(c.t, 1), c.key, c.evidence) for c in cues]}")
    for c in cues:
        m = real_run["snap"][id(c)]
        need = [c.evidence.get("metrica")] if c.evidence.get("metrica") else []
        if c.priority == PRIORITY_GAIT:
            need += ["speed_ms", "gait_freq_hz", "gait"]
        bad = [k for k in need if m.get(k) is None]
        assert not bad, f"aviso '{c.key}' a {c.t:.1f} s con {bad} = None"


def test_real_sin_reprise_ni_avisos_de_aire(real_run):
    """La sesión del 12-11 es un entrenamiento libre: ningún estado puede creerse en un ejercicio de la hoja, y sin
    hoja no hay rupturas de aire que avisar (verificación F1/F10)."""
    assert real_run["movements"] == set(), f"el seguimiento se cree en los ejercicios {real_run['movements']}"
    gait = [(round(c.t, 1), c.key) for c in real_run["cues"] if c.priority == PRIORITY_GAIT]
    assert gait == [], f"avisos de aire en una clase libre: {gait}"


def test_real_pocos_avisos_y_talon_sin_dato(real_run):
    """Con este 3D (2 móviles bajos, a 20-30 m) casi nada es fiable: como mucho 2 avisos en 150 s, y el talón (un
    segmento de 25 cm) con dato menos del 5 % del tiempo (verificación F4/F10)."""
    cues = real_run["cues"]
    print(f"talón con dato: {100 * real_run['heel_frac']:.1f} % de los estados")
    assert len(cues) <= 2, f"{len(cues)} avisos en 150 s: {[(round(c.t, 1), c.key) for c in cues]}"
    assert real_run["heel_frac"] < 0.05, f"talón con dato el {100 * real_run['heel_frac']:.1f} % del tiempo"


def test_real_sin_avisos_de_aire_sin_cobertura(real_run):
    for c in real_run["cues"]:
        cov, _ = real_run["coverage"][id(c)]
        if c.priority == PRIORITY_GAIT:
            assert cov > 0.0, f"aviso de aire '{c.key}' a {c.t:.1f} s con cobertura 0 %"


def test_real_avisos_respaldados(real_run):
    """Sin respaldo = cobertura < 10 % en ese instante o la métrica del aviso ya no es fiable (None)."""
    weak = [c for c in real_run["cues"]
            if real_run["coverage"][id(c)][0] < 0.10 or real_run["coverage"][id(c)][1] is None]
    rate = len(weak) / real_run["minutes"]
    assert rate <= 1.0, f"{rate:.2f} avisos por minuto sin respaldo: {[(round(c.t, 1), c.key) for c in weak]}"


def test_real_descolocado_con_jinete_centrado():
    """Verificación V11 (ola 4): en 273-293 s el jinete va centrado y derecho, al paso, girando (fotogramas de las dos
    cámaras), y en vivo salió «Al centro de la silla» (0,177 m) en 1 de 4 reproducciones. Con la cruz o la grupa mal
    trianguladas, el jinete entero parece 0,2-0,3 m a un lado. Por la `Fusion` real con las detecciones en caché
    (262-300 s): ningún «Al centro de la silla», y la desviación que llega al Coach nunca pasa de la entrada fija
    (0,15 m; antes de V11 llegaba a 0,173 m)."""
    if not SESSION_1211.exists() or not DET_DIR.exists():
        pytest.skip("no están la sesión del 12-11 ni sus detecciones en caché")
    from roca.live.coach import Coach, THRESHOLDS
    from roca.live.fusion import Fusion, load_session_rig
    rig, dists, fps = load_session_rig(str(SESSION_1211))
    data = []
    for cam in rig:
        paths = _caches(cam.name)
        if paths is None:
            pytest.skip(f"faltan las detecciones en caché de {cam.name}")
        with np.load(paths[0]) as h, np.load(paths[1]) as r:
            data.append((h["kp"], h["conf"], r["kp"], r["conf"], {int(f): i for i, f in enumerate(h["frames"])}))
    fusion, coach = Fusion(rig, dists, fps), Coach(fps)
    cues, worst = [], 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for f in range(int(262.0 * fps), int(300.0 * fps)):
            dets = []
            for c, (hk, hc, rk, rc, idx) in enumerate(data):
                i = idx.get(f)
                if i is not None:
                    dets.append(Detection2D(c, f, f / fps, 0.0, hk[i].copy(), hc[i].copy(), rk[i].copy(),
                                            rc[i].copy()))
            cues += coach.update(fusion.update(dets))
            v = coach.m.get("rider_lat_off_m")
            worst = max(worst, abs(v)) if v is not None else worst
    print(f"real 262-300 s: desviación lateral máxima {worst:.3f} m; avisos {[(round(c.t, 1), c.key) for c in cues]}")
    assert "jinete_descolocado" not in [c.key for c in cues]
    assert worst < THRESHOLDS["rider_lat_off_m"][0], worst
