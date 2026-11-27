"""Regresión con datos reales (verificación F1/F4): sesión del 12-11, 60–210 s, por la Fusion real y el Coach.

Usa las detecciones completas ya guardadas en sesiones/pista_2026-11-12/work/detections/ (no ejecuta el detector).
Es un entrenamiento libre (no la reprise), con dos móviles bajos: el 3D es ruidoso y a ratos de una sola cámara.
Lo que se exige es que el Coach no hable sin datos: ningún aviso con un None en su evidencia, ninguno de aire con
cobertura 0 % y como mucho 1 por minuto que no esté respaldado por una métrica fiable en ese instante.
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
    cues, coverage = [], {}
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
            for cue in out:
                coverage[id(cue)] = (float(np.mean(np.asarray(st.source) != SRC_NONE)),
                                     coach.m.get(cue.evidence.get("metrica")))
            cues += out
    return {"cues": cues, "coverage": coverage, "minutes": (T1_S - T0_S) / 60}


def test_real_sin_none_en_la_evidencia(real_run):
    cues = real_run["cues"]
    print(f"real 60–210 s: {len(cues)} avisos: {[(round(c.t, 1), c.key, c.evidence) for c in cues]}")
    for c in cues:
        bad = [k for k, v in c.evidence.items() if v is None]
        assert not bad, f"aviso '{c.key}' a {c.t:.1f} s con evidencia None: {bad}"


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
