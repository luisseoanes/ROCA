"""Mundo sintético con la hoja de seniors iniciados (ESPEC_AMATEUR), para los tests de avisos de roca-avisos.

Igual que `conftest.world` (mismo rig, mismas detecciones simuladas), pero con `synth.simulate_ride(hoja=...)` y con
perfiles o rutas a medida para inyectar errores de figura que el perfil DEMO no trae.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from roca.data import synth
from roca.offline.pipeline import side_vector
from roca.reglas.hojas import hoja as _hoja

FPS = 25.0
HOJA = "senior_iniciados"


def _build(gt: dict, n_cams: int = 6, seed: int = 7, detections: bool = False) -> dict:
    X = np.concatenate([gt["horse"], gt["rider"]], axis=1)
    w = {"gt": gt, "X": X, "fps": FPS}
    if detections:
        rng = np.random.default_rng(seed + 1)
        true_rig = synth.make_rig(n_cams=n_cams, fps=FPS)
        est_rig, _ = synth.calibrate_rig(true_rig, rng)
        w.update(rig=est_rig, true_rig=true_rig, dists=[None] * n_cams,
                 uv=synth.observe(true_rig, X, side_vector(), gt["gt"]["yaw"], rng))
    return w


def perfil(nombre: str) -> dict:
    mod = __import__(f"roca.reglas.hojas.{HOJA}", fromlist=["IDEAL_PROFILE"])
    return dict(mod.IDEAL_PROFILE if nombre == "ideal" else mod.DEMO_PROFILE)


@lru_cache(maxsize=8)
def mundo(nombre: str = "ideal", seed: int = 7, detections: bool = False) -> dict:
    """"ideal" | "demo" de la hoja de iniciados."""
    gt = synth.simulate_ride(perfil(nombre), fps=FPS, seed=seed, hoja=HOJA)
    return _build(gt, seed=seed, detections=detections)


def mundo_ruta(segs, seed: int = 7) -> dict:
    return _build(synth.simulate_ride(perfil("ideal"), fps=FPS, seed=seed, route=segs), seed=seed)


def ruta_ideal() -> list:
    return _hoja(HOJA).ruta(perfil("ideal"))


def detections_at(w: dict, f: int):
    from tests.live.conftest import detections_at as _d
    return _d(w, f)


# ----------------------------------------------------------------------------- rutas con errores inyectados
def _seg(segs, mov, gait=None, contains=None):
    for i, s in enumerate(segs):
        if s.mov == mov and (gait is None or s.gait == gait) and (
                contains is None or any(np.allclose(p, contains) for p in np.asarray(s.pts).reshape(-1, 2))):
            return i
    raise KeyError((mov, gait, contains))


def ruta_sin_cambio_12() -> list:
    """Ej. 12: el cambio de pie en B no sale (sigue a la izquierda) y el 13 se hace a la mano contraria."""
    from roca.reglas.hojas import TP
    segs = ruta_ideal()
    for s in segs:
        if s.mov in (12, 13) and s.gait == "canter_R":
            s.gait = "canter_L"
    return segs


def ruta_transicion_tarde_7() -> list:
    """Ej. 7: la transición a galope que pide la hoja en A sale 7 m después."""
    from roca.reglas.hojas import TP
    segs = ruta_ideal()
    T = TP["A"][0]
    i = _seg(segs, 6, "walk", contains=TP["cAF"])
    late = (T, 7.0)
    segs[i].pts = np.vstack([segs[i].pts, [late]])
    j = _seg(segs, 7, "canter_R")
    segs[j].pts = np.vstack([[late], segs[j].pts[1:]])
    return segs


def ruta_esquina_cortada_3() -> list:
    """Ej. 3: después de la diagonal HXF, la esquina F-A (cAF) se corta en diagonal."""
    from roca.reglas.hojas import TP
    segs = ruta_ideal()
    i = _seg(segs, 3, "trot", contains=TP["cAF"])
    T = TP["A"][0]
    segs[i].pts = np.array([TP["F"], (5.0, TP["F"][1]), (T, -4.6), TP["A"]], float)
    return segs


def ruta_circulos(radios9) -> list:
    """Ej. 9 con otros radios (círculos decrecientes mal medidos)."""
    p = perfil("ideal")
    p["radios9"] = tuple(radios9)
    return _hoja(HOJA).ruta(p)


def ruta_paso_atras_torcido() -> list:
    """Ej. 6: el paso atrás se va 0,45 m de lado (torcido)."""
    segs = ruta_ideal()
    i = next(k for k, s in enumerate(segs) if s.gait == "rein_back")
    d, back = np.asarray(segs[i].pts, float)
    bent = back + np.array([0.45, 0.0])
    segs[i].pts = np.array([d, bent])
    segs[i + 1].pts = np.array([bent])                       # parada tras el paso atrás
    segs[i + 2].pts = np.vstack([[bent], segs[i + 2].pts[1:]])
    return segs
