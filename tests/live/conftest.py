"""Utilidades compartidas de los tests de aceptación del modo en vivo (fábrica, docs/fabrica/ESPEC_TIEMPO_REAL.md).

Mundo sintético con verdad conocida: recorrido de `roca.data.synth`, rig de 6 cámaras alrededor de la pista y
detecciones 2D simuladas (ruido, oclusión del lado lejano y atípicos), convertidas a `Detection2D`.
Todo determinista (semillas fijas). NO modificar para hacer pasar un test: los agentes pueden añadir
fixtures nuevas, pero no cambiar las existentes.
"""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from roca import synth  # noqa: E402
from roca.live.contracts import (N_ALL, N_H, SRC_TRIANGULATED, Detection2D, LiveState)  # noqa: E402
from roca.offline.pipeline import side_vector  # noqa: E402
from roca.offline.protocol import DEMO_PROFILE, IDEAL_PROFILE  # noqa: E402
from roca.core.skeleton import RIDER_KP, hidx  # noqa: E402

FPS = 25.0
SESSION_1211 = ROOT / "sesiones" / "pista_2026-11-12" / "session.json"
# Tramo de la sesión del 12-11 en que las dos cámaras ven al jinete montado y al caballo (frames de vídeo)
REAL_WINDOW = (8185, 8335)


@lru_cache(maxsize=4)
def world(profile_name: str = "demo", n_cams: int = 6, seed: int = 7) -> dict:
    """Recorrido sintético + rig + detecciones 2D. Cacheado: es caro (≈ 4 min de recorrido)."""
    profile = DEMO_PROFILE if profile_name == "demo" else IDEAL_PROFILE
    gt = synth.simulate_ride(profile, fps=FPS, seed=seed)
    X = np.concatenate([gt["horse"], gt["rider"]], axis=1)          # (F,44,3)
    rng = np.random.default_rng(seed + 1)
    true_rig = synth.make_rig(n_cams=n_cams, fps=FPS)
    est_rig, _ = synth.calibrate_rig(true_rig, rng)                   # calibración con error realista
    uv = synth.observe(true_rig, X, side_vector(), gt["gt"]["yaw"], rng)  # (C,F,44,2)
    return {"gt": gt, "X": X, "rig": est_rig, "true_rig": true_rig, "dists": [None] * n_cams, "uv": uv,
            "fps": FPS, "profile": profile_name}


def detections_at(w: dict, f: int, cams=None, t_offset: dict | None = None) -> list[Detection2D]:
    """Detecciones del frame f de cada cámara (todas por defecto). t_offset {cam: s} simula desfases."""
    cams = range(len(w["rig"])) if cams is None else cams
    out = []
    for c in cams:
        uv = w["uv"][c, f]
        conf = np.where(np.isfinite(uv[:, 0]), 0.9, 0.0)
        t = f / w["fps"] + (t_offset or {}).get(c, 0.0)
        out.append(Detection2D(cam=c, index=f, t=t, t_wall=0.0,
                               horse_kp=uv[:N_H].copy(), horse_conf=conf[:N_H].copy(),
                               rider_kp=uv[N_H:].copy(), rider_conf=conf[N_H:].copy()))
    return out


def gt_state(w: dict, f: int, noise_m: float = 0.02, rng=None, X=None) -> LiveState:
    """LiveState 'perfecto + ruido de triangulación' para probar el Coach sin depender de Fusion."""
    rng = rng or np.random.default_rng(f)
    X = (w["X"] if X is None else X)[f] + rng.normal(0, noise_m, (N_ALL, 3))
    gt = w["gt"]
    wi = hidx("withers")
    v = gt["gt"]["speed"][f]
    return LiveState(t=f / w["fps"], t_wall=0.0, X=X, X_std=np.full(N_ALL, max(noise_m, 0.01)),
                     n_views=np.full(N_ALL, 4), source=np.full(N_ALL, SRC_TRIANGULATED, np.int8),
                     horse_xy=X[wi, :2].copy(), horse_speed=float(v), heading=float(gt["gt"]["yaw"][f]),
                     cams=(0, 1, 2, 3))


def inject_lean(w: dict, f0: int, f1: int, deg: float) -> np.ndarray:
    """Copia de X con el tronco del jinete girado `deg` grados (+ adelante, - atrás) alrededor de la pelvis,
    sobre el eje lateral del caballo, en los frames [f0, f1). Solo cabeza, cuello, hombros, codos y manos."""
    X = w["X"].copy()
    upper = [N_H + RIDER_KP.index(n) for n in ("head", "neck", "L_shoulder", "R_shoulder", "L_elbow", "R_elbow",
                                               "L_hand", "R_hand")]
    lh, rh = N_H + RIDER_KP.index("L_hip"), N_H + RIDER_KP.index("R_hip")
    a = np.radians(deg)
    for f in range(f0, f1):
        yaw = w["gt"]["gt"]["yaw"][f]
        fwd = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        pelvis = (X[f, lh] + X[f, rh]) / 2
        for j in upper:
            d = X[f, j] - pelvis
            along, up = d @ fwd, d[2]
            rest = d - along * fwd - up * np.array([0, 0, 1.0])
            # rotación en el plano (fwd, z): + inclina hacia delante
            na = along * np.cos(a) + up * np.sin(a)
            nu = -along * np.sin(a) + up * np.cos(a)
            X[f, j] = pelvis + rest + na * fwd + nu * np.array([0, 0, 1.0])
    return X


def find_stable_segment(w: dict, gait_family: str, min_s: float = 8.0) -> tuple[int, int]:
    """Primer tramo de al menos min_s segundos en un mismo aire (familia: walk/trot/canter)."""
    g = [synth.family(x) for x in w["gt"]["gt"]["gait"]]
    n = int(min_s * w["fps"])
    run = 0
    for f, x in enumerate(g):
        run = run + 1 if x == gait_family else 0
        if run >= n:
            return f - run + 1, f + 1
    raise AssertionError(f"No hay {min_s} s seguidos de {gait_family} en el sintético")


@pytest.fixture(scope="session")
def demo_world():
    return world("demo")


@pytest.fixture(scope="session")
def ideal_world():
    return world("ideal")
