"""Fusión con el montaje de campo (VERIFICACION.md, F3): cámaras bajas y una sola cámara viendo al caballo.

Con los móviles a 1,3 m (sesión del 12-11) el plano de la cruz casi pasa por la cámara y no sirve para situar al
caballo con una sola vista. La posición, la velocidad y el rumbo tienen que salir igualmente (de los cascos o del
tronco), sin saltos imposibles y con una medida de fiabilidad en `meta` para que el Coach descarte lo malo.

Dos partes:
  * sintético con una cámara a 1,3 m de altura (siempre se ejecuta);
  * regresión con las detecciones completas en caché de la sesión del 12-11, 60–210 s (skip si no está la caché).
"""
from __future__ import annotations

import glob
from functools import lru_cache

import numpy as np
import pytest

from roca import synth
from roca.core.camera import look_at
from roca.live.contracts import N_H, Detection2D
from roca.offline.pipeline import side_vector
from roca.core.skeleton import hidx
from tests.live.conftest import SESSION_1211, detections_at

fusion_mod = pytest.importorskip("roca.live.fusion", reason="roca/live/fusion.py aún no existe (roca-fusion)")

SPAN = range(1500, 3000)
REAL_SPAN_S = (60.0, 210.0)


def _dets(uv_f, cam, f, fps):
    c = np.where(np.isfinite(uv_f[:, 0]), 0.9, 0.0)
    return Detection2D(cam, f, f / fps, 0.0, uv_f[:N_H].copy(), c[:N_H].copy(), uv_f[N_H:].copy(), c[N_H:].copy())


@pytest.mark.parametrize("eye", [(45.0, 5.0, 1.3), (20.0, -14.0, 1.3)], ids=["cabecera_C", "lateral_B"])
def test_camara_baja_sola_da_velocidad_y_cobertura(demo_world, eye):
    """Una cámara a 1,3 m: antes del arreglo, velocidad finita en el 19 % de los instantes con caballo visible y
    cobertura del caballo del 16 % (solo los cascos). Ahora 97-98 % y 97 %.

    Umbrales: velocidad finita ≥ 90 % (el Coach la necesita para el aire y el aviso de seguridad), cobertura del
    caballo ≥ 80 %, error medio de velocidad ≤ 0,8 m/s y de posición ≤ 2,5 m. La posición con una cámara baja está
    limitada por la geometría (el casco se corta con el suelo con un rayo que baja 1,25 m en 15-35 m: cada 0,1 m de
    casco levantado son 1,2-2,8 m de error); por eso el error medido (1,3-1,6 m) va con `horse_xy_std_m`.
    """
    w = demo_world
    X = w["X"]
    cam = look_at("baja", eye, (20.0, 0.0, 1.0), w["rig"][0].K, 3840, 2160, w["fps"])
    uv = synth.observe([cam], X, side_vector(), w["gt"]["gt"]["yaw"], np.random.default_rng(3))
    fu = fusion_mod.Fusion([cam], [None], w["fps"])
    states = [fu.update([_dets(uv[0, f], 0, f, w["fps"])]) for f in SPAN]
    vis = np.array([np.isfinite(uv[0, f, :N_H, 0]).sum() >= 6 for f in SPAN])
    sp = np.array([s.horse_speed for s in states])
    xy = np.array([s.horse_xy for s in states])
    cov = np.array([np.isfinite(s.X[:N_H, 0]).mean() for s in states])
    e_xy = np.linalg.norm(xy - X[list(SPAN)][:, hidx("withers"), :2], axis=1)
    e_v = np.abs(sp - w["gt"]["gt"]["speed"][list(SPAN)])
    print(f"{eye}: velocidad finita {np.isfinite(sp[vis]).mean() * 100:.1f} %, cobertura caballo "
          f"{cov[vis].mean() * 100:.0f} %, error velocidad {np.nanmean(e_v[vis]):.2f} m/s, posición {np.nanmean(e_xy[vis]):.2f} m")
    assert np.isfinite(sp[vis]).mean() >= 0.90
    assert cov[vis].mean() >= 0.80
    assert np.nanmean(e_v[vis]) <= 0.8
    assert np.nanmean(e_xy[vis]) <= 2.5
    assert all("horse_xy_std_m" in s.meta and "horse_xy_src" in s.meta for s in states)


def test_rechaza_saltos_imposibles(demo_world):
    """Un paso con las detecciones de 4 s después (el caballo ~12 m más allá) no mueve horse_xy más de 2,5 m."""
    w = demo_world
    fu = fusion_mod.Fusion(w["rig"], w["dists"], w["fps"])
    cams = [0, 1, 2]
    for f in range(SPAN.start, SPAN.start + 50):
        prev = fu.update(detections_at(w, f, cams))
    f = SPAN.start + 50
    far = detections_at(w, f + 100, cams)
    for d in far:
        d.index, d.t = f, f / w["fps"]
    st = fu.update(far)
    step = np.linalg.norm(st.horse_xy - prev.horse_xy)
    assert np.linalg.norm(w["X"][f + 100, hidx("withers"), :2] - w["X"][f, hidx("withers"), :2]) > 8
    assert step <= 2.5, f"horse_xy saltó {step:.1f} m en un paso"
    assert st.meta["horse_xy_jump_rejected"]
    st = fu.update(detections_at(w, f + 1, cams))
    assert np.linalg.norm(st.horse_xy - w["X"][f + 1, hidx("withers"), :2]) < 0.3, "vuelve a la pista buena"


# ----------------------------------------------------------------------------- datos reales del 12-11

@lru_cache(maxsize=1)
def _real_cache():
    """Detecciones completas en caché (pipeline de después) de las dos cámaras. Se cargan una sola vez."""
    if not SESSION_1211.exists():
        return None
    rig, dists, fps = fusion_mod.load_session_rig(str(SESSION_1211))
    det_dir = SESSION_1211.parent / "work" / "detections"
    data = []
    for cam in rig:
        h = sorted(glob.glob(str(det_dir / f"{cam.name}_horse_*.npz")))
        r = sorted(glob.glob(str(det_dir / f"{cam.name}_rider_*.npz")))
        if len(h) != 1 or len(r) != 1:
            return None
        with np.load(h[0]) as hz, np.load(r[0]) as rz:
            if not np.array_equal(hz["frames"], rz["frames"]):
                return None
            data.append({"frames": hz["frames"], "hk": hz["kp"].astype(float), "hc": hz["conf"].astype(float),
                         "rk": rz["kp"].astype(float), "rc": rz["conf"].astype(float)})
    return rig, dists, fps, data


@lru_cache(maxsize=1)
def _real_run():
    c = _real_cache()
    if c is None:
        return None
    rig, dists, fps, data = c
    fu = fusion_mod.Fusion(rig, dists, fps)
    pos = [{int(f): i for i, f in enumerate(d["frames"])} for d in data]
    states, vis = [], []
    for f in range(int(REAL_SPAN_S[0] * fps), int(REAL_SPAN_S[1] * fps)):
        dets, v = [], False
        for cam, (d, p) in enumerate(zip(data, pos)):
            i = p.get(f)
            if i is None:
                continue
            # en session.json los offsets son 0 (vídeos re-muestreados a un reloj común): t = frame / fps
            dets.append(Detection2D(cam, f, f / fps, 0.0, d["hk"][i].copy(), d["hc"][i].copy(),
                                    d["rk"][i].copy(), d["rc"][i].copy()))
            v |= int((d["hc"][i] >= fu.min_conf).sum()) >= 6
        states.append(fu.update(dets))
        vis.append(v)
    return states, np.array(vis), fps


def _real_or_skip():
    r = _real_run()
    if r is None:
        pytest.skip("no está la sesión del 12-11 o su caché de detecciones (work/detections)")
    return r


def test_real_velocidad_disponible_con_caballo_visible():
    """Antes del arreglo: velocidad finita en el 82,9 % de los instantes con el caballo visible (≥ 6 puntos en
    alguna cámara); en los tramos de una sola cámara (281-286 s) caía a NaN y el Coach pasaba a `halt`. Ahora 97,9 %.
    Umbral 95 %: deja margen para el arranque y los huecos de < 0,6 s en que ninguna cámara da cascos ni tronco."""
    states, vis, _ = _real_or_skip()
    sp = np.array([s.horse_speed for s in states])
    frac = np.isfinite(sp[vis]).mean()
    print(f"velocidad finita con caballo visible: {frac * 100:.1f} % ({vis.mean() * 100:.0f} % de instantes visibles)")
    assert frac >= 0.95
    cov = np.array([np.isfinite(s.X[:N_H, 0]).mean() for s in states])
    print(f"cobertura del caballo con caballo visible: {cov[vis].mean() * 100:.1f} %")
    assert cov[vis].mean() >= 0.70, "antes 58 %, ahora 78 %: con una cámara solo salían los cascos"
    assert np.nanpercentile(sp, 95) <= 8.0, "velocidades de más de 8 m/s son imposibles en la pista"


def test_real_sin_saltos_imposibles_de_posicion():
    """Saltos de horse_xy. Antes: 76 pasos de > 2 m entre estados seguidos (máx. 20,9 m) y ventanas de
    1 s con > 8 m de desplazamiento (9,9 % de las 3358 con posición en los dos extremos; antes no había
    `horse_xy_std_m` y todas cuentan como fiables). Ahora: 9 pasos (máx. 4,8 m, reenganches tras perder la pista) y un
    1,1 % de 2664 ventanas, contadas solo donde `horse_xy_std_m` < 1 m en los dos extremos (lo que el Coach usaría).

    Umbrales: ≤ 15 pasos de > 2 m en 150 s (un caballo a 7 m/s recorre 0,23 m entre estados a 30 Hz; lo que pase
    de 2 m es un error de la medida y debe ser raro) y ≤ 2 % de ventanas fiables de 1 s con > 8 m (8 m/s sostenidos
    durante 1 s no se dan en una pista de doma)."""
    states, _, fps = _real_or_skip()
    xy = np.array([s.horse_xy for s in states])
    std = np.array([s.meta.get("horse_xy_std_m", 0.0) for s in states])   # sin la medida: todo cuenta como fiable
    step = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    n = int(fps)
    d1 = np.linalg.norm(xy[n:] - xy[:-n], axis=1)
    ok = np.isfinite(d1) & (std[n:] < 1.0) & (std[:-n] < 1.0)
    frac_1s = float((d1[ok] > 8.0).mean()) if ok.any() else 0.0
    print(f"pasos > 2 m: {int((step > 2).sum())} (máx. {np.nanmax(step):.1f} m); ventanas fiables de 1 s con > 8 m: "
          f"{frac_1s * 100:.1f} % de {int(ok.sum())}")
    assert int((step > 2).sum()) <= 15
    assert frac_1s <= 0.02
    assert all(isinstance(s.meta.get("horse_xy_src"), str) for s in states)
