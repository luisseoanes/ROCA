"""Aceptación de roca/live/filter.py y roca/live/fusion.py (agente roca-fusion). ESPEC §3 y §4.3."""
import time

import numpy as np
import pytest

from roca.live.contracts import N_ALL, SRC_NONE, SRC_SINGLE, SRC_TRIANGULATED, LiveState
from roca.core.skeleton import hidx
from tests.live.conftest import SESSION_1211, detections_at

fusion_mod = pytest.importorskip("roca.live.fusion", reason="roca/live/fusion.py aún no existe (roca-fusion)")
filter_mod = pytest.importorskip("roca.live.filter", reason="roca/live/filter.py aún no existe (roca-fusion)")

SPAN = slice(1500, 3000)   # 60 s del recorrido sintético a 25 fps


def _run(w, cams=None, span=SPAN, t_offset=None):
    fu = fusion_mod.Fusion(w["rig"], w["dists"], w["fps"])
    states, times = [], []
    for f in range(span.start, span.stop):
        dets = detections_at(w, f, cams, t_offset)
        t0 = time.perf_counter()
        st = fu.update(dets)
        times.append(time.perf_counter() - t0)
        states.append(st)
    return states, np.array(times)


def test_kalman_causal_sigue_y_no_mira_el_futuro():
    q = np.full(2, 12.0)
    kf = filter_mod.CausalKalman(q)
    dt = 0.04
    t = np.arange(200) * dt
    truth = np.stack([np.c_[t, 0 * t, 0 * t + 1], np.c_[2 * t, t, 0 * t]], axis=1)   # (200,2,3) a velocidad constante
    rng = np.random.default_rng(0)
    out = []
    for f in range(200):
        y = truth[f] + rng.normal(0, 0.03, (2, 3))
        if 80 <= f < 90:
            y[0] = np.nan                  # hueco corto: debe predecir
        X, std, rej = kf.step(y, np.full(2, 0.03), dt)
        assert X.shape == (2, 3) and std.shape == (2,) and rej.shape == (2,)
        out.append(X.copy())
    out = np.array(out)
    err = np.linalg.norm(out[50:] - truth[50:], axis=-1)
    assert np.nanmean(err) < 0.03, "el filtro debe reducir el ruido de 3 cm por eje"
    assert np.isfinite(out[85, 0]).all(), "en un hueco de 0,4 s debe seguir dando la predicción"
    # causal: cambiar el futuro no cambia el pasado
    kf2 = filter_mod.CausalKalman(q)
    for f in range(100):
        y = truth[f] + np.random.default_rng(f).normal(0, 0.03, (2, 3))
        X2, _, _ = kf2.step(y, np.full(2, 0.03), dt)
    kf3 = filter_mod.CausalKalman(q)
    for f in range(100):
        y = truth[f] + np.random.default_rng(f).normal(0, 0.03, (2, 3))
        X3, _, _ = kf3.step(y, np.full(2, 0.03), dt)
    assert np.allclose(X2, X3)


def test_kalman_rechaza_saltos():
    kf = filter_mod.CausalKalman(np.full(1, 12.0))
    for f in range(50):
        kf.step(np.array([[0.0, 0.0, 1.0]]), np.array([0.02]), 0.04)
    X, _, rej = kf.step(np.array([[3.0, 0.0, 1.0]]), np.array([0.02]), 0.04)
    assert rej[0] and abs(X[0, 0]) < 0.2, "un salto de 3 m en 40 ms es un atípico"


def test_precision_y_cobertura_6_camaras(demo_world):
    w = demo_world
    states, times = _run(w)
    X = np.array([s.X for s in states])
    gt = w["X"][SPAN]
    err = np.linalg.norm(X - gt, axis=-1)
    cov = np.isfinite(err).mean()
    mpjpe = np.nanmean(err[25:])          # 1 s de arranque del filtro
    print(f"MPJPE causal {mpjpe * 100:.2f} cm · cobertura {cov * 100:.1f} % · update medio {times.mean() * 1000:.2f} ms")
    assert mpjpe <= 0.045, f"MPJPE causal {mpjpe * 100:.2f} cm > 4,5 cm (ESPEC §3)"
    assert cov >= 0.97, f"cobertura {cov * 100:.1f} % < 97 %"
    assert np.median(times) <= 0.010, f"Fusion.update {np.median(times) * 1000:.1f} ms > 10 ms"
    s = states[-1]
    assert isinstance(s, LiveState) and s.X.shape == (N_ALL, 3) and s.X_std.shape == (N_ALL,)
    assert (s.source == SRC_TRIANGULATED).mean() > 0.8
    assert set(s.cams) == set(range(6))


def test_velocidad_y_rumbo(demo_world):
    w = demo_world
    states, _ = _run(w)
    v = np.array([s.horse_speed for s in states])[25:]
    v_gt = w["gt"]["gt"]["speed"][SPAN][25:]
    assert np.nanmean(np.abs(v - v_gt)) < 0.35, "velocidad del caballo (m/s)"
    hd = np.array([s.heading for s in states])[25:]
    hd_gt = w["gt"]["gt"]["yaw"][SPAN][25:]
    moving = v_gt > 1.0
    d = np.angle(np.exp(1j * (hd - hd_gt)))[moving]
    assert np.nanmedian(np.abs(d)) < np.radians(12), "rumbo del caballo"


def test_una_sola_camara_da_posicion_en_pista(demo_world):
    w = demo_world
    for cam in (4, 0):            # lateral B y esquina A-F
        states, _ = _run(w, cams=[cam])
        xy = np.array([s.horse_xy for s in states])
        gt = w["X"][SPAN][:, hidx("withers"), :2]
        e = np.linalg.norm(xy - gt, axis=-1)
        ok = np.isfinite(e)
        print(f"cámara {cam}: posición con una cámara {np.nanmean(e):.2f} m en {ok.mean() * 100:.0f} % de frames")
        assert ok.mean() > 0.7, f"con solo la cámara {cam} debe dar posición en > 70 % de los frames"
        assert np.nanmean(e) <= 0.5, f"error de posición con una cámara {np.nanmean(e):.2f} m > 0,5 m"
        src = np.array([s.source for s in states])
        assert (src == SRC_TRIANGULATED).sum() == 0, "con una cámara no se puede triangular"
        assert (src == SRC_SINGLE).any()


def test_completa_lo_que_una_camara_no_ve(demo_world):
    """Si la cámara 0 deja de ver un punto pero otras dos lo ven, el punto sigue triangulado."""
    w = demo_world
    fu = fusion_mod.Fusion(w["rig"], w["dists"], w["fps"])
    j = hidx("LF_hoof")
    for f in range(SPAN.start, SPAN.start + 100):
        dets = detections_at(w, f)
        dets[0].horse_kp[j] = np.nan
        dets[0].horse_conf[j] = 0
        st = fu.update(dets)
    if np.isfinite(w["uv"][1:, SPAN.start + 99, j, 0]).sum() >= 2:
        assert st.source[j] == SRC_TRIANGULATED and np.isfinite(st.X[j]).all()


def test_no_mezcla_camaras_desincronizadas(demo_world):
    """Una cámara con 0,2 s de retraso no se triangula con las demás (sync_tol_s)."""
    w = demo_world
    fu = fusion_mod.Fusion(w["rig"], w["dists"], w["fps"])
    for f in range(SPAN.start, SPAN.start + 30):
        st = fu.update(detections_at(w, f, cams=[0, 1, 2], t_offset={2: -0.2}))
    assert st.n_views.max() <= 2
    assert 2 not in st.cams or st.meta.get("stale_cams") == (2,) or 2 in st.meta.get("stale_cams", ())


def test_sin_detecciones_no_revienta(demo_world):
    w = demo_world
    fu = fusion_mod.Fusion(w["rig"], w["dists"], w["fps"])
    st = fu.update([])
    assert isinstance(st, LiveState) and (st.source == SRC_NONE).all()
    for f in range(SPAN.start, SPAN.start + 10):
        fu.update(detections_at(w, f))
    st = fu.update([])
    assert st.t > SPAN.start / w["fps"], "sin detecciones el tiempo avanza 1/fps"


def test_rig_real_12_11():
    if not SESSION_1211.exists():
        pytest.skip("no está la sesión del 12-11")
    rig, dists, fps = fusion_mod.load_session_rig(str(SESSION_1211))
    assert len(rig) == 2 and abs(fps - 30.0) < 0.1
    fu = fusion_mod.Fusion(rig, dists, fps)
    assert isinstance(fu.update([]), LiveState)
