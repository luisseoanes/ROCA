"""Aceptación de roca/live/detect.py (agente roca-detector). ESPEC §3 y §4.2.

Necesitan .venv-dlc (rtmlib + onnxruntime + DeepLabCut) y los vídeos de la sesión del 12-11.
Se comparan con las detecciones completas del pipeline de después (caché en work/detections), que son la
referencia de calidad: el detector rápido puede ser algo peor, pero no mucho.
"""
import glob
import json
import time
from pathlib import Path

import numpy as np
import pytest

from roca.live.contracts import Detection2D, Frame, LiveDetector
from tests.live.conftest import REAL_WINDOW, ROOT, SESSION_1211

pytest.importorskip("rtmlib")
pytest.importorskip("torch")   # detect.py elige dispositivo con torch (entorno .venv-dlc)
cv2 = pytest.importorskip("cv2")
det = pytest.importorskip("roca.live.detect", reason="roca/live/detect.py aún no existe (roca-detector)")

SES = SESSION_1211.parent
CAMS = ["CAM_IPHONE", "CAM_SAMSUNG"]


def _need_session():
    if not (SES / "videos" / "CAM_IPHONE.mp4").exists():
        pytest.skip("no están los vídeos de la sesión del 12-11")


def _frames(cam, f0, f1):
    cap = cv2.VideoCapture(str(SES / "videos" / f"{cam}.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    out = []
    for f in range(f0, f1):
        ok, img = cap.read()
        if not ok:
            break
        out.append(Frame(cam=CAMS.index(cam), index=f, t=f / 30.0, image=img, t_wall=time.monotonic()))
    cap.release()
    return out


def _reference(cam, kind):
    p = glob.glob(str(SES / "work" / "detections" / f"{cam}_{kind}_*.npz"))
    if not p:
        pytest.skip("no está la caché de detecciones completas")
    d = np.load(p[0])
    kp, conf, frames = d["kp"], d["conf"], d["frames"]   # una sola descompresión (npz comprimido)
    return {int(f): (kp[i], conf[i]) for i, f in enumerate(frames)}


@pytest.mark.parametrize("cam", CAMS)
def test_calidad_frente_al_pipeline_completo(cam):
    _need_session()
    ref_r, ref_h = _reference(cam, "rider"), _reference(cam, "horse")
    d = det.FastDetector(CAMS.index(cam), 30.0)
    assert isinstance(d, LiveDetector)
    e_r, e_h, n_r, n_h = [], [], 0, 0
    frames = _frames(cam, *REAL_WINDOW)
    for fr in frames:
        out = d(fr)
        assert isinstance(out, Detection2D) and out.rider_kp.shape == (18, 2) and out.horse_kp.shape == (26, 2)
        rk, rc = ref_r[fr.index]
        ok = (rc >= 0.4) & (out.rider_conf >= 0.3)
        n_r += int((out.rider_conf >= 0.3).sum() >= 12)
        e_r += list(np.linalg.norm(out.rider_kp[ok] - rk[ok], axis=1))
        hk, hc = ref_h[fr.index]
        okh = (hc >= 0.4) & (out.horse_conf >= 0.2)
        n_h += int(okh.sum() >= 6)
        e_h += list(np.linalg.norm(out.horse_kp[okh] - hk[okh], axis=1))
    F = len(frames)
    print(f"{cam}: jinete en {n_r}/{F} frames, error mediano {np.median(e_r):.1f} px; "
          f"caballo en {n_h}/{F}, error mediano {np.median(e_h):.1f} px")
    assert n_r >= 0.9 * F, "el jinete debe salir en ≥ 90 % de los frames donde el pipeline completo lo ve"
    assert np.median(e_r) <= 12.0, "puntos del jinete a ≤ 12 px (mediana) del pipeline completo"
    assert n_h >= 0.8 * F, "el caballo (≥ 6 puntos, propagados incluidos) en ≥ 80 % de los frames"
    assert np.median(e_h) <= 20.0, "puntos del caballo a ≤ 20 px (mediana) del pipeline completo"


def test_velocidad_dos_camaras_en_paralelo():
    """ESPEC §3: ≥ 8 Hz por cámara con las 2 cámaras 1080p a la vez (hilos), en este equipo."""
    _need_session()
    from concurrent.futures import ThreadPoolExecutor
    dets = det.build_detectors(2, 30.0)
    frames = [_frames(c, REAL_WINDOW[0], REAL_WINDOW[0] + 50) for c in CAMS]   # ~600 MB en memoria
    for c in range(2):                       # calentamiento (carga de modelos, primera búsqueda)
        for fr in frames[c][:10]:
            dets[c](fr)

    def run(c):
        t0 = time.perf_counter()
        for fr in frames[c][10:]:
            dets[c](fr)
        return (len(frames[c]) - 10) / (time.perf_counter() - t0)

    with ThreadPoolExecutor(2) as ex:
        hz = list(ex.map(run, range(2)))
    print(f"Hz por cámara en paralelo: {[round(h, 1) for h in hz]}")
    assert min(hz) >= 8.0, f"{min(hz):.1f} Hz < 8 Hz por cámara (ESPEC §3)"


def test_bench_registrado():
    p = ROOT / "docs" / "fabrica" / "bench.json"
    assert p.exists(), "falta docs/fabrica/bench.json (scripts/fabrica/bench_live.py)"
    b = json.loads(p.read_text())
    for k in ("hz_por_camara", "hz_caballo_por_camara", "infer_ms_p50", "infer_ms_p95", "equipo", "config"):
        assert k in b, f"bench.json sin '{k}'"
