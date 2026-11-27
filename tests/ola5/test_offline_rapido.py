"""Ola 5 (docs/fabrica/ESPEC_OLA5.md §1 y §3): 3D de después rápido y reutilización de las detecciones del vivo.

Se saltan hasta que exista el código (roca/detectors/rapido.py y el guardado en el motor).
"""
import glob
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

pytest.importorskip("rtmlib")
pytest.importorskip("torch")
cv2 = pytest.importorskip("cv2")
rapido = pytest.importorskip("roca.detectors.rapido", reason="roca/detectors/rapido.py aún no existe (ola 5, roca-detector)")

SES = ROOT / "sesiones" / "pista_2026-11-12"
CAMS = ["CAM_IPHONE", "CAM_SAMSUNG"]
VENTANA = (8185, 8335)   # las dos cámaras ven jinete y caballo (tests/live/conftest.py: REAL_WINDOW)


def _need():
    if not (SES / "videos" / "CAM_IPHONE.mp4").exists():
        pytest.skip("no están los vídeos de la sesión del 12-11")


def _ref(cam, kind):
    p = glob.glob(str(SES / "work" / "detections" / f"{cam}_{kind}_*.npz"))
    if not p:
        pytest.skip("no está la caché de detecciones completas")
    d = np.load(p[0])
    kp, conf, fr = d["kp"], d["conf"], d["frames"]
    return {int(f): (kp[i], conf[i]) for i, f in enumerate(fr)}


def test_calidad_del_detector_rapido_de_video():
    """El 3D rápido no puede perder calidad: jinete ≤ 3 px y caballo ≤ 5 px de mediana frente al pipeline completo."""
    _need()
    frames = list(range(*VENTANA))
    for c, cam in enumerate(CAMS):
        det = rapido.RapidoVideoDetector(fps=30.0)
        hk, hc, rk, rc = det.detect_video(str(SES / "videos" / f"{cam}.mp4"), frames)
        assert hk.shape == (len(frames), 26, 2) and rk.shape == (len(frames), 18, 2)
        ref_h, ref_r = _ref(cam, "horse"), _ref(cam, "rider")
        e_h, e_r = [], []
        for i, f in enumerate(frames):
            k, cf = ref_h[f]
            ok = (cf >= 0.4) & (hc[i] >= 0.2)
            e_h += list(np.linalg.norm(hk[i][ok] - k[ok], axis=1))
            k, cf = ref_r[f]
            ok = (cf >= 0.4) & (rc[i] >= 0.3)
            e_r += list(np.linalg.norm(rk[i][ok] - k[ok], axis=1))
        print(f"{cam}: jinete {np.median(e_r):.2f} px, caballo {np.median(e_h):.2f} px")
        assert np.median(e_r) <= 3.0
        assert np.median(e_h) <= 5.0


def test_velocidad_igual_o_mejor_que_tiempo_real():
    """ESPEC_OLA5 §1: 3D de después ≤ 1× la duración → ≥ 30 frames/s por cámara con 2 cámaras en paralelo."""
    _need()
    frames = list(range(VENTANA[0], VENTANA[0] + 120))

    def run(cam):
        det = rapido.RapidoVideoDetector(fps=30.0)
        det.detect_video(str(SES / "videos" / f"{cam}.mp4"), frames[:10])     # calentamiento
        t0 = time.perf_counter()
        det.detect_video(str(SES / "videos" / f"{cam}.mp4"), frames)
        return len(frames) / (time.perf_counter() - t0)

    with ThreadPoolExecutor(2) as ex:
        fps = list(ex.map(run, CAMS))
    print("frames/s por cámara (2 en paralelo):", [round(x, 1) for x in fps])
    assert min(fps) >= 30.0, f"{min(fps):.1f} frames/s < 30: el 3D tardaría más que la clase"


def test_session_json_admite_rapido():
    from roca.detectors import build_guided  # noqa: F401  (la API anterior sigue)
    from roca.offline import session
    assert "rapido" in (session.__doc__ or "") + Path(session.__file__).read_text(encoding="utf-8"), \
        "session.json debe documentar y admitir detectors: {\"type\": \"rapido\"}"


def test_el_vivo_guarda_sus_detecciones(tmp_path):
    """ESPEC_OLA5 §3.2: run_live guarda detecciones_vivo/<cam>.npz con el índice de frame del vídeo grabado."""
    engine = pytest.importorskip("roca.live.engine")
    from tests.live.conftest import world
    from tests.live.test_engine import OracleDetector, SynthSource
    from roca.live import coach, fusion, voice
    w = world("demo")
    f0, f1 = 2500, 2500 + int(6 * w["fps"])
    src = SynthSource(w, f0, f1, speed=2.0)
    dets = [OracleDetector(w, c, f0) for c in range(len(w["rig"]))]
    engine.run_live(src, dets, fusion.Fusion(w["rig"], w["dists"], w["fps"]), coach.Coach(w["fps"]),
                    voice.NullSpeaker(), str(tmp_path), fusion_hz=25.0)
    files = sorted((tmp_path / "detecciones_vivo").glob("*.npz"))
    assert len(files) == len(w["rig"]), "un npz por cámara"
    d = np.load(files[0])
    for k in ("frames", "horse_kp", "horse_conf", "rider_kp", "rider_conf"):
        assert k in d.files, f"falta {k}"
    assert d["horse_kp"].shape[1:] == (26, 2) and len(d["frames"]) > 0
    assert np.all(np.diff(d["frames"]) > 0), "frames en orden y sin repetir"
