"""Ola 5 (docs/fabrica/ESPEC_OLA5.md §2): el modelo del caballo con ajuste fino, en el carril de después y en vivo.

Necesita el proyecto DeepLabCut copiado del otro PC a modelos/<proyecto>/config.yaml. Sin él, se salta.
"""
import glob
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

pytest.importorskip("rtmlib")
pytest.importorskip("torch")
cv2 = pytest.importorskip("cv2")

SES = ROOT / "sesiones" / "pista_2026-11-12"
VENTANA = (8185, 8335)


def _proyecto() -> Path:
    cfgs = sorted(glob.glob(str(ROOT / "modelos" / "*" / "config.yaml")))
    if not cfgs:
        pytest.skip("falta el modelo con ajuste fino en modelos/<proyecto>/config.yaml (copiarlo del otro PC)")
    return Path(cfgs[0])


@pytest.fixture(scope="module")
def onnx_path(tmp_path_factory):
    cfg = _proyecto()
    exp = ROOT / "scripts" / "fabrica" / "exportar_onnx.py"
    if not exp.exists():
        pytest.skip("scripts/fabrica/exportar_onnx.py aún no existe (ola 5, roca-detector)")
    out = tmp_path_factory.mktemp("onnx") / "caballo.onnx"
    r = subprocess.run([sys.executable, str(exp), "--config", str(cfg), "--out", str(out)],
                       capture_output=True, text=True, timeout=1800)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    return out


def test_exporta_onnx_con_su_descripcion(onnx_path):
    meta = json.loads(onnx_path.with_suffix(".json").read_text())
    assert onnx_path.exists() and meta.get("bodyparts")
    assert "licencia" in meta, "caballo.json debe declarar la licencia (solo_prototipo si parte de SuperAnimal/PFERD)"


def test_onnx_igual_que_pytorch_y_rapido(onnx_path):
    """≤ 2 px de mediana frente al mismo modelo en PyTorch (DLCProjectHorse) y ≥ 8 Hz por cámara en vivo."""
    if not (SES / "videos" / "CAM_IPHONE.mp4").exists():
        pytest.skip("no están los vídeos de la sesión del 12-11")
    from roca.detectors.horse import DLCProjectHorse
    from roca.live.contracts import Frame
    from roca.live.detect import FastDetector

    video = str(SES / "videos" / "CAM_IPHONE.mp4")
    frames = list(range(VENTANA[0], VENTANA[0] + 60))
    ref_kp, ref_conf = DLCProjectHorse(str(_proyecto()), Path(onnx_path).parent / "dlc").detect_video(video, frames)

    det = FastDetector(0, 30.0, horse=f"onnx:{onnx_path}", horse_every=1)
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frames[0])
    errs, t = [], []
    for i, f in enumerate(frames):
        ok, img = cap.read()
        assert ok
        t0 = time.perf_counter()
        out = det(Frame(0, f, f / 30.0, img, time.monotonic()))
        t.append(time.perf_counter() - t0)
        m = (ref_conf[i] >= 0.4) & (out.horse_conf >= 0.2)
        errs += list(np.linalg.norm(out.horse_kp[m] - ref_kp[i][m], axis=1))
    cap.release()
    hz = 1.0 / np.median(t[5:])
    print(f"ONNX frente a PyTorch: {np.median(errs):.2f} px de mediana · {hz:.1f} Hz (1 cámara)")
    assert np.median(errs) <= 2.0
    assert hz >= 16.0, "con 1 cámara ≥ 16 Hz para llegar a ≥ 8 Hz por cámara con 2 en paralelo"
