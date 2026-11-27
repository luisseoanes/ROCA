"""Aceptación de roca/live/sources.py (agente roca-captura). ESPEC §4.1."""
import csv
import time

import numpy as np
import pytest

from roca.live.contracts import Frame, FrameSource
from tests.live.conftest import SESSION_1211

cv2 = pytest.importorskip("cv2")
src = pytest.importorskip("roca.live.sources", reason="roca/live/sources.py aún no existe (roca-captura)")

FPS = 30.0
N = 60


def _video(path, n=N, fps=FPS, size=(160, 120)):
    """Vídeo cuyo frame i es una imagen gris de valor 4*i (se recupera i del píxel central)."""
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for i in range(n):
        vw.write(np.full((size[1], size[0], 3), (4 * i) % 256, np.uint8))
    vw.release()
    return str(path)


def _idx(img):
    # canal verde: con mp4v el códec desvía azul y rojo hasta -4 niveles en grises; el verde, ±1
    return int(round(float(img[img.shape[0] // 2, img.shape[1] // 2, 1]) / 4))


@pytest.fixture
def two_videos(tmp_path):
    return [_video(tmp_path / "c0.mp4"), _video(tmp_path / "c1.mp4")]


def _drain(s, cams=2, timeout=10.0):
    got = {c: [] for c in range(cams)}
    t0 = time.time()
    while not s.finished and time.time() - t0 < timeout:
        for c in range(cams):
            f = s.latest(c)
            if f is not None:
                got[c].append(f)
    for c in range(cams):          # lo que quede tras terminar
        while (f := s.latest(c)) is not None:
            got[c].append(f)
    return got


def test_file_source_determinista_con_desfase(two_videos):
    s = src.FileSource(two_videos, offsets=[0, 3], speed=None)
    assert isinstance(s, FrameSource)
    assert s.fps == pytest.approx(FPS, abs=0.01) and s.sizes == [(160, 120), (160, 120)]
    s.start()
    got = _drain(s)
    s.stop()
    f0, f1 = got[0], got[1]
    assert all(isinstance(f, Frame) for f in f0 + f1)
    assert [f.index for f in f0] == list(range(N)), "speed=None entrega todos los frames, en orden"
    assert f1[0].index == 3 and f1[0].t == pytest.approx(0.0) and _idx(f1[0].image) == 3
    assert f0[10].t == pytest.approx(10 / FPS)
    # mismo instante en las dos cámaras = misma t
    assert f1[10].t == pytest.approx(f0[10].t) and f1[10].index == 13


def test_file_source_tiempo_real_descarta_y_no_se_retrasa(two_videos):
    s = src.FileSource(two_videos, speed=1.0)
    s.start()
    t0 = time.monotonic()
    seen = []
    time.sleep(0.5)                       # el consumidor se "atasca" medio segundo
    f = s.latest(0)
    assert f is not None
    lag = (time.monotonic() - t0) - f.t
    assert lag < 0.15, f"latest() debe dar el frame más reciente (retraso {lag:.2f} s)"
    assert s.latest(0) is None or s.latest(0).index > f.index
    while not s.finished and time.monotonic() - t0 < 5:
        x = s.latest(0)
        if x is not None:
            seen.append(x)
        time.sleep(0.01)
    s.stop()
    dur = time.monotonic() - t0
    assert 1.6 < dur < 3.0, f"60 frames a 30 fps deben durar ~2 s (duró {dur:.2f} s)"
    assert all(abs((x.t_wall - t0) - x.t) < 0.15 for x in seen), "t sigue al reloj de pared"


def test_rango_de_frames(two_videos):
    s = src.FileSource(two_videos, start_frame=20, stop_frame=30, speed=None)
    s.start()
    got = _drain(s)
    s.stop()
    assert [f.index for f in got[0]] == list(range(20, 30))
    assert got[0][0].t == pytest.approx(20 / FPS), "t es el reloj de la sesión, no depende de start_frame"


def test_recorder(tmp_path, two_videos):
    rec = src.Recorder(str(tmp_path / "grab"), ["c0", "c1"], FPS, [(160, 120), (160, 120)])
    s = src.FileSource(two_videos, speed=None, recorder=rec)
    s.start()
    _drain(s)
    s.stop()
    out = rec.close()
    assert len(out["videos"]) == 2 and len(out["timestamps"]) == 2
    for v, ts in zip(out["videos"], out["timestamps"]):
        cap = cv2.VideoCapture(v)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        assert n == N
        rows = list(csv.DictReader(open(ts)))
        assert len(rows) == N and set(("frame", "t", "t_wall")) <= set(rows[0])


def test_camera_source_interfaz():
    """Sin cámara física: con un vídeo como 'URL' debe funcionar igual (OpenCV acepta rutas)."""
    assert hasattr(src, "CameraSource")


def test_open_session_source():
    if not SESSION_1211.exists():
        pytest.skip("no está la sesión del 12-11")
    s = src.open_session_source(str(SESSION_1211), speed=None, start_s=100.0, duration_s=0.5)
    assert s.names == ["CAM_IPHONE", "CAM_SAMSUNG"] and s.sizes[0] == (1920, 1080)
    s.start()
    got = _drain(s, timeout=30)
    s.stop()
    assert len(got[0]) == 15 and got[0][0].t == pytest.approx(100.0, abs=0.04)
