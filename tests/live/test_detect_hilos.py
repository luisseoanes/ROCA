"""Detector en vivo con varias cámaras en hilos y modelos compartidos (F7 de docs/fabrica/VERIFICACION.md).

Los FastDetector de distintas cámaras comparten RTMW/YOLOX. Comprueba que:
  * frames vacíos (YOLOX en CoreML lanza una excepción cuando no hay ninguna caja) desde varios hilos a la vez
    dan detecciones vacías sin romper nada;
  * el repliegue a CPU de YOLOX ante otro error, con varios hilos fallando a la vez, no cambia la sesión del
    modelo compartido, crea una sola copia de CPU y da las mismas cajas que la CPU.
Necesita .venv-dlc (rtmlib + onnxruntime) y los modelos en ~/.cache/rtmlib.
"""
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from roca.live.contracts import Frame

pytest.importorskip("rtmlib")
pytest.importorskip("torch")   # detect.py elige dispositivo con torch (entorno .venv-dlc)
cv2 = pytest.importorskip("cv2")
det = pytest.importorskip("roca.live.detect")

N_HILOS = 4


@pytest.fixture(scope="module")
def dets():
    # sin caballo: solo interesa el jinete (YOLOX + RTMW); idle_s=0 para buscar en cada frame vacío
    return det.build_detectors(N_HILOS, 30.0, {"horse": "none", "idle_s": 0.0})


def _vacio(cam, i):
    return Frame(cam=cam, index=i, t=i / 30.0, image=np.full((1080, 1920, 3), 90, np.uint8), t_wall=time.monotonic())


def test_frames_vacios_en_paralelo(dets):
    def run(c):
        outs = [dets[c](_vacio(c, i)) for i in range(6)]
        return all(np.isnan(o.rider_kp).all() and o.meta.get("rider") == "busqueda" for o in outs)

    with ThreadPoolExecutor(N_HILOS) as ex:
        ok = list(ex.map(run, range(N_HILOS)))
    assert all(ok)
    assert all(d.rider is dets[0].rider for d in dets), "los modelos deben compartirse entre cámaras"


class _SesionQueFalla:
    """Sesión de onnxruntime que falla (error que NO es el de "sin cajas") y espera a que fallen todos los hilos
    a la vez, para forzar la carrera del repliegue."""

    def __init__(self, real, n):
        self.real, self.barrera = real, threading.Barrier(n)
        self.llamadas = 0

    def get_inputs(self):
        return self.real.get_inputs()

    def get_outputs(self):
        return self.real.get_outputs()

    def run(self, *a, **k):
        self.llamadas += 1
        try:
            self.barrera.wait(timeout=10)
        except threading.BrokenBarrierError:
            pass
        raise RuntimeError("fallo simulado del proveedor")


def test_repliegue_a_cpu_con_varios_hilos(dets):
    m = dets[0].rider.model.det_model
    original = m.session
    falsa = _SesionQueFalla(original, N_HILOS)
    rng = np.random.default_rng(0)
    imagen = rng.integers(0, 255, (1080, 1920, 3), np.uint8)
    m.session = falsa
    try:
        with ThreadPoolExecutor(N_HILOS) as ex:
            res = list(ex.map(lambda c: dets[c]._people_boxes(imagen), range(N_HILOS)))
        assert m.session is falsa, "el repliegue no debe cambiar la sesión del modelo compartido"
    finally:
        m.session = original
    assert falsa.llamadas == N_HILOS
    copias = [v for k, v in det._MODELS.items() if k[0] == "yolox_cpu" and k[1] == id(dets[0].rider)]
    assert len(copias) == 1, "una sola copia de YOLOX en CPU por modelo compartido"
    assert copias[0].session is not original
    ref = det._cpu_detector(dets[0].rider, 0)(imagen)
    ref = [list(map(float, b[:4])) for b in np.asarray(ref).reshape(-1, 4)] if len(ref) else []
    assert all(np.allclose(r, ref) for r in res) if ref else all(r == [] for r in res)
