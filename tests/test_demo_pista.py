"""scripts/demo_pista.py: la reproyección que se dibuja sobre el vídeo real y el recorte que sigue al binomio."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
pytest.importorskip("cv2")

from roca.core.camera import intrinsics, look_at  # noqa: E402
from scripts.demo_pista import avisos_live, proyectar, ventana_seguimiento  # noqa: E402


def _camara():
    return look_at("C1", eye=(45.0, 0.0, 1.3), target=(20.0, 0.0, 1.0), K=intrinsics(900, 1920, 1080),
                   width=1920, height=1080)


def test_proyeccion_igual_que_la_camara_sin_distorsion():
    cam = _camara()
    rng = np.random.default_rng(0)
    X = rng.uniform([5, -8, 0], [35, 8, 2.5], (4, 44, 3))
    X[1, 3] = np.nan
    uv = proyectar(cam, None, X)
    ref, _ = cam.project(X.reshape(-1, 3))
    ok = np.isfinite(X.reshape(-1, 3)).all(axis=1)
    np.testing.assert_allclose(uv.reshape(-1, 2)[ok], ref.reshape(-1, 2)[ok], atol=1e-6)
    assert np.isnan(uv[1, 3]).all(), "sin punto 3D no se dibuja nada"


def test_punto_detras_de_la_camara_no_se_dibuja():
    cam = _camara()
    X = np.array([[[60.0, 0.0, 1.0], [20.0, 0.0, 1.0]]])     # el primero, a la espalda de la cámara
    uv = proyectar(cam, None, X)
    assert np.isnan(uv[0, 0]).all() and np.isfinite(uv[0, 1]).all()


def test_recorte_dentro_de_la_imagen_y_sin_tirones():
    n = 120
    uv = np.full((n, 44, 2), np.nan)
    uv[:60, :, 0], uv[:60, :, 1] = 1900.0, 540.0                  # junto al borde derecho
    uv[80:, :, 0], uv[80:, :, 1] = 300.0, 100.0                   # salto, con un hueco de 20 frames antes
    c = ventana_seguimiento(uv, 1920, 1080, tam=(640, 360), suavizado_s=1.0, fps=30)
    assert c.shape == (n, 4)
    assert (c[:, 0] >= 0).all() and (c[:, 0] + c[:, 2] <= 1920).all()
    assert (c[:, 1] >= 0).all() and (c[:, 1] + c[:, 3] <= 1080).all()
    assert c[0, 0] == 1920 - 640, "pegado al borde, sin salirse"
    assert np.abs(np.diff(c[:, 0])).max() < 200, "el suavizado reparte el salto en varios frames"
    x0, y0 = c[-1, :2]
    assert x0 <= 300 <= x0 + 640 and y0 <= 100 <= y0 + 360, "al final, el binomio dentro del recorte"


def test_avisos_del_modo_en_vivo_en_el_tramo(tmp_path):
    (tmp_path / "cues.json").write_text(json.dumps({"emitidos": [
        {"t": 95.0, "text": "Talón abajo", "tipo": "aviso", "category": "jinete", "latencia_s": 0.4},
        {"t": 150.0, "text": "Fuera del tramo", "tipo": "aviso", "category": "aire"}], "descartados": [1, 2]}))
    (tmp_path / "latencias.json").write_text(json.dumps({"hz_por_camara": [25.0, 24.0]}))
    r = avisos_live(tmp_path, 90.0, 120.0)
    assert [a["texto"] for a in r["avisos"]] == ["Talón abajo"] and r["avisos"][0]["t"] == 5.0
    assert r["latencias"]["hz_por_camara"] == [25.0, 24.0] and r["descartados"] == 2
    assert avisos_live(tmp_path / "no_existe", 0, 10) is None
