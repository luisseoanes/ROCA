"""Aceptación de roca/live/engine.py y scripts/run_live.py (agente roca-integrador). ESPEC §4.6.

De punta a punta con piezas reales salvo el detector: en sintético, un detector "oráculo" devuelve las
detecciones simuladas del frame, con un retardo de inferencia realista.
"""
import json
import subprocess
import sys
import time

import numpy as np
import pytest

from roca.live.contracts import Detection2D, Frame
from tests.live.conftest import ROOT, SESSION_1211, detections_at

engine = pytest.importorskip("roca.live.engine", reason="roca/live/engine.py aún no existe (roca-integrador)")
fusion = pytest.importorskip("roca.live.fusion")
coach = pytest.importorskip("roca.live.coach")
voice = pytest.importorskip("roca.live.voice")


class SynthSource:
    """FrameSource sintético a ritmo real: imágenes negras pequeñas; el índice lleva al frame de la verdad."""

    def __init__(self, w, f0, f1, speed=1.0):
        self.w, self.f0, self.f1, self.speed = w, f0, f1, speed
        self.names = [c.name for c in w["rig"]]
        self.fps = w["fps"]
        self.sizes = [(64, 36)] * len(self.names)
        self._t0 = None
        self._last = [-1] * len(self.names)
        self._stopped = False

    def start(self):
        self._t0 = time.monotonic()

    def _now_frame(self):
        return self.f0 + int((time.monotonic() - self._t0) * self.fps * self.speed)

    def latest(self, cam):
        f = min(self._now_frame(), self.f1 - 1)
        if f <= self._last[cam] or self._stopped:
            return None
        self._last[cam] = f
        return Frame(cam, f, (f - self.f0) / self.fps, np.zeros((36, 64, 3), np.uint8), time.monotonic())

    @property
    def finished(self):
        return self._stopped or (self._t0 is not None and self._now_frame() >= self.f1)

    def stop(self):
        self._stopped = True


class OracleDetector:
    def __init__(self, w, cam, f0, delay_s=0.03):
        self.w, self.cam, self.f0, self.delay = w, cam, f0, delay_s

    def __call__(self, frame: Frame) -> Detection2D:
        time.sleep(self.delay)
        d = detections_at(self.w, frame.index, [self.cam])[0]
        d.t, d.t_wall, d.index, d.infer_s = frame.t, frame.t_wall, frame.index, self.delay
        return d


def test_de_punta_a_punta_sintetico(demo_world, tmp_path):
    w = demo_world
    f0, f1 = 2500, 2500 + int(20 * w["fps"])        # 20 s de recorrido
    srcs = SynthSource(w, f0, f1, speed=2.0)        # a doble velocidad para que el test dure 10 s
    dets = [OracleDetector(w, c, f0) for c in range(len(w["rig"]))]
    fu = fusion.Fusion(w["rig"], w["dists"], w["fps"])
    co = coach.Coach(w["fps"])
    sp = voice.NullSpeaker()
    res = engine.run_live(srcs, dets, fu, co, sp, str(tmp_path), fusion_hz=25.0)
    for name in ("live_log.jsonl", "cues.json", "latencias.json"):
        assert (tmp_path / name).exists(), f"falta {name}"
    lat = json.loads((tmp_path / "latencias.json").read_text())
    print("latencias:", lat)
    assert lat["imagen_a_estado_p95_s"] <= 0.4
    assert min(lat["hz_por_camara"]) >= 8
    lines = (tmp_path / "live_log.jsonl").read_text().strip().splitlines()
    assert len(lines) >= 0.8 * 20 / 0.2 / 2, "un estado resumido cada 0,2 s (de recorrido)"
    cues = json.loads((tmp_path / "cues.json").read_text())
    assert {"emitidos", "descartados"} <= set(cues)
    assert len(sp.said) == len(cues["emitidos"])
    for c in cues["emitidos"]:
        assert {"t", "key", "text", "priority", "evidence", "latencia_s"} <= set(c)
    assert isinstance(res, dict)


def test_cli_replay_12_11(tmp_path):
    if not SESSION_1211.exists():
        pytest.skip("no está la sesión del 12-11")
    pytest.importorskip("rtmlib")
    pytest.importorskip("torch")
    cmd = [sys.executable, str(ROOT / "scripts" / "run_live.py"), str(SESSION_1211), "--replay", "--desde", "273",
           "--durante", "6", "--voz", "none", "--sin-3d", "--salida", str(tmp_path)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    lat = json.loads((tmp_path / "latencias.json").read_text())
    assert min(lat["hz_por_camara"]) >= 8
    assert lat["imagen_a_estado_p95_s"] <= 0.4


def test_informe_muestra_avisos():
    """El informe web debe leer los avisos (cues.json) y pintarlos en la línea de tiempo."""
    src = (ROOT / "roca" / "offline" / "report.py").read_text(encoding="utf-8")
    js = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
    assert "cues" in src and "cues" in js
