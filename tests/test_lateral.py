"""Controles nuevos de la hoja de iniciados (roca/metrics/lateral.py, ESPEC_AMATEUR §2.4) en sintético con ruido 3D.

Cada control se mide sobre la reconstrucción "verdad" del generador más ruido gaussiano de 2 cm por punto y fotograma
(del orden del error de la triangulación con 4-6 cámaras), y se compara con lo que el generador ha simulado.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from roca.data.synth import simulate_ride  # noqa: E402
from roca.metrics import gait as G  # noqa: E402
from roca.metrics import lateral as LAT  # noqa: E402
from roca.offline.segmentation import segment  # noqa: E402
from roca.reglas import hoja  # noqa: E402
from roca.reglas.hojas import senior_iniciados as SI  # noqa: E402
from roca.reglas.hojas.comun import TP  # noqa: E402

FPS = 50.0
NOISE_M = 0.02


def _ride(profile, seed=7):
    gt = simulate_ride(profile, fps=FPS, seed=seed, hoja="senior_iniciados")
    rng = np.random.default_rng(seed + 100)
    H = gt["horse"] + rng.normal(0, NOISE_M, gt["horse"].shape)
    E = LAT.ejes(H, FPS)
    segs = {s["mov"]: s for s in segment(E["center"], FPS, hoja("senior_iniciados").limites)}
    c = G.detect_contacts(H, FPS)
    st = G.classify_strides(c, E["speed"], FPS)
    runs = G.gait_runs(st, G.detect_halts(E["speed"], FPS))
    return {"gt": gt, "H": H, "E": E, "segs": segs, "contacts": c, "strides": st, "runs": runs,
            "labels": G.frame_labels(st, E["speed"], FPS)}


@pytest.fixture(scope="module")
def ideal():
    return _ride(SI.IDEAL_PROFILE)


@pytest.fixture(scope="module")
def demo():
    return _ride(SI.DEMO_PROFILE)


def _w(r, n):
    return r["segs"][n]["f0"], r["segs"][n]["f1"]


def test_cesion_eje_y_lado(ideal, demo):
    """Ideal: eje paralelo al lado largo (0°). Demo: 22° de desvío. Error < 2°; lado y nuca correctos."""
    for r, dev in ((ideal, 0.0), (demo, 22.0)):
        f0, f1 = _w(r, 4)
        a = LAT.cesion(r["E"], f0, f1, TP["D"], TP["B"], "L")
        b = LAT.cesion(r["E"], f0, f1, TP["B"], TP["G"], "R")
        assert a["lado"] == "R" and b["lado"] == "L" and a["lado_ok"] and b["lado_ok"]
        assert abs(a["eje_dev_abs_deg"] - dev) < 2.0 and abs(b["eje_dev_abs_deg"] - dev) < 2.0, (a, b)
        assert a["nuca_deg"] > 3 and b["nuca_deg"] > 3          # 6° simulados hacia la pierna que cede
        assert 0.85 < a["despl_ratio"] < 1.15


def _travers_verdad(r, n):
    """Ángulo grupa dentro simulado: rumbo del cuerpo frente al de la trayectoria (sin ruido)."""
    gt = r["gt"]
    f0, f1 = _w(r, n)
    E0 = LAT.ejes(gt["horse"], FPS)
    sel = np.zeros(len(gt["t"]), bool)
    sel[f0:f1] = True
    c = (6.0, SI.YT - SI.R_TRAVERS) if n == 14 else (34.0, SI.YT - SI.R_TRAVERS)
    d = np.linalg.norm(E0["center"] - c, axis=1)
    sel &= (np.abs(d - SI.R_TRAVERS) < 1.5) & (E0["speed"] > 0.8)
    s = 1 if n == 14 else -1
    return float(np.median(LAT._wrap_deg(np.degrees(gt["gt"]["yaw"][sel]) - E0["travel_deg"][sel])) * s)


def test_travers_angulo(ideal, demo):
    """Ángulo grupa-espaldas frente a la trayectoria: error < 3° frente al simulado (30° y 8°, con el retardo
    del generador)."""
    for r in (ideal, demo):
        for n, dentro, cx in ((14, "R", 6.0), (17, "L", 34.0)):
            f0, f1 = _w(r, n)
            m = LAT.travers(r["E"], f0, f1, (cx, SI.YT - SI.R_TRAVERS), SI.R_TRAVERS, dentro)
            v = _travers_verdad(r, n)
            assert m["grupa_dentro"] and abs(m["angulo_deg"] - v) < 3.0, (n, m, v)
            assert m["incurv_deg"] > 3            # cabeza hacia donde avanza


def test_paso_atras_cuenta_los_pasos(ideal, demo):
    """Pasos contados frente a los que da el generador (anteriores que levantan el casco ≥ 5 cm al retroceder):
    ±1 paso; el demo (2 pasos pedidos al generador) da menos que el ideal (4)."""
    m = {}
    for k, r in (("ideal", ideal), ("demo", demo)):
        f0, f1 = _w(r, 6)
        m[k] = LAT.paso_atras(r["H"], r["E"], FPS, f0, f1, r["contacts"])
        assert abs(m[k]["pasos"] - r["gt"]["gt"]["pasos_atras"]) <= 1, (k, m[k], r["gt"]["gt"]["pasos_atras"])
        assert m[k]["desvio_m"] < 0.15 and abs(m[k]["giro_deg"]) < 5, m[k]
    assert m["ideal"]["pasos"] > m["demo"]["pasos"]


def test_paso_atras_sin_retroceso_es_none():
    r = _ride({**SI.IDEAL_PROFILE, "pasos_atras": 0})
    f0, f1 = _w(r, 6)
    assert LAT.paso_atras(r["H"], r["E"], FPS, f0, f1, r["contacts"]) is None


def test_cambios_de_pie_tipo_y_sitio(ideal, demo):
    """En el aire en el ideal; simple (por trote) en el ej. 10 del demo. Instante a menos de 0,6 s del simulado."""
    gt = ideal["gt"]
    g = gt["gt"]["gait"]
    t_true = [gt["t"][k] for k in range(1, len(g)) if g[k] != g[k - 1] and str(g[k]).startswith("canter")
              and str(g[k - 1]).startswith("canter")]
    found = []
    for n in (10, 12, 15):
        f0, f1 = _w(ideal, n)
        ch = LAT.cambios_pie(ideal["runs"], FPS, f0, f1, strides=ideal["strides"])
        assert len(ch) == 1 and ch[0]["tipo"] == "aire", (n, ch)
        found.append(ch[0]["t"])
    assert np.max(np.abs(np.array(found) - np.array(t_true))) < 0.6, (found, t_true)
    f0, f1 = _w(demo, 10)
    ch = LAT.cambios_pie(demo["runs"], FPS, f0, f1, strides=demo["strides"])
    assert len(ch) == 1 and ch[0]["tipo"] == "simple" and "trot" in ch[0]["via"]


def test_galope_trocado(ideal):
    """BMCH y BFAK: galope a la mano contraria de la pista, pedido por la hoja."""
    for n, lead, rein in ((13, "canter_R", "L"), (16, "canter_L", "R")):
        f0, f1 = _w(ideal, n)
        m = LAT.galope_trocado(ideal["labels"], ideal["E"]["center"], f0, f1, lead)
        assert m["lead"] == lead and m["rein"] == rein and m["trocado"] and m["lead_ok"]


def test_circulos_decrecientes(ideal, demo):
    """Diámetros 20, 16 y 12 m (demo: 20, 19 y 12): error < 0,3 m por círculo."""
    for r, diam in ((ideal, (20, 16, 12)), (demo, (20, 19, 12))):
        f0, f1 = _w(r, 9)
        m = LAT.circulos_decrecientes(r["E"], f0, f1, TP["C"], SI.RADIOS_DECRECIENTES, "R")
        assert m["vueltas"] == 3
        assert np.max(np.abs(np.array([c["diameter_m"] for c in m["circulos"]]) - diam)) < 0.3, m


def test_incurvacion_en_circulo(ideal):
    """Con la incurvación del generador (~8° hacia dentro en un círculo de 10 m): clase "dentro"."""
    f0, _ = _w(ideal, 2)
    sel = np.zeros(len(ideal["H"]), bool)
    sel[f0:f0 + int(6 * FPS)] = True
    m = LAT.incurvacion(ideal["E"], sel)
    assert m["clase"] == "dentro" and m["giro"] == "L" and 5 < m["flex_dentro_deg"] < 11


def test_incurvacion_contraria():
    """Cabeza hacia fuera en el círculo: clase "contra"."""
    segs = SI.build_route(SI.IDEAL_PROFILE)
    for sg in segs:
        if sg.mov == 2 and len(sg.pts) > 20:
            sg.flex_deg = -8.0 if sg.pts[1][1] > 0 else 8.0     # al revés que la curva
    gt = simulate_ride(SI.IDEAL_PROFILE, fps=FPS, route=segs)
    E = LAT.ejes(gt["horse"], FPS)
    s2 = {s["mov"]: s for s in segment(E["center"], FPS, hoja("senior_iniciados").limites)}[2]
    sel = np.zeros(len(gt["t"]), bool)
    sel[s2["f0"] + int(1 * FPS):s2["f0"] + int(6 * FPS)] = True
    assert LAT.incurvacion(E, sel)["clase"] == "contra"


def test_tempo_frente_a_referencia(ideal):
    """Frecuencia del tranco del trote frente a la referencia del propio caballo (ej. 2 como referencia)."""
    f0, f1 = _w(ideal, 2)
    ref = LAT.tempo([s for s in ideal["strides"] if f0 <= s["f0"] < f1], "trot")
    f0, f1 = _w(ideal, 3)
    medio = LAT.tempo([s for s in ideal["strides"] if f0 <= s["f0"] < f1], "trot", ref_hz=ref["freq_hz"])
    assert ref["cv_pct"] < 6 and medio["ratio"] > 1.0       # el trote medio sube algo la frecuencia (v^0,35)
