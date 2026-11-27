"""Reglas (ola 4, ESPEC_AMATEUR §2): API de roca/reglas, R1-R7 y la hoja de seniors iniciados de punta a punta.

Cada test R* falla con el código anterior a la ola 4 (ver el docstring de cada uno).
"""
import re
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from roca.core.skeleton import hidx, ridx  # noqa: E402
from roca.data.synth import simulate_ride  # noqa: E402
from roca.metrics import events as EV  # noqa: E402
from roca.offline.analysis import analyze  # noqa: E402
from roca.offline.protocol import DEMO_PROFILE, IDEAL_PROFILE, build_route  # noqa: E402
from roca.offline.scoring import score  # noqa: E402
from roca.reglas import CATEGORIA_COMPAT, CATEGORIA_POR_DEFECTO, CATEGORIAS, HOJAS, hoja, hoja_de_categoria  # noqa: E402
from roca.reglas import penalizaciones as PEN  # noqa: E402
from roca.reglas import umbrales as U  # noqa: E402
from roca.reglas.hojas import senior_iniciados as SI  # noqa: E402

FPS = 50.0
ROOT = Path(__file__).resolve().parents[1]


def _run(profile=IDEAL_PROFILE, route=None, categoria=CATEGORIA_COMPAT, **kw):   # IDEAL_PROFILE: alevines
    gt = simulate_ride(profile, fps=FPS, route=route)
    an = analyze(gt["horse"], gt["rider"], FPS, categoria=categoria, **kw)
    return gt, an, score(an)


@pytest.fixture(scope="module")
def ideal_alevines():
    return _run()


# ============================================================================ API de roca/reglas
def test_categorias_y_riendas():
    """Art. 17: iniciados e intermedia a dos manos; domados a una mano (izquierda); alevines como iniciados."""
    assert CATEGORIA_POR_DEFECTO == "senior_iniciados"
    assert CATEGORIAS["senior_iniciados"].riendas == "dos_manos"
    assert CATEGORIAS["senior_intermedia"].riendas == "dos_manos" and CATEGORIAS["senior_intermedia"].una_mano_descalifica
    assert CATEGORIAS["senior_domados"].riendas == "una_mano_izquierda"
    assert CATEGORIAS["alevines"].riendas == "dos_manos"
    assert hoja_de_categoria().clave == "senior_iniciados"
    for c in CATEGORIAS.values():
        assert "Art. 17" in c.fuente


def test_hojas_maximos_y_coeficientes():
    """Los coeficientes digitalizados suman el máximo impreso en cada hoja (370, 270, 270, 220)."""
    for h in HOJAS.values():
        assert h.max_puntos == h.max_puntos_hoja, h.clave
    ini = hoja("senior_iniciados")
    assert len(ini.movimientos) == 19 and [c["key"] for c in ini.conjunto] == list("ABCDE")
    assert [m.n for m in ini.movimientos if m.coef == 2] == [4, 5, 9, 10, 11, 12, 14, 15, 17]
    assert ini.tiempo_limite_s == 450 and hoja("alevines").tiempo_limite_s == 270
    assert not hoja("senior_intermedia").tiene_ruta and not hoja("senior_domados").tiene_ruta


def test_umbrales_trazables():
    """Cada umbral tiene estado y fuente y aparece en docs/reglas/TRAZABILIDAD.md."""
    doc = (ROOT / "docs/reglas/TRAZABILIDAD.md").read_text()
    for k, u in U.UMBRALES.items():
        assert u["estado"] in (U.VERIFICADO, U.CRITERIO, U.PENDIENTE) and u["fuente"], k
        assert f"`{k}`" in doc, f"{k} no está en TRAZABILIDAD.md"


def test_contar_penalizaciones():
    """-5, -5 y la 3.ª descalifica (Art. 19, pág. 24 y 29)."""
    pens, dq = PEN.contar([{"t": 1.0}, {"t": 2.0}], "caricia")
    assert [p["pts"] for p in pens] == [5.0, 5.0] and dq is None
    pens, dq = PEN.contar([{"t": 1.0}, {"t": 2.0}, {"t": 3.0}], "error_recorrido")
    assert len(pens) == 2 and dq["t"] == 3.0 and dq["disqualifying"]


def test_diseno_libre_va_a_sesion_libre(ideal_alevines):
    """Intermedia y domados no tienen letras: analyze lanza el error que session.py convierte en sesión libre."""
    gt, _, _ = ideal_alevines
    with pytest.raises(RuntimeError, match="^Ejercicio"):
        analyze(gt["horse"], gt["rider"], FPS, categoria="senior_domados")


# ============================================================================ R1 mano derecha
def _hands_together(R, H, f0, dur_s, ahead_m=0.0):
    R = R.copy()
    f1 = f0 + int(dur_s * FPS)
    fwd = H[f0:f1, hidx("withers")] - H[f0:f1, hidx("croup")]
    fwd[:, 2] = 0
    fwd /= np.linalg.norm(fwd, axis=1, keepdims=True)
    R[f0:f1, ridx("R_hand")] = R[f0:f1, ridx("L_hand")] + ahead_m * fwd + np.array([0, 0, 0.02])
    return R


def test_R1_dos_manos_nunca_descalifica(ideal_alevines):
    """Antes: las manos juntas > 3 s descalificaban a cualquiera. Alevines e iniciados van a dos manos: nunca."""
    gt, _, _ = ideal_alevines
    R = _hands_together(gt["rider"], gt["horse"], int(40 * FPS), 4.5, ahead_m=0.06)
    an = analyze(gt["horse"], R, FPS, categoria=CATEGORIA_COMPAT)          # alevines (dos manos)
    sc = score(an)
    assert an["events"]["two_hands"] and not any(e["disqualifying"] for e in an["events"]["two_hands"])
    assert not sc["disqualified"]


def test_R1_una_mano_descalifica_mas_de_3s_o_delante(ideal_alevines):
    """A una mano (domados): > 3 s al acortar, o la derecha por delante de la izquierda, descalifica."""
    gt, _, _ = ideal_alevines
    H = gt["horse"]
    fwd = H[:, hidx("withers")] - H[:, hidx("croup")]
    fwd[:, 2] = 0
    fwd /= np.linalg.norm(fwd, axis=1, keepdims=True)
    largo = EV.detect_two_hands(_hands_together(gt["rider"], H, 2000, 3.6), FPS, fwd=fwd, una_mano=True)
    corto = EV.detect_two_hands(_hands_together(gt["rider"], H, 2000, 2.0), FPS, fwd=fwd, una_mano=True)
    delante = EV.detect_two_hands(_hands_together(gt["rider"], H, 2000, 1.0, ahead_m=0.06), FPS, fwd=fwd, una_mano=True)
    assert [e["motivo"] for e in largo if e["disqualifying"]] == ["mas_de_3s"]
    assert corto and not any(e["disqualifying"] for e in corto)
    assert [e["motivo"] for e in delante if e["disqualifying"]] == ["delante"]


# ============================================================================ R2 error de recorrido
def _route_circulos_al_reves(movs):
    """Ruta de alevines con los círculos de esos ejercicios a la mano contraria (reflejados en la línea central)."""
    segs = build_route(IDEAL_PROFILE)
    for sg in segs:
        if sg.tag in {f"circle{m}" for m in movs}:
            sg.pts = sg.pts * np.array([1.0, -1.0])
    return segs


def test_R2_error_de_recorrido_penaliza_y_el_tercero_descalifica():
    """Antes: círculo a la mano contraria = 3 puntos menos en la nota, sin penalización. Ahora -5, -5 y el 3.º
    descalifica (Art. 19, pág. 24; pág. 29). Los tres al revés son el 3, el 8 y el 11: con el 5 reflejado el círculo
    sale además a 5,7 m de su sitio y el giro alrededor del centro no es claro; desde V7 eso va a "revisar" sin restar
    (`test_reglas_verificacion.py::test_V7_figura_ambigua_va_a_revisar`)."""
    _, _, sc1 = _run(route=_route_circulos_al_reves([3]))
    pen = [p for p in sc1["penalties"] if p["kind"] == "error_recorrido"]
    assert len(pen) == 1 and pen[0]["pts"] == 5.0 and "mano contraria" in pen[0]["evidence"] and not sc1["disqualified"]
    _, _, sc3 = _run(route=_route_circulos_al_reves([3, 8, 11]))
    assert len([p for p in sc3["penalties"] if p["kind"] == "error_recorrido"]) == 2
    assert sc3["disqualified"] and any(d["kind"] == "error_recorrido" for d in sc3["disqualification_events"])


# ============================================================================ R3 tercera caricia
def test_R3_tercera_caricia_descalifica():
    """Antes: se contaban las dos primeras y la tercera se ignoraba. Ahora descalifica (Art. 19, pág. 24)."""
    prof = {**IDEAL_PROFILE, "caress": [(4, 0.3, 1.6), (7, 0.3, 1.6), (10, 0.25, 1.6)]}
    _, an, sc = _run(prof)
    assert len(an["events"]["caress"]) == 3
    assert len(sc["penalties"]) == 2 and sc["penalty_pts"] == 10.0
    assert sc["disqualified"] and sc["disqualification_events"][0]["kind"] == "caricia"


# ============================================================================ R4 caída = descalificación
def test_R4_caida_del_caballo_descalifica(ideal_alevines):
    """Caída del caballo: tocar el suelo con algo que no son los cascos (Art. 19, pág. 24). Antes no se detectaba."""
    gt, _, _ = ideal_alevines
    H = gt["horse"].copy()
    f = int(70 * FPS)
    H[f:f + int(2 * FPS), :, 2] *= 0.35          # el caballo en el suelo 2 s
    sc = score(analyze(H, gt["rider"], FPS, categoria=CATEGORIA_COMPAT))
    dq = [d for d in sc["disqualification_events"] if d["kind"] == "caida"]
    assert dq and "Caída del caballo" in dq[0]["reason"] and "descalificación" in dq[0]["rule"]
    assert not sc["eliminated"]


# ============================================================================ R5 firewall como criterio FEI
def test_R5_firewall_citado_como_criterio_fei():
    """Antes: "Error grave: nota máx. 5." como si fuera norma. Ahora "criterio de juicio FEI (Manual ..., p. 25)"."""
    _, _, sc = _run(DEMO_PROFILE)
    m8 = next(m for m in sc["movements"] if m["n"] == 8)
    ev = " ".join(d["evidence"] for d in m8["deductions"] if "Rompe el aire" in d["reason"])
    assert m8["note"] <= 5 and "criterio de juicio FEI" in ev and "p. 25" in ev


# ============================================================================ R6 descalificaciones en 3D
def test_R6_cuatro_cascos_fuera_de_la_pista(ideal_alevines):
    """Los 4 cascos fuera de la pista descalifican (Art. 19, pág. 23). Antes no se detectaba."""
    gt, an0, _ = ideal_alevines
    H = gt["horse"].copy()
    w = H[:, hidx("withers")]
    lado_e = np.where((w[:, 1] > 9.0) & (np.abs(w[:, 0] - 20) < 6))[0]     # lado largo E, lejos de las esquinas
    f = int(lado_e[len(lado_e) // 2])
    H[f:f + int(1.0 * FPS), :, 1] += 1.3         # 1 s con el caballo saltando la cerca del lado E
    sc = score(analyze(H, gt["rider"], FPS, categoria=CATEGORIA_COMPAT))
    assert any(d["kind"] == "fuera_pista" for d in sc["disqualification_events"])
    H2 = gt["horse"].copy()
    H2[f:f + int(1.0 * FPS), :, 1] += 0.55       # casi: 2 cascos fuera por < 15 cm -> nada o revisar, nunca descalifica
    sc2 = score(analyze(H2, gt["rider"], FPS, categoria=CATEGORIA_COMPAT))
    assert not any(d["kind"] == "fuera_pista" for d in sc2["disqualification_events"])
    assert not an0["events"]["out_of_arena"]


def test_R6_resistencia_mas_de_15s():
    """Más de 15 s sin avanzar dentro de la prueba descalifica (Art. 19, pág. 23); 4 s de parada, no."""
    _, an, sc = _run({**IDEAL_PROFILE, "halt6_s": 17.0})
    assert any(d["kind"] == "resistencia" for d in sc["disqualification_events"])


def test_R6_inicio_tras_la_campana(ideal_alevines):
    """Más de 1 minuto entre la campana y la entrada por A descalifica; sin hora de campana, no evaluable."""
    gt, an, sc = ideal_alevines
    t_a = an["segments"][0]["f0"] / FPS
    assert any("campana" in n["reason"] for n in sc["not_evaluable"])
    tarde = score(analyze(gt["horse"], gt["rider"], FPS, categoria=CATEGORIA_COMPAT, t_campana_s=t_a - 75))
    bien = score(analyze(gt["horse"], gt["rider"], FPS, categoria=CATEGORIA_COMPAT, t_campana_s=t_a - 20))
    assert any(d["kind"] == "inicio_tarde" for d in tarde["disqualification_events"]) and not bien["disqualified"]
    assert not sc["disqualified"] and not sc["review"]


# ============================================================================ R7 chasquidos (experimental)
def _audio(dur_s=20.0, sr=16000, clicks=(2.0, 5.5, 9.1, 14.3), seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 0.01, int(dur_s * sr))
    t = np.arange(len(x)) / sr
    for k in np.arange(0.3, dur_s, 0.37):               # pisadas: golpes graves de 40 ms
        i = int(k * sr)
        n = int(0.04 * sr)
        x[i:i + n] += 0.3 * np.sin(2 * np.pi * 120 * t[:n]) * np.exp(-t[:n] / 0.015)
    for c in clicks:                                    # chasquidos: 4 ms de banda ancha aguda
        i = int(c * sr)
        n = int(0.004 * sr)
        x[i:i + n] += 0.25 * rng.normal(0, 1, n) * np.hanning(n)
    for k in (7.0, 12.0):                               # voz: 0,4 s de tono medio, no es un chasquido
        i = int(k * sr)
        n = int(0.4 * sr)
        x[i:i + n] += 0.1 * np.sin(2 * np.pi * 220 * t[:n]) * np.sin(np.pi * np.arange(n) / n)
    return x, sr


def test_R7_detector_de_chasquidos_sintetico():
    from roca.metrics.audio import EXPERIMENTAL, detect_clicks
    clicks = (2.0, 5.5, 9.1, 14.3, 17.7)
    x, sr = _audio(clicks=clicks)
    det = [c["t"] for c in detect_clicks(x, sr)]
    tp = sum(any(abs(d - c) < 0.03 for d in det) for c in clicks)
    assert EXPERIMENTAL and tp == len(clicks) and len(det) == len(clicks), det


def test_R7_chasquidos_van_a_revisar_sin_restar(ideal_alevines):
    """Antes: "no evaluable" siempre. Ahora, con audio, cada chasquido va a "revisar" (-2 si se confirma)."""
    gt, an0, _ = ideal_alevines
    t_a = an0["segments"][0]["f0"] / FPS
    x, sr = _audio(dur_s=40.0, clicks=(10.0, 25.0))
    sc = score(analyze(gt["horse"], gt["rider"], FPS, categoria=CATEGORIA_COMPAT, audio=(x, sr, t_a)))
    rv = [r for r in sc["review"] if "chasquido" in r["reason"]]
    assert len(rv) == 2 and sc["penalty_pts"] == 0 and "-2" in rv[0]["evidence"]


# ============================================================================ hoja de seniors iniciados
@pytest.fixture(scope="module")
def iniciados():
    out = {}
    for k, prof in (("ideal", SI.IDEAL_PROFILE), ("demo", SI.DEMO_PROFILE)):
        gt = simulate_ride(prof, fps=FPS, hoja="senior_iniciados")
        an = analyze(gt["horse"], gt["rider"], FPS, categoria="senior_iniciados")
        out[k] = (gt, an, score(an))
    return out


def test_iniciados_segmenta_y_cabe_en_el_tiempo(iniciados):
    gt, an, _ = iniciados["ideal"]
    lab = np.zeros(len(gt["t"]), int)
    for s in an["segments"]:
        lab[s["f0"]:s["f1"]] = s["mov"]
    f0 = an["segments"][0]["f0"]
    assert [s["mov"] for s in an["segments"]] == list(range(1, 20))
    assert np.mean(lab[f0:] == gt["gt"]["mov"][f0:]) > 0.97
    assert an["duracion_prueba_s"] < an["tiempo_limite_s"] == 450


def test_iniciados_ideal_sin_deducciones(iniciados):
    _, an, sc = iniciados["ideal"]
    assert an["categoria"] == "senior_iniciados" and an["riendas"] == "dos_manos"
    assert all(m["note"] == U.BASE for m in sc["movements"]), [(m["n"], m["deductions"]) for m in sc["movements"] if m["deductions"]]
    assert not sc["penalties"] and not sc["disqualified"] and not sc["review"]
    assert sc["max"] == 360 and sc["max_hoja"] == 370
    assert any("Presentación" in n["reason"] for n in sc["not_evaluable"])


def test_iniciados_demo_detecta_los_errores_de_los_controles_nuevos(iniciados):
    _, _, sc = iniciados["demo"]
    by = {m["n"]: m for m in sc["movements"]}
    rs = lambda n: " ".join(d["reason"] for d in by[n]["deductions"])  # noqa: E731
    assert "no va paralelo" in rs(4)
    assert "Paso atrás:" in rs(6)                        # 2 pasos de los 4 pedidos
    assert "decrecientes" in rs(9) and "decrecientes" not in rs(11)
    assert "poca lateralización" in rs(14) and "poca lateralización" in rs(17)
    # el primer cambio (ej. 10) es simple; el 12 y el 15, en el aire: nota 2 (hoja de iniciados, pág. 65)
    assert by[10]["note"] == 9.0 and by[12]["note"] == 2.0 and by[15]["note"] == 2.0
    # el trocado pedido (13 y 16) no es "galope a mano contraria"
    assert by[13]["note"] == 9.0 and by[16]["note"] == 9.0


def test_iniciados_trocado_pedido_no_es_error(iniciados):
    _, an, _ = iniciados["ideal"]
    tro = [c for m in an["movements"] for c in m["checks"] if c["type"] == "trocado"]
    assert len(tro) == 2 and all(c["trocado"] and c["lead_ok"] for c in tro)
    assert not any(m.get("gait_faults") for m in an["movements"] if m["n"] in (12, 13, 15, 16))


# ============================================================================ trazabilidad de R1-R7 en el documento
def test_trazabilidad_tiene_r1_a_r7():
    doc = (ROOT / "docs/reglas/TRAZABILIDAD.md").read_text()
    for k in range(1, 8):
        assert re.search(rf"\|\s*R{k}\s*\|", doc), f"R{k}"
