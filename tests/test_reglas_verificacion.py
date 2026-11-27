"""Arreglos de roca-reglas tras la verificación de la ola 4 (docs/fabrica/VERIFICACION.md §5): V4, V6, V7 y V2.

* V4: el sintético de alevines monta a dos manos (Art. 17, 6), sin cambiar nada más de su salida.
* V6: `analyze` sin categoría usa senior iniciados, no alevines.
* V7: un error de recorrido solo resta -5 (y el 3.º solo descalifica) con evidencia sólida; si no, "revisar".
* V2: `roca.reglas.tiene_hoja(categoria)`.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from roca.core.skeleton import RIDER_KP  # noqa: E402
from roca.data.synth import simulate_ride  # noqa: E402
from roca.offline.analysis import analyze  # noqa: E402
from roca.offline.protocol import IDEAL_PROFILE, build_route  # noqa: E402
from roca.offline.scoring import score, score_movement  # noqa: E402
from roca.reglas import CATEGORIA_COMPAT, CATEGORIAS, hoja, tiene_hoja  # noqa: E402
from roca.reglas import umbrales as U  # noqa: E402

FPS = 50.0


# ============================================================================ V4 alevines a dos manos
def test_V4_sintetico_de_alevines_a_dos_manos():
    """Antes: la derecha en la cadera, a 0,41 m de la izquierda y 13 cm más baja (a una mano). Ahora las dos sobre la
    cruz (Art. 17, 6: alevines con las normas de iniciados, a dos manos), y el resto de la salida idéntico."""
    assert IDEAL_PROFILE["dos_manos"]
    a = simulate_ride({**IDEAL_PROFILE, "dos_manos": False}, fps=FPS)
    b = simulate_ride(IDEAL_PROFILE, fps=FPS)
    assert np.array_equal(a["horse"], b["horse"])
    cambian = {RIDER_KP[j] for j in range(len(RIDER_KP)) if not np.array_equal(a["rider"][:, j], b["rider"][:, j])}
    assert cambian == {"L_hand", "R_hand", "L_elbow", "R_elbow"}, cambian
    L, R = b["rider"][:, RIDER_KP.index("L_hand")], b["rider"][:, RIDER_KP.index("R_hand")]
    assert np.median(np.linalg.norm(L - R, axis=1)) < 0.25 and np.median(np.abs(L[:, 2] - R[:, 2])) < 0.04


def test_V4_coach_sin_avisos_de_manos_en_el_ideal_de_alevines():
    """El Coach de alevines con las riendas por defecto (no "desconocidas") no da avisos de manos en el ideal."""
    coach_mod = pytest.importorskip("roca.live.coach")
    from tests.live.conftest import gt_state
    fps = 25.0
    gt = simulate_ride(IDEAL_PROFILE, fps=fps, seed=7)
    w = {"gt": gt, "X": np.concatenate([gt["horse"], gt["rider"]], axis=1), "fps": fps}
    coach = coach_mod.Coach(fps, categoria="alevines", anticipar=False)
    rng = np.random.default_rng(0)
    cues = []
    for f in range(w["X"].shape[0]):
        cues += coach.update(gt_state(w, f, 0.02, rng))
    manos = [c.key for c in cues if "mano" in c.key or "derecha" in c.key]
    assert not manos, manos


# ============================================================================ V6 y V2 categorías
def test_V6_analyze_sin_categoria_usa_iniciados():
    from roca.reglas.hojas import senior_iniciados as SI
    gt = simulate_ride(SI.IDEAL_PROFILE, fps=FPS, hoja="senior_iniciados")
    an = analyze(gt["horse"], gt["rider"], FPS)
    assert an["categoria"] == "senior_iniciados" and an["hoja"] == "senior_iniciados"


def test_V2_tiene_hoja():
    assert tiene_hoja() and tiene_hoja("senior_iniciados") and tiene_hoja("alevines")
    assert tiene_hoja("senior_intermedia") and tiene_hoja("senior_domados")      # diseño libre: hoja sin letras
    for c in ("infantiles", "juveniles", "jovenes_jinetes", "potros_4"):
        assert not tiene_hoja(c), c
    assert {c for c in CATEGORIAS if tiene_hoja(c)} == {c for c, k in CATEGORIAS.items() if k.digitalizada}
    with pytest.raises(KeyError):
        tiene_hoja("no_existe")


# ============================================================================ V7 evidencia de los errores de recorrido
def _route_al_reves(movs):
    segs = build_route(IDEAL_PROFILE)
    for sg in segs:
        if sg.tag in {f"circle{m}" for m in movs}:
            sg.pts = sg.pts * np.array([1.0, -1.0])
    return segs


@pytest.fixture(scope="module")
def al_reves_3_8_11():
    gt = simulate_ride(IDEAL_PROFILE, fps=FPS, route=_route_al_reves([3, 8, 11]))
    an = analyze(gt["horse"], gt["rider"], FPS, categoria=CATEGORIA_COMPAT)
    return gt, an


def _ventana(an, n):
    sg = next(s for s in an["segments"] if s["mov"] == n)
    return sg["f0"], sg["f1"]


def _con_huecos(H, f0, f1, cada_s, hueco_s):
    """Quita el caballo `hueco_s` de cada `cada_s` en [f0, f1): baja la cobertura sin huecos largos."""
    H = H.copy()
    for a in range(f0, f1, int(cada_s * FPS)):
        H[a:min(a + int(hueco_s * FPS), f1)] = np.nan
    return H


def _errores(sc):
    return [p for p in sc["penalties"] if p["kind"] == "error_recorrido"]


def _revisar(sc, n):
    return [r for r in sc["review"] if r["reason"].startswith(f"Posible error de recorrido en el ejercicio {n}")]


def test_V7_evidencia_solida_resta_y_el_tercero_descalifica(al_reves_3_8_11):
    """3D completo (cobertura 100 %, sin huecos) y vueltas enteras al revés: -5, -5 y el 3.º descalifica."""
    _, an = al_reves_3_8_11
    for n in (3, 8, 11):
        ev = an["movements"][n - 1]["evidencia_3d"]
        assert ev["cobertura"] >= U.RECORRIDO_COBERTURA_MIN and ev["hueco_max_s"] <= U.RECORRIDO_HUECO_MAX_S, ev
    sc = score(an)
    assert len(_errores(sc)) == 2 and sc["disqualified"]
    assert any(d["kind"] == "error_recorrido" for d in sc["disqualification_events"])
    assert not any(r["reason"].startswith("Posible error de recorrido") for r in sc["review"])


def test_V7_cobertura_baja_va_a_revisar_sin_restar(al_reves_3_8_11):
    """El ejercicio 3 con el caballo triangulado solo el 60 % (huecos de 0,4 s): no resta ni cuenta para el 3.º;
    los otros dos, sólidos, restan -5 y -5 y no hay descalificación."""
    gt, an0 = al_reves_3_8_11
    f0, f1 = _ventana(an0, 3)
    H = _con_huecos(gt["horse"], f0, f1, 1.0, 0.4)
    an = analyze(H, gt["rider"], FPS, categoria=CATEGORIA_COMPAT)
    assert an["movements"][2]["evidencia_3d"]["cobertura"] < U.RECORRIDO_COBERTURA_MIN
    sc = score(an)
    assert len(_errores(sc)) == 2 and sc["penalty_pts"] == 10.0 and not sc["disqualified"]
    rv = _revisar(sc, 3)
    assert len(rv) == 1 and "triangulado" in rv[0]["evidence"] and "-5" in rv[0]["evidence"], sc["review"]


def test_V7_hueco_largo_va_a_revisar(al_reves_3_8_11):
    """El ejercicio 8 con un hueco de 2 s (cobertura aún > 80 %): trayectoria incompleta, a revisar."""
    gt, an0 = al_reves_3_8_11
    f0, f1 = _ventana(an0, 8)
    H = gt["horse"].copy()
    m = (f0 + f1) // 2
    H[m:m + int(2.0 * FPS)] = np.nan
    an = analyze(H, gt["rider"], FPS, categoria=CATEGORIA_COMPAT)
    ev = an["movements"][7]["evidencia_3d"]
    assert ev["cobertura"] >= U.RECORRIDO_COBERTURA_MIN and ev["hueco_max_s"] > U.RECORRIDO_HUECO_MAX_S, ev
    sc = score(an)
    assert not sc["disqualified"] and len(_errores(sc)) == 2
    assert _revisar(sc, 8) and "incompleta" in _revisar(sc, 8)[0]["evidence"]


def test_V7_tres_errores_dudosos_no_descalifican(al_reves_3_8_11):
    """Con el 3D pobre en los tres ejercicios, nada se resta ni descalifica: tres casos a revisar."""
    gt, an0 = al_reves_3_8_11
    H = gt["horse"]
    for n in (3, 8, 11):
        H = _con_huecos(H, *_ventana(an0, n), 1.0, 0.4)
    sc = score(analyze(H, gt["rider"], FPS, categoria=CATEGORIA_COMPAT))
    assert not _errores(sc) and not sc["disqualified"]
    assert all(_revisar(sc, n) for n in (3, 8, 11)), sc["review"]


def test_V7_figura_ambigua_va_a_revisar():
    """El círculo 5 reflejado sale al revés y a 5,7 m de su sitio, pero sin margen claro en ninguna de las dos
    medidas (176° alrededor del centro teórico; 5,7 m < 6 m): va a "revisar" y no completa el 3.er error."""
    gt = simulate_ride(IDEAL_PROFILE, fps=FPS, route=_route_al_reves([3, 5, 11]))
    sc = score(analyze(gt["horse"], gt["rider"], FPS, categoria=CATEGORIA_COMPAT))
    assert len(_errores(sc)) == 2 and not sc["disqualified"]
    assert {r["reason"].split(": ")[1] for r in _revisar(sc, 5)} == {"círculo a la mano contraria", "figura en otro sitio"}


# ---------------------------------------------------------------------------- margen sobre el umbral (unitario)
_SOLIDO = {"cobertura": 1.0, "hueco_max_s": 0.0}


def _res(check, ev=_SOLIDO):
    r = {"checks": [check], "regularity": {}, "t0": 10.0, "t1": 30.0}
    if ev is not None:
        r["evidencia_3d"] = ev
    return r


def _mv3():
    return next(m for m in hoja("alevines").movimientos if m.n == 3)


@pytest.mark.parametrize("giro, solido", [(120.0, True), (180.0, True), (250.0, False)])
def test_V7_figura_no_realizada_pide_margen(giro, solido):
    """Giro < 270° es figura no realizada; solo resta si falta un cuarto de vuelta más (≤ 180°)."""
    out = score_movement(_mv3(), _res({"type": "circle", "missing": True, "giro_deg": giro}))
    (e,) = out["errores_recorrido"]
    assert e["solido"] is solido and (solido or "cerca del umbral" in " ".join(e["dudas"]))


@pytest.mark.parametrize("offset, solido", [(5.0, False), (7.0, True)])
def test_V7_figura_en_otro_sitio_pide_margen(offset, solido):
    c = {"type": "circle", "direction_ok": True, "closed": True, "center_offset_m": offset, "diam_err_pct": 0.0,
         "diameter_m": 10.0, "expected_m": 10.0, "roundness_rms_m": 0.1}
    (e,) = score_movement(_mv3(), _res(c))["errores_recorrido"]
    assert e["solido"] is solido


@pytest.mark.parametrize("giro, solido", [(-90.0, False), (-200.0, True), (None, False)])
def test_V7_mano_contraria_pide_media_vuelta(giro, solido):
    """Al revés solo resta si gira al menos media vuelta en el sentido contrario desde la letra."""
    c = {"type": "circle", "direction_ok": False, "closed": False, "turned_deg": giro, "center_offset_m": 0.5,
         "diam_err_pct": 0.0, "diameter_m": 10.0, "expected_m": 10.0, "roundness_rms_m": 0.1}
    (e,) = score_movement(_mv3(), _res(c))["errores_recorrido"]
    assert e["solido"] is solido


def test_V7_circulos_decrecientes_pide_margen():
    mv = next(m for m in hoja("senior_iniciados").movimientos if m.n == 9)
    base = {"type": "circulos_decrecientes", "esperadas": 3, "circulos": [], "decrementos_m": []}
    (casi,) = score_movement(mv, _res({**base, "vueltas": 2, "giro_total_deg": 1040.0}))["errores_recorrido"]
    (claro,) = score_movement(mv, _res({**base, "vueltas": 2, "giro_total_deg": 720.0}))["errores_recorrido"]
    assert not casi["solido"] and claro["solido"]


def test_V7_analisis_antiguo_sin_evidencia_no_resta():
    """Un análisis guardado antes de V7 no trae `evidencia_3d`: sus errores de recorrido van a revisar."""
    (e,) = score_movement(_mv3(), _res({"type": "circle", "missing": True, "giro_deg": 90.0}, ev=None))["errores_recorrido"]
    assert not e["solido"]
