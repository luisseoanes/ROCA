"""Aceptación de roca/live/metrics.py, catalog.py y coach.py (agente roca-avisos). ESPEC §3 y §4.4."""
import numpy as np
import pytest

from roca.live.contracts import (PRIORITY_GAIT, PRIORITY_POSTURE, PRIORITY_SAFETY, SRC_SINGLE, Cue)
from tests.live.conftest import find_stable_segment, gt_state, inject_lean

coach_mod = pytest.importorskip("roca.live.coach", reason="roca/live/coach.py aún no existe (roca-avisos)")
catalog_mod = pytest.importorskip("roca.live.catalog", reason="roca/live/catalog.py aún no existe (roca-avisos)")
metrics_mod = pytest.importorskip("roca.live.metrics", reason="roca/live/metrics.py aún no existe (roca-avisos)")

# El mundo sintético de conftest es la reprise de ALEVINES (protocol.build_route), con el jinete a dos manos (Art. 17,
# 6: alevines con las normas de iniciados; verificación V4). Desde la ola 4 el Coach sigue por defecto la hoja de
# seniors iniciados: estos tests le piden lo que corresponde a su mundo, la hoja de alevines con sus riendas (a dos
# manos, las de la categoría) y sin los avisos anticipados (aquí se miden las correcciones; los anticipados tienen su
# test en test_coach_hoja.py).
ALEVINES = {"categoria": "alevines", "anticipar": False}


def _stream(w, f0, f1, X=None, noise=0.02, mutate=None):
    coach = coach_mod.Coach(w["fps"], **ALEVINES)
    cues = []
    rng = np.random.default_rng(0)
    for f in range(f0, f1):
        st = gt_state(w, f, noise, rng, X)
        if mutate:
            mutate(st, f)
        cues += coach.update(st)
    return coach, cues


def test_catalogo():
    cat = catalog_mod.CATALOG
    assert len(cat) >= 15
    for key, c in cat.items():
        assert set(("text", "priority", "category", "cooldown_s", "why")) <= set(c), key
        assert 1 <= len(c["text"].split()) <= 6, f"'{c['text']}' debe tener ≤ 6 palabras"
        assert c["category"] in ("seguridad", "aire", "figura", "jinete", "caballo")
    cats = {c["category"] for c in cat.values()}
    assert {"aire", "figura", "jinete", "caballo"} <= cats


def test_metricas_ventana(demo_world):
    w = demo_world
    m = metrics_mod.LiveMetrics(w["fps"])
    f0, f1 = find_stable_segment(w, "trot", 8.0)
    out = None
    for f in range(f0, f0 + int(4 * w["fps"])):
        out = m.update(gt_state(w, f))
    for k in ("rider_lean_deg", "speed_ms", "gait"):
        assert k in out, f"falta la métrica {k}"
    assert out["gait"] == "trot", f"aire estimado {out['gait']} (verdad: trot)"
    lean_gt = w["gt"]["gt"]["lean"][f0 + int(3 * w["fps"]):f0 + int(4 * w["fps"])].mean()
    assert abs(out["rider_lean_deg"] - lean_gt) < 4.0


def test_metricas_no_fiables_son_none(demo_world):
    w = demo_world
    m = metrics_mod.LiveMetrics(w["fps"])
    f0, _ = find_stable_segment(w, "trot", 8.0)
    out = None
    for f in range(f0, f0 + int(3 * w["fps"])):
        st = gt_state(w, f)
        st.source[:] = SRC_SINGLE          # todo de una sola cámara: la postura no es fiable
        out = m.update(st)
    assert out["rider_lean_deg"] is None


def test_sin_avisos_falsos_en_recorrido_ideal(ideal_world):
    w = ideal_world
    F = w["X"].shape[0]
    coach, cues = _stream(w, 0, F)
    minutes = F / w["fps"] / 60
    print(f"recorrido ideal: {len(cues)} avisos en {minutes:.1f} min: {[c.key for c in cues]}")
    assert len(cues) / minutes <= 1.0, f"{len(cues) / minutes:.2f} avisos falsos por minuto > 1 (ESPEC §3)"


def test_detecta_tronco_atras(ideal_world):
    w = ideal_world
    f0, f1 = find_stable_segment(w, "trot", 10.0)
    on = f0 + int(4 * w["fps"])
    X = inject_lean(w, on, on + int(3 * w["fps"]), -15.0)
    coach, cues = _stream(w, f0, on + int(4 * w["fps"]), X=X)
    hit = [c for c in cues if c.category == "jinete" and c.t >= on / w["fps"]]
    assert hit, f"no avisó del tronco 15° atrás (avisos: {[(c.t, c.key) for c in cues]})"
    delay = hit[0].t - on / w["fps"]
    print(f"aviso '{hit[0].text}' a los {delay:.2f} s")
    assert delay <= 2.5, f"aviso a los {delay:.2f} s > 2,5 s"
    assert isinstance(hit[0], Cue) and hit[0].priority == PRIORITY_POSTURE
    assert hit[0].evidence, "el aviso debe llevar la evidencia medida"


def test_avisos_con_errores_reales_del_demo(demo_world):
    """El perfil DEMO tiene tronco adelantado en el galope (13°), talón poco abajo y rotura del galope."""
    w = demo_world
    F = w["X"].shape[0]
    coach, cues = _stream(w, 0, F)
    keys = [c.key for c in cues]
    cats = {c.category for c in cues}
    print(f"demo: {len(cues)} avisos: {keys}")
    assert "jinete" in cats
    ts = np.array([c.t for c in cues])
    seg = [c for c in cues if c.priority not in (PRIORITY_SAFETY, PRIORITY_GAIT)]
    gaps = np.diff([c.t for c in seg])
    assert (gaps >= 4.0 - 1e-6).all(), "separación mínima entre avisos ≥ 4 s (salvo seguridad y aire)"
    allg = np.diff([c.t for c in cues])
    assert (allg >= 1.5 - 1e-6).all(), "ni siquiera los de aire o seguridad a menos de 1,5 s del anterior"
    # la ruptura del galope del ejercicio 8 se avisa antes de que el caballo retome el galope
    assert any(c.priority == PRIORITY_GAIT and 155.2 <= c.t <= 158.1 for c in cues), \
        f"no avisó de la ruptura del galope (155,2–158,1 s): {[(round(c.t, 1), c.key) for c in cues]}"
    for k in set(keys):
        tk = ts[[x == k for x in keys]]
        cd = catalog_mod.CATALOG[k]["cooldown_s"]
        assert (np.diff(tk) >= cd - 1e-6).all(), f"'{k}' repetido antes de su cooldown"
    assert len(coach.log) > len(cues), "el registro debe incluir también los candidatos descartados"


def test_no_avisa_sin_datos(demo_world):
    w = demo_world
    coach = coach_mod.Coach(w["fps"], **ALEVINES)
    from roca.live.contracts import empty_state
    out = []
    for f in range(300):
        out += coach.update(empty_state(t=f / w["fps"]))
    assert out == []


def test_no_avisa_de_aire_con_datos_caducados(demo_world):
    """Verificación F1 (corregido en el ciclo 2: la versión anterior empezaba con un Coach nuevo a mitad de la reprise
    y pasaba también con el código antiguo). Se recorre el demo desde el principio, para que el Coach sepa en qué
    ejercicio va, y se cortan los datos A MITAD de la ruptura del galope del ejercicio 8 (155,2–158,1 s). Sin datos
    no puede salir ningún aviso de aire ni de figura con el aire o el ejercicio que tenía antes del corte."""
    w = demo_world
    from roca.live.contracts import empty_state
    coach = coach_mod.Coach(w["fps"], **ALEVINES)
    rng = np.random.default_rng(0)
    f_cut = int(156.0 * w["fps"])
    for f in range(0, f_cut):
        coach.update(gt_state(w, f, 0.02, rng))
    late = []
    for k in range(int(30 * w["fps"])):
        late += coach.update(empty_state(t=(f_cut + k) / w["fps"]))
    assert late == [], f"avisó sin datos: {[(round(c.t, 1), c.key) for c in late]}"


def test_entrenamiento_libre_sin_reprise(demo_world):
    """Verificación F1: con reprise=False (clase libre) no hay avisos que dependan del ejercicio de la hoja."""
    w = demo_world
    coach = coach_mod.Coach(w["fps"], reprise=False)
    rng = np.random.default_rng(0)
    cues = []
    for f in range(0, w["X"].shape[0]):
        cues += coach.update(gt_state(w, f, 0.02, rng))
    keys = {c.key for c in cues}
    assert not keys & {"circulo_grande", "circulo_pequeno", "linea_recta", "alarga_galope", "prepara_transicion",
                       "prepara_parada"}, f"avisos de figura sin reprise: {keys}"
    assert "talon_abajo" in keys or "tronco_adelante" in keys, "la postura se sigue avisando sin reprise"
