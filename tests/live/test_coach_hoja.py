"""Avisos que dependen de la hoja (ESPEC_AMATEUR §3, segunda pasada): seniors iniciados, la categoría por defecto.

Mundos sintéticos de `tests/live/mundo_hoja.py` (`synth.simulate_ride(hoja="senior_iniciados")`): el ideal, el demo
(cesión con la grupa atrasada, travers casi sin lateralizar, 2 pasos atrás de 4, círculos decrecientes 10-9,5-6 m) y
rutas con un error inyectado (cambio que no sale, transición tarde, esquina cortada, círculo mal medido). Cada error en
3 semillas: se exige que se avise en todas (≥ 90 %), en ≤ 2,5 s desde que el error se puede juzgar.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pytest

from roca.live.contracts import PRIORITY_SAFETY
from roca.reglas.hojas import TP
from tests.live import mundo_hoja as MH
from tests.live.conftest import gt_state

coach_mod = pytest.importorskip("roca.live.coach")
FPS = MH.FPS
SEEDS = (7, 8, 9)
RUTAS = {"sin_cambio": MH.ruta_sin_cambio_12, "tarde": MH.ruta_transicion_tarde_7,
         "esquina": MH.ruta_esquina_cortada_3, "torcido": MH.ruta_paso_atras_torcido,
         "radios": lambda: MH.ruta_circulos((10.0, 9.0, 6.0))}


def _world(name, seed):
    if name in ("ideal", "demo"):
        return MH.mundo(name, seed=seed)
    return MH.mundo_ruta(RUTAS[name](), seed=seed)


@lru_cache(maxsize=32)
def ride(name: str, seed: int = 7, mutate: str | None = None):
    """(mundo, avisos, coach) de un recorrido completo con el Coach por defecto (iniciados, modo reprise)."""
    w = _world(name, seed)
    X = w["X"]
    if mutate == "prioridad":
        X = _inject_prioridad(w)
    coach = coach_mod.Coach(FPS)
    rng = np.random.default_rng(seed)
    cues = []
    for f in range(len(X)):
        cues += coach.update(gt_state(w, f, 0.02, rng, X))
    return w, tuple(cues), coach


def corrections(cues):
    return [c for c in cues if c.evidence.get("tipo") not in ("anticipado", "refuerzo")]


def _t(mask):
    i = np.where(mask)[0]
    return i[0] / FPS, i[-1] / FPS


def _pass(w, movs, letter):
    xy = w["X"][:, 4, :2]          # cruz
    i = np.where(np.isin(w["gt"]["gt"]["mov"], movs))[0]
    return i[np.argmin(np.hypot(*(xy[i] - np.asarray(TP[letter])).T))] / FPS


# ----------------------------------------------------------------------------- modo por defecto
def test_modo_por_defecto_segun_la_hoja():
    c = coach_mod.Coach(FPS)
    assert c.categoria.clave == "senior_iniciados" and c.modo == "reprise" and c.anticipar
    assert c.metrics.tracker is not None and c.metrics.tracker.hoja.clave == "senior_iniciados"
    assert c.riendas == "dos_manos"
    d = coach_mod.Coach(FPS, categoria="senior_domados")
    assert d.modo == "libre" and d.metrics.tracker is None and d.riendas == "una_mano"
    i = coach_mod.Coach(FPS, categoria="senior_intermedia", modo="reprise")
    assert i.modo == "libre" and i.modo_aviso
    assert coach_mod.Coach(FPS, reprise=False).modo == "libre"


# ----------------------------------------------------------------------------- ideal: sin falsos, trocado, anticipados
def test_ideal_iniciados_sin_correcciones():
    for seed in SEEDS:
        w, cues, coach = ride("ideal", seed)
        bad = [(round(c.t, 1), c.key) for c in corrections(cues)]
        print(f"ideal semilla {seed}: {bad}")
        assert bad == [], f"avisos falsos en el ideal de iniciados (semilla {seed}): {bad}"


def test_trocado_pedido_sin_aviso():
    """Ej. 13 y 16 de iniciados: galope trocado pedido por la hoja. El Coach mide la mano (es la contraria a la de la
    pista) y no avisa."""
    w, cues, coach = ride("ideal")
    assert not [c for c in cues if c.key == "galope_mano"]
    states = [e for e in coach.log if e["key"] == "galope_mano"]
    assert not [e for e in states if e["motivo"] == "persistencia" and e["valor"] == 1.0], states[:5]
    # la mano sí se midió en el trocado: el contexto de la regla lo dice
    assert coach._lead_ctx and coach._lead_ctx["mano"] in ("canter_L", "canter_R")


def test_anticipados_en_la_letra():
    w, cues, coach = ride("ideal")
    ant = [c for c in cues if c.evidence.get("tipo") == "anticipado"]
    got = {(c.key, c.evidence["letra"]) for c in ant}
    print("anticipados:", [(round(c.t, 1), c.text) for c in ant])
    want = {("prepara_parada", "D"), ("prepara_transicion", "A"), ("prepara_cambio", "B"),
            ("prepara_transicion", "K"), ("prepara_parada", "X")}
    assert want <= got, f"faltan anticipados: {want - got}"
    assert len([c for c in ant if c.key == "prepara_cambio"]) == 2, "los dos cambios en B (ej. 12 y 15)"
    for c in ant:
        assert 6.0 <= c.evidence["valor"] <= 9.0, c.evidence
        assert c.text.startswith("Prepara") and "{" not in c.text, c.text
    assert any(c.text == "Prepara: en K, trote" for c in ant)
    # con anticipar=False no hay ninguno
    off = coach_mod.Coach(FPS, anticipar=False)
    rng = np.random.default_rng(0)
    n = 0
    for f in range(int(140 * FPS)):
        n += sum(1 for c in off.update(gt_state(w, f, 0.02, rng)) if c.evidence.get("tipo") == "anticipado")
    assert n == 0


def test_ideal_iniciados_por_la_fusion():
    from roca.live.fusion import Fusion
    w = MH.mundo("ideal", detections=True)
    fu = Fusion(w["rig"], w["dists"], FPS)
    coach = coach_mod.Coach(FPS)
    cues = []
    for f in range(len(w["X"])):
        cues += coach.update(fu.update(MH.detections_at(w, f)))
    bad = [(round(c.t, 1), c.key) for c in corrections(cues)]
    print("ideal por la Fusion:", bad, "anticipados:", len(cues) - len(bad))
    assert bad == []


# ----------------------------------------------------------------------------- un test por aviso nuevo
def _hit(cues, key, t0, t1):
    return [c for c in cues if c.key == key and t0 <= c.t <= t1]


def _check(key, name, t_judge, window_s, max_delay=2.5):
    """En las 3 semillas: aviso `key` entre t_judge y t_judge + window_s, a ≤ max_delay de t_judge."""
    delays = []
    for seed in SEEDS:
        w, cues, _ = ride(name, seed)
        t0 = t_judge(w)
        h = _hit(cues, key, t0 - 0.5, t0 + window_s)
        delays.append(None if not h else round(h[0].t - t0, 2))
    print(f"{key} ({name}): retardos {delays}")
    assert all(d is not None for d in delays), f"'{key}' no avisado en todas las semillas: {delays}"
    assert max(delays) <= max_delay, f"'{key}' tarda {max(delays)} s > {max_delay} s"
    return delays


def test_cesion_mal_angulada():
    _check("cesion_paralela", "demo", lambda w: _t((w["gt"]["gt"]["tag"] == "cesion"))[0], 10.0)


def test_travers_sin_grupa_dentro():
    for mov in (14, 17):
        _check("travers_grupa", "demo",
               lambda w, mov=mov: _t((w["gt"]["gt"]["tag"] == "travers") & (w["gt"]["gt"]["mov"] == mov))[0], 3.0)


def test_paso_atras_corto():
    _check("paso_atras_corto", "demo", lambda w: _t(w["gt"]["gt"]["gait"] == "rein_back")[1], 4.0)


def test_paso_atras_torcido():
    _check("paso_atras_recto", "torcido", lambda w: _t(w["gt"]["gt"]["gait"] == "rein_back")[1], 4.0)


def test_circulos_decrecientes():
    """Demo: el segundo círculo del ej. 9 mide 19 m en vez de 16. Se juzga en cuanto lleva 160° de esa vuelta (el ajuste
    de círculo necesita un arco); el retardo se mide desde ahí."""
    def t_lap2(w):
        a, _ = _t(w["gt"]["gt"]["tag"] == "circulos9")
        return a + (2 * np.pi * 10.0) / 4.0 + np.radians(160) * 9.5 / 4.0
    _check("circulo_grande", "demo", t_lap2, 8.0)


def test_cambio_de_pie_que_no_sale_y_mano_contraria():
    _check("cambio_pie", "sin_cambio", lambda w: _pass(w, [12], "B"), 4.0)
    _check("galope_mano", "sin_cambio", lambda w: _t(w["gt"]["gt"]["mov"] == 13)[0], 6.0)


def test_transicion_fuera_de_la_letra():
    """Ej. 7: la transición a galope pedida en A sale 7 m después. Se puede juzgar a 2 m de la letra (tolerancia)."""
    def t_judge(w):
        return _pass(w, [6, 7], "A") + 2.0 / 1.6           # 2 m al paso
    _check("transicion_tarde", "tarde", t_judge, 5.0)


def test_esquina_cortada():
    def t_corner(w):
        xy = w["X"][:, 4, :2]
        i = np.where(w["gt"]["gt"]["mov"] == 3)[0]
        d = np.hypot(*(xy[i] - np.asarray(TP["cAF"])).T)
        return i[np.argmin(d)] / FPS
    _check("esquina", "esquina", t_corner, 4.0)


# ----------------------------------------------------------------------------- prioridad por puntos (§3.2)
def _inject_prioridad(w):
    """Ruta "radios" (2.º círculo del ej. 9 de 18 m en vez de 16: +12,5 %, 1 punto × coef. 2) y, en esa vuelta, tronco
    15° atrás (nota D: 1,5 × coef. 2 = 3 puntos). Antes, el jinete se descoloca 1 s (aviso de seguridad) para que los
    dos errores queden listos a la vez detrás de la separación."""
    from tests.live.conftest import inject_lean
    a, _ = _t(w["gt"]["gt"]["tag"] == "circulos9")
    t_lap2 = a + (2 * np.pi * 10.0) / 4.0
    on = int((t_lap2 + 6.3) * FPS)
    X = inject_lean(w, on, on + int(8 * FPS), -15.0)
    slip0 = int((t_lap2 + 5.0) * FPS)
    for f in range(slip0, slip0 + int(2.0 * FPS)):
        yaw = w["gt"]["gt"]["yaw"][f]
        X[f, 26:] += 0.3 * np.array([-np.sin(yaw), np.cos(yaw), 0.0])
    return X


def test_prioridad_por_puntos_recuperables():
    w, cues, coach = ride("radios", 7, mutate="prioridad")
    seq = [(round(c.t, 1), c.key, c.evidence.get("puntos_recuperables")) for c in corrections(cues)]
    print("prioridad:", seq)
    keys = [k for _, k, _ in seq]
    assert "jinete_descolocado" in keys
    i = keys.index("jinete_descolocado")
    after = keys[i + 1:i + 3]
    assert after[:1] == ["tronco_atras"], f"tras el aviso de seguridad debía ir el tronco (3 pts), no {after}"
    # los dos estaban listos a la vez: el registro dice que el círculo perdió frente al tronco
    t_tronco = [c.t for c in cues if c.key == "tronco_atras"][0]
    lost = [e for e in coach.log if e["key"] == "circulo_grande" and e["motivo"] == "prioridad"
            and e.get("gana") == "tronco_atras" and abs(e["t"] - t_tronco) < 0.05]
    assert lost, "el círculo no estaba listo cuando salió el tronco: el test no prueba la prioridad"
    mv9 = coach.hoja.movimiento(9)
    assert coach._points("tronco_atras", -13.0, mv9) > coach._points("circulo_grande", 12.5, mv9)
    assert coach.catalog["circulo_grande"]["priority"] < coach.catalog["tronco_atras"]["priority"], \
        "sin hoja el orden habría sido el contrario (figura antes que postura)"


def test_seguridad_siempre_primero_y_umbrales_trazables():
    from roca.reglas import umbrales as U
    for k, v in coach_mod.THRESHOLDS.items():
        if v is not None:
            assert any(u["valor"] == v for n, u in U.UMBRALES.items() if n.startswith("AVISO_")), k
    assert coach_mod.Coach(FPS).catalog["jinete_descolocado"]["priority"] == PRIORITY_SAFETY
