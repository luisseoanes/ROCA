"""Hoja de ejercicios: prueba de doma para jinetes (seniors) iniciados (Anexo II, pág. 64-65 del Reglamento ET 2026).

Es la hoja por defecto de ROCA (jinetes amateurs adultos, `CATEGORIA_POR_DEFECTO`). Número y letras tal cual; los
textos largos, resumidos. Coeficientes leídos de la columna "C." de la pág. 64-65; en el texto extraído la tabla sale
desordenada, así que se han comprobado con el total impreso: 28 coeficientes de ejercicio x10 + A-D x2 + E x1 =
370 = "Máximo 370 Puntos" (pág. 65). Límite de tiempo 7'30".

Interpretaciones que la hoja no fija (marcadas "pendiente de juez" en `docs/reglas/TRAZABILIDAD.md`):
  * Ej. 9 y 11, "tres círculos acortando sucesivamente 2 metros de radio": la hoja no da el primero. ROCA usa el
    mayor que cabe en la pista (20 m de diámetro) y después 16 y 12 m. El ej. 11 dice "2 metros en cada vuelta" sin
    "de radio"; se lee igual que el 9.
  * Ej. 14 y 17, "hasta la línea de 3/4 y un semicírculo de 5 metros": la línea a 5 m de la pared por la que se
    va (la que deja volver a la pista con un semicírculo de 5 m de diámetro).
  * Ej. 4, cesiones D-B y B-G: el caballo casi paralelo al lado largo (Manual FEI, p. 17, "on the diagonal").
  * Ej. 1, entrada a galope "de trabajo": la hoja no dice a qué mano; se aceptan las dos.
  * Ej. 1 y 19, inmovilidad: la hoja no da segundos (la de alevines pide 4"); no se exige un mínimo.
"""
from __future__ import annotations

import numpy as np

from .. import umbrales as U
from ..fuentes import reglamento
from .comun import TP, T, YT, Hoja, Movement, Segment, _arc, _pts

_CANTER = ("canter_L", "canter_R")
_CAMBIO = ("canter_L", "canter_R", "trot", "walk")    # cambio de pie simple (trote o paso) o en el aire

# Centro de los círculos decrecientes: tangentes a la pista en C (ej. 9) y en A (ej. 11)
RADIOS_DECRECIENTES = (10.0, 8.0, 6.0)
Y_CUARTO = YT - 5.0        # "línea de 3/4" a 5 m de la pared del lado E (ej. 14 y 17)
R_TRAVERS = 2.5            # semicírculo de 5 m de diámetro

MOVEMENTS: list[Movement] = [
    Movement(1, "A·X", "Entrada a galope de trabajo por la línea central. X parada, inmovilidad, saludo y salida a trote de trabajo.",
             "Rectitud, corrección de la parada y transición a trote.",
             checks=[{"type": "line", "from": "A", "to": "X"}, {"type": "halt", "at": "X", "min_s": 0.0}, {"type": "hnp"}],
             gaits=("canter_L", "canter_R", "trot", "halt")),
    Movement(2, "G·G·C", "G círculo de 10 m a la izquierda; G círculo de 10 m a la derecha; C pista a mano izquierda.",
             "Geometría de los dos círculos tangentes en G. Regularidad y definición del trote. Incurvación y vuelta a la rectitud.",
             checks=[{"type": "circle", "center": (34.0, 5.0), "diameter": 10.0, "dir": "L", "at": "G"},
                     {"type": "circle", "center": (34.0, -5.0), "diameter": 10.0, "dir": "R", "at": "G", "after_prev": True}],
             gaits=("trot",)),
    Movement(3, "HXF", "Trote medio con alargamiento.", "Transición, claridad del trote medio, alargamiento y rectitud.",
             checks=[{"type": "line", "from": "H", "to": "F"},
                     {"type": "lengthening", "from": "H", "to": "F", "min_ratio": U.ALARGAMIENTO_RATIO_MEDIO, "ref_mov": 2, "gait": "trot"}],
             gaits=("trot",)),
    Movement(4, "A·DB·BG·C", "A línea central; D-B cesión a la pierna izquierda; B-G cesión a la pierna derecha; C pista a mano derecha.",
             "Geometría, actitud del caballo, rectitud del cuerpo y ligera incurvación de la nuca hacia la pierna que cede.",
             coef=2,
             checks=[{"type": "cesion", "from": "D", "to": "B", "pierna": "L"},
                     {"type": "cesion", "from": "B", "to": "G", "pierna": "R"}],
             gaits=("trot",)),
    Movement(5, "C-M·ME·EKD", "Entre C y M transición al paso; M-E paso largo; E-K-D paso reunido.",
             "Transición y fluidez. Regularidad y alargamiento. Paso definido.", coef=2,
             checks=[{"type": "transition_zone", "from": "C", "to_letter": "M", "to": "walk"}],
             gaits=("trot", "walk")),
    Movement(6, "D·F", "D parada, inmovilidad, 4 pasos atrás y salida al paso de trabajo. F pista a mano derecha.",
             "Aceptación de la parada. Inmovilidad. Regularidad en los pasos atrás. Transición al paso. Rectitud.",
             checks=[{"type": "halt", "at": "D", "min_s": 0.0}, {"type": "paso_atras", "pasos": 4}, {"type": "hnp"}],
             gaits=("walk", "halt")),
    Movement(7, "A", "Transición a galope de trabajo.", "Transición.",
             checks=[{"type": "transition", "at": "A", "to": "canter_R"}], gaits=("walk", "canter_R")),
    Movement(8, "KH·H", "K-H galope medio; H galope de trabajo.", "Transición y definición del galope medio. Rectitud.",
             checks=[{"type": "lengthening", "from": "K", "to": "H", "min_ratio": U.ALARGAMIENTO_RATIO_MEDIO, "ref_mov": 9, "gait": "canter"}],
             gaits=("canter_R",)),
    Movement(9, "C", "Con inicio y fin en C, tres círculos acortando 2 m de radio en cada vuelta. Galope de trabajo.",
             "Geometría de la figura. Incurvación. Ritmo y tiempos de galope.", coef=2,
             checks=[{"type": "circulos_decrecientes", "at": "C", "dir": "R", "radios": RADIOS_DECRECIENTES}],
             gaits=("canter_R",)),
    Movement(10, "M-K", "Entre M y K cambio de pie por la diagonal a la izquierda.", "Rectitud, ritmo y tiempos de galope.",
             coef=2, checks=[{"type": "cambio_pie", "to": "canter_L", "zone": ("M", "K")}], gaits=_CAMBIO),
    Movement(11, "A", "Con inicio y fin en A, tres círculos acortando 2 m en cada vuelta. Galope de trabajo.",
             "Geometría, incurvación, ritmo y tiempos de galope.", coef=2,
             checks=[{"type": "circulos_decrecientes", "at": "A", "dir": "L", "radios": RADIOS_DECRECIENTES}],
             gaits=("canter_L",)),
    Movement(12, "B", "Cambio de pie a galope trocado.",
             "Calidad del cambio de pie y de mano. Rectitud, mantenimiento del ritmo y tiempos de galope.", coef=2,
             checks=[{"type": "cambio_pie", "to": "canter_R", "at": "B"}], gaits=_CAMBIO),
    Movement(13, "BMCH", "Galope trocado.", "Regularidad y rectitud.",
             checks=[{"type": "trocado", "lead": "canter_R"}], gaits=("canter_R",)),
    Movement(14, "E-K", "Entre E y K, alejarse de la pared hasta la línea de 3/4 y semicírculo de 5 m en grupa dentro (travers). Terminar en K.",
             "Regularidad, geometría, incurvación, lateralización en el semicírculo.", coef=2,
             checks=[{"type": "travers", "dentro": "R", "center": (6.0, YT - R_TRAVERS), "radio": R_TRAVERS}],
             gaits=("canter_R",)),
    Movement(15, "B", "Cambio de mano para quedar en trocado.",
             "Calidad del cambio de pie y de mano. Rectitud, mantenimiento del ritmo y tiempos de galope.", coef=2,
             checks=[{"type": "cambio_pie", "to": "canter_L", "at": "B"}], gaits=_CAMBIO),
    Movement(16, "BFAK", "Galope trocado.", "Regularidad y rectitud.",
             checks=[{"type": "trocado", "lead": "canter_L"}], gaits=("canter_L",)),
    Movement(17, "E-H", "Entre E y H, alejarse de la pared hasta la línea de 3/4 y semicírculo de 5 m en grupa dentro (travers). Terminar en H.",
             "Regularidad, geometría, incurvación. Lateralización del semicírculo.", coef=2,
             checks=[{"type": "travers", "dentro": "L", "center": (34.0, YT - R_TRAVERS), "radio": R_TRAVERS}],
             gaits=("canter_L",)),
    Movement(18, "K", "Trote de trabajo.", "Calidad de la transición. Definición del trote de trabajo.",
             checks=[{"type": "transition", "at": "K", "to": "trot"}], gaits=("canter_L", "trot")),
    Movement(19, "A·X", "A línea central; X parada, inmovilidad, saludo y paso libre.",
             "Rectitud. Corrección y aceptación de la parada e inmovilidad.",
             checks=[{"type": "line", "from": "A", "to": "X"}, {"type": "halt", "at": "X", "min_s": 0.0}, {"type": "hnp"}],
             gaits=("trot", "walk", "halt")),
]

CONJUNTO = [
    {"key": "A", "text": "Aires, franqueza y regularidad", "coef": 2},
    {"key": "B", "text": "Impulsión, deseo de avanzar, elasticidad del dorso", "coef": 2},
    {"key": "C", "text": "Sumisión y aceptación de la embocadura. Atención y confianza", "coef": 2},
    {"key": "D", "text": "Colocación y posición del jinete. Empleo y corrección de las ayudas", "coef": 2},
    {"key": "E", "text": "Presentación", "coef": 1, "medible": False},
]

# Puntos de paso (vías, punto de inicio). Una vía con tercer valor usa esa tolerancia (m) en vez de VIA_TOL: hace
# falta donde una figura grande (los círculos de 20 m de los ej. 9 y 11) pasa a menos de 4,5 m del punto.
_ESQ_CM = (40.0 - T, -YT, 2.5)
_ESQ_AF = (T, -YT, 2.5)
BOUNDARIES = [
    (1, [], TP["A"]),
    (2, [TP["X"]], TP["G"]),
    (3, [(34.0, -9.5)], TP["H"]),        # fondo del círculo a la derecha: el de la izquierda pasa junto a H
    (4, [TP["F"]], TP["A"]),
    (5, [TP["B"]], TP["C"]),
    (6, [TP["E"], TP["K"]], (6.0, 4.0)),  # 4 m antes de D: el paso atrás vuelve a pasar por D
    (7, [TP["F"]], TP["A"]),
    (8, [], TP["K"]),
    (9, [TP["H"]], TP["C"]),
    (10, [_ESQ_CM], TP["M"]),
    (11, [TP["X"], TP["K"]], TP["A"]),
    (12, [_ESQ_AF], TP["F"]),
    (13, [TP["B"]], (26.0, -YT)),        # el cambio de B queda dentro del ej. 12
    (14, [TP["H"]], TP["E"]),
    (15, [TP["K"], TP["C"]], TP["M"]),
    (16, [TP["B"]], (14.0, -YT)),        # el cambio de B queda dentro del ej. 15
    (17, [TP["K"]], TP["E"]),
    (18, [], TP["H"]),
    (19, [TP["K"]], TP["A"]),
]

# ---------------------------------------------------------------------------
# Perfil del binomio (parámetros de ejecución). IDEAL = ejecución de referencia.
# ---------------------------------------------------------------------------
IDEAL_PROFILE = {
    "entrada_lead": "canter_L",
    "halt1_s": 4.5, "halt6_s": 1.5, "halt19_s": 4.5,
    "pasos_atras": 4,             # pasos del ej. 6 (0 = no retrocede)
    "circle2_diam": 10.0,
    "trote_medio_speed": 4.2,      # m/s (trabajo 3.3)
    "galope_medio_speed": 5.0,     # m/s (trabajo 4.0)
    "radios9": RADIOS_DECRECIENTES, "radios11": RADIOS_DECRECIENTES,
    "cesion_dev_deg": 0.0,         # desvío del eje del caballo respecto al lado largo en las cesiones
    "cesion_flex_deg": 6.0,        # nuca hacia la pierna que cede (+ = correcto)
    "travers_deg": 30.0,           # ángulo grupa dentro en los semicírculos (Manual FEI, p. 18: ~35°)
    "cambios": {10: "aire", 12: "aire", 15: "aire"},   # "aire" o "simple" (por trote)
    # postura y jinete (mismas claves que la hoja de alevines, ver roca/data/synth.py)
    "hnp": {"walk": 6.0, "trot": 5.0, "canter": 4.0},
    "hnp_override": {},
    "halt13_unsquare": 0.0,        # posterior derecho retrasado en la parada final
    "lean_canter": 2.0, "lean_other": 1.0,
    "bounce_movs": {}, "hand_jitter": 0.012, "heel_down_deg": 12.0,
    "caress": [],
    "dos_manos": True,             # Art. 17, 1.2: iniciados a dos manos con 4 riendas
    "incurvacion": True,           # cabeza y cuello siguen la curva de la trayectoria
}

# Binomio con errores medibles en los controles nuevos
DEMO_PROFILE = {
    **IDEAL_PROFILE,
    "pasos_atras": 2,             # retrocede 2 de los 4 pasos pedidos
    "cesion_dev_deg": 22.0,        # la grupa se queda atrás en la cesión
    "travers_deg": 8.0,            # casi sin lateralizar
    "cambios": {10: "simple", 12: "aire", 15: "aire"},  # el 12 y el 15 distintos del primero: nota 2
    "radios9": (10.0, 9.5, 6.0),
}


def _yaw_to(a, b, eje_deg):
    """Giro del cuerpo para que el eje quede a `eje_deg` (rumbo absoluto) yendo de a a b."""
    h = np.degrees(np.arctan2(b[1] - a[1], b[0] - a[0]))
    return eje_deg - h


def _circles(center_x_of, radios, at, cw):
    """Tres círculos tangentes a la pista en `at`, con inicio y fin en el mismo punto."""
    out = []
    for r in radios:
        cx = center_x_of(r)
        a0 = 0.0 if at[0] > 20 else 180.0
        out.append(_arc((cx, 0.0), r, a0, -360 if cw else 360))
    return np.vstack(out)


def _cambio(mov, a_lead, b_lead, p0, pc, p1, tipo):
    """Tramo recto p0->p1 con cambio de pie en pc: en el aire o simple (6 m de trote centrados en pc)."""
    p0, pc, p1 = (np.asarray(q, float) for q in (p0, pc, p1))
    S = Segment
    if tipo == "simple":
        u = (p1 - p0) / np.linalg.norm(p1 - p0)
        return [S(mov, a_lead, np.array([p0, pc - 3.0 * u])), S(mov, "trot", np.array([pc - 3.0 * u, pc + 3.0 * u])),
                S(mov, b_lead, np.array([pc + 3.0 * u, p1]))]
    return [S(mov, a_lead, np.array([p0, pc])), S(mov, b_lead, np.array([pc, p1]))]


def build_route(profile: dict) -> list[Segment]:
    p = profile
    S = Segment
    segs: list[Segment] = []
    # 1. Entrada a galope por la línea central, X parada, salida al trote
    segs += [S(1, p["entrada_lead"], _pts((-10.0, 0.0), "A", "X")),
             S(1, "halt", _pts("X"), halt_s=p["halt1_s"]),
             S(1, "trot", _pts("X", "G"))]
    # 2. G círculo de 10 m a la izquierda (antihorario) y a la derecha (horario); C pista a mano izquierda
    r2 = p["circle2_diam"] / 2
    segs += [S(2, "trot", _arc((34.0, r2), r2, -90, 360)), S(2, "trot", _arc((34.0, -r2), r2, 90, -360)),
             S(2, "trot", _pts("G", "C", "cCH", "H"))]
    # 3. HXF trote medio
    segs += [S(3, "trot", _pts("H", "X", "F"), speed=p["trote_medio_speed"], tag="medio"),
             S(3, "trot", _pts("F", "cAF", "A"))]
    # 4. A línea central; D-B cesión a la pierna izquierda, B-G a la derecha (eje paralelo al lado largo); C pista
    dev = p["cesion_dev_deg"]
    fl = p["cesion_flex_deg"]
    D, B, G = TP["D"], TP["B"], TP["G"]
    segs += [S(4, "trot", _pts("A", "D")),
             S(4, "trot", _pts("D", "B"), yaw_off_deg=_yaw_to(D, B, -dev), flex_deg=fl, tag="cesion"),
             S(4, "trot", _pts("B", "G"), yaw_off_deg=_yaw_to(B, G, dev), flex_deg=-fl, tag="cesion"),
             S(4, "trot", _pts("G", "C"))]
    # 5. Entre C y M paso; M-E paso largo; E-K-D paso reunido
    segs += [S(5, "trot", _pts("C", (40.0 - T, -4.0))),
             S(5, "walk", _pts((40.0 - T, -4.0), "cCM", "M")),
             S(5, "walk", _pts("M", "E"), speed=1.9, tag="largo"),
             S(5, "walk", _pts("E", "K", (6.0, 4.0)), speed=1.4)]
    # 6. D parada, pasos atrás y salida al paso; F pista a mano derecha
    n = p["pasos_atras"]
    segs += [S(6, "walk", _pts((6.0, 4.0), "D"), speed=1.4), S(6, "halt", _pts("D"), halt_s=p["halt6_s"])]
    if n:
        back = (6.0, 0.21 * n)   # ~0,21 m por paso con las rampas de arranque y parada (calibrado en el generador)
        segs += [S(6, "rein_back", _pts("D", back), tag="paso_atras"),
                 S(6, "halt", _pts(back), halt_s=0.4),
                 S(6, "walk", _pts(back, "D", "F", "cAF", "A"))]
    else:
        segs += [S(6, "walk", _pts("D", "F", "cAF", "A"))]
    # 7. A galope a mano derecha; 8. K-H galope medio, H galope de trabajo
    segs += [S(7, "canter_R", _pts("A", "cAK", "K")),
             S(8, "canter_R", _pts("K", "H"), speed=p["galope_medio_speed"], tag="medio"),
             S(8, "canter_R", _pts("H", "cCH", "C"))]
    # 9. C tres círculos decrecientes a la derecha (horario)
    segs += [S(9, "canter_R", _circles(lambda r: 40.0 - T - r, p["radios9"], TP["C"], cw=True), tag="circulos9")]
    # 10. Diagonal M-K con cambio de pie a la izquierda
    segs += [S(9, "canter_R", _pts("C", "cCM", "M"))]
    segs += _cambio(10, "canter_R", "canter_L", TP["M"], TP["X"], TP["K"], p["cambios"][10])
    segs += [S(10, "canter_L", _pts("K", "cAK", "A"))]
    # 11. A tres círculos decrecientes a la izquierda (antihorario)
    segs += [S(11, "canter_L", _circles(lambda r: T + r, p["radios11"], TP["A"], cw=False), tag="circulos11")]
    # 12. B cambio de pie a galope trocado (sigue a mano izquierda); 13. BMCH trocado
    segs += [S(11, "canter_L", _pts("A", "cAF", "F"))]
    segs += _cambio(12, "canter_L", "canter_R", TP["F"], TP["B"], (26.0, -YT), p["cambios"][12])
    segs += [S(13, "canter_R", _pts((26.0, -YT), "M", "cCM", "C", "cCH", "H", "E"))]
    # 14. De E a la línea de 3/4 y semicírculo de 5 m en travers (horario, grupa dentro = derecha); terminar en K
    segs += [S(14, "canter_R", _pts("E", (6.0, Y_CUARTO))),
             S(14, "canter_R", _arc((6.0, YT - R_TRAVERS), R_TRAVERS, -90, -180), yaw_off_deg=p["travers_deg"],
               flex_deg=-8.0, tag="travers")]
    # 15. B cambio de pie para quedar en trocado (a mano derecha con galope a la izquierda); 16. BFAK trocado
    segs += [S(14, "canter_R", _pts("K", "H", "cCH", "C", "cCM", "M"))]
    segs += _cambio(15, "canter_R", "canter_L", TP["M"], TP["B"], (14.0, -YT), p["cambios"][15])
    segs += [S(16, "canter_L", _pts((14.0, -YT), "F", "cAF", "A", "cAK", "K", "E"))]
    # 17. De E a la línea de 3/4 y semicírculo en travers (antihorario, grupa dentro = izquierda); terminar en H
    segs += [S(17, "canter_L", _pts("E", (34.0, Y_CUARTO))),
             S(17, "canter_L", _arc((34.0, YT - R_TRAVERS), R_TRAVERS, -90, 180), yaw_off_deg=-p["travers_deg"],
               flex_deg=8.0, tag="travers")]
    # 18. K trote de trabajo
    segs += [S(18, "canter_L", _pts("H", "E", "K")),
             S(18, "trot", _pts("K", "cAK", "A"))]
    # 19. A línea central, X parada, saludo y paso libre
    segs += [S(19, "trot", _pts("A", "X")),
             S(19, "halt", _pts("X"), halt_s=p["halt19_s"], tag="final"),
             S(19, "walk", _pts("X", (30.0, 0.0)), tag="exit")]
    return segs


HOJA = Hoja(
    clave="senior_iniciados", nombre="Prueba de doma para jinetes iniciados (seniors)", movimientos=MOVEMENTS,
    conjunto=CONJUNTO, tiempo_limite_s=450.0, fuente=reglamento("Anexo II, pág. 64-65"), limites=BOUNDARIES,
    _ruta=build_route, perfil_ideal=IDEAL_PROFILE, max_puntos_hoja=370,
    notas=["'Los jinetes iniciados deben usar ambas manos para sostener las riendas' (pág. 65).",
           "Cambios de pie simples o en el aire, todos iguales; los distintos del primero tienen nota 2 (pág. 65).",
           "La hoja imprime 'Tercer Error ELIMINACIÓN'; el Art. 19 (pág. 24) dice descalificación. ROCA aplica el "
           "artículo."],
)
