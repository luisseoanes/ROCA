"""Penalizaciones, descalificaciones y eliminaciones de la prueba de doma (Art. 19 del Reglamento ET 2026, pág. 23-25).

Tres palabras que no son lo mismo:
  * penalización: puntos que se restan del total (-5 error de recorrido, -5 caricia, -2 voz);
  * descalificación: la prueba no puntúa (0 puntos en la clasificación, Art. 16, pág. 16). La caída, la tercera
    caricia, el tercer error de recorrido, los 4 cascos fuera de la pista, la resistencia > 15 s, tardar > 1 min en
    empezar y, a una mano, la mano derecha;
  * eliminación: solo por maltrato, comportamiento inapropiado o la segunda descalificación por cojera ("Causas de
    eliminación en todas las pruebas", pág. 25). ROCA no las detecta.
Las hojas impresas dicen "Tercer error ELIMINACIÓN"; el artículo dice descalificación y es el que se aplica.

`contar(eventos, clave)` aplica la regla "-N la 1.ª y la 2.ª vez, la 3.ª descalifica" a una lista de eventos con `t`.
"""
from __future__ import annotations

from dataclasses import dataclass

from . import umbrales as U
from .fuentes import reglamento

PENALIZACION = "penalizacion"
DESCALIFICACION = "descalificacion"
ELIMINACION = "eliminacion"


@dataclass(frozen=True)
class Sancion:
    clave: str
    tipo: str               # penalizacion | descalificacion | eliminacion
    texto: str
    fuente: str
    puntos: float = 0.0     # penalización por vez
    limite: int = 0         # a la vez `limite` descalifica (0 = sin límite)
    deteccion: str = "no"   # "3D" | "audio (experimental)" | "dato externo" | "no"


SANCIONES: dict[str, Sancion] = {s.clave: s for s in [
    Sancion("error_recorrido", PENALIZACION, "Error de recorrido",
            reglamento("Art. 19, pág. 24-25; 'Error de recorrido', pág. 29"), U.PEN_ERROR_RECORRIDO,
            U.ERRORES_RECORRIDO_DESCALIFICA, "3D"),
    Sancion("caricia", PENALIZACION, "Acariciar o tocar el cuello por delante de las riendas",
            reglamento("Art. 19, pág. 24-25; pág. 29"), U.PEN_CARICIA, U.CARICIAS_DESCALIFICA, "3D"),
    Sancion("voz", PENALIZACION, "Arrear con la voz o chasquidos", reglamento("Art. 19, pág. 25"), U.PEN_VOZ, 0,
            "audio (experimental)"),
    Sancion("caida", DESCALIFICACION, "Caída del jinete o del caballo",
            reglamento("Art. 19, pág. 24; 'Caída de jinete o caballo', pág. 29"), deteccion="3D"),
    Sancion("mano_derecha", DESCALIFICACION,
            "A una mano: mano derecha por delante de la izquierda, o más de 3 s al acortar las riendas",
            reglamento("Art. 19, pág. 23 (solo categorías a una mano: Art. 17, 1.4)"), deteccion="3D"),
    Sancion("una_mano", DESCALIFICACION, "Intermedia: riendas a una mano",
            reglamento("Art. 17, 1.3, pág. 19 (la hoja, pág. 68, dice eliminación)"), deteccion="3D"),
    Sancion("fuera_pista", DESCALIFICACION, "Los cuatro cascos fuera de los límites de la pista",
            reglamento("Art. 19, pág. 23"), deteccion="3D"),
    Sancion("resistencia", DESCALIFICACION, "Resistencia de más de 15 s a avanzar o al paso atrás",
            reglamento("Art. 19, pág. 23"), deteccion="3D"),
    Sancion("inicio_tarde", DESCALIFICACION, "Más de 1 minuto en empezar tras la campana, o empezar antes",
            reglamento("Art. 19, pág. 23; cap. III, 1, pág. 26"), deteccion="dato externo"),
    Sancion("entrada_sin_permiso", DESCALIFICACION, "Entrar a la pista antes de que el presidente lo autorice",
            reglamento("Art. 19, pág. 23")),
    Sancion("heridas_cojera", DESCALIFICACION, "Heridas sangrantes o evidencia de cojera",
            reglamento("Art. 19, pág. 23")),
    Sancion("ayudas_excesivas", DESCALIFICACION, "Maltrato o exceso en el uso de las ayudas",
            reglamento("Art. 19, pág. 23")),
    Sancion("maltrato", ELIMINACION, "Maltrato del caballo en cualquier momento", reglamento("Art. 19, pág. 25")),
    Sancion("comportamiento", ELIMINACION, "Comportamiento inapropiado del jinete", reglamento("Art. 19, pág. 25")),
]}

# Lo que ROCA no puede ver con cámaras: va siempre a "no evaluable" del informe.
NO_DETECTABLES = [k for k, s in SANCIONES.items() if s.deteccion == "no"]


def contar(eventos: list[dict], clave: str) -> tuple[list[dict], dict | None]:
    """Regla de conteo de la sanción `clave`: penalización las primeras `limite - 1` veces y descalificación en la
    vez `limite`. Devuelve (penalizaciones, descalificación o None). Cada evento lleva `t` y, si hay, `evidence`."""
    s = SANCIONES[clave]
    eventos = sorted(eventos, key=lambda e: e.get("t") or 0.0)
    n_pen = len(eventos) if not s.limite else min(len(eventos), s.limite - 1)
    pens = [{"reason": f"{s.texto} ({i + 1}.ª)", "pts": s.puntos, "t": e.get("t"), "kind": clave,
             "rule": f"{s.fuente}: -{s.puntos:g} puntos cada una" + (f"; la {s.limite}.ª descalifica" if s.limite else ""),
             **({"evidence": e["evidence"]} if e.get("evidence") else {})}
            for i, e in enumerate(eventos[:n_pen])]
    dq = None
    if s.limite and len(eventos) >= s.limite:
        e = eventos[s.limite - 1]
        dq = {"t": e.get("t"), "kind": clave, "reason": f"{s.texto} ({s.limite}.ª vez)", "disqualifying": True,
              "rule": f"{s.fuente}: la {s.limite}.ª vez descalifica.",
              "evidence": e.get("evidence", f"{len(eventos)} veces en la prueba.")}
    return pens, dq


def descalificacion(clave: str, t: float | None, evidence: str, **extra) -> dict:
    """Evento de descalificación con su regla citada (forma que lee el informe web: t, reason, rule, evidence)."""
    s = SANCIONES[clave]
    return {"t": t, "kind": clave, "reason": s.texto, "rule": f"{s.fuente}: descalificación.", "evidence": evidence,
            "disqualifying": True, **extra}
