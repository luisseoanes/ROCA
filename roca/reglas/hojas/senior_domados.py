"""Hoja de ejercicios: jinetes seniors domados (Anexo II, pág. 69-71 del Reglamento ET 2026).

El reglamento solo trae esta hoja en el "Apartado B, concursos internacionales" ("Prueba de doma internacional, jinetes
seniors domados"); sus ejercicios son los mismos que los de intermedia (ver `_diseno_libre.py`). Domados monta con
dos riendas a una mano (Art. 17, 1.4, pág. 19), la izquierda (Art. 19, pág. 23: descalifica poner la derecha por
delante de la izquierda o usarla más de 3 s al acortar las riendas).
"""
from __future__ import annotations

from ..fuentes import reglamento
from ._diseno_libre import CONJUNTO, movimientos
from .comun import Hoja

HOJA = Hoja(
    clave="senior_domados", nombre="Prueba de doma para jinetes seniors domados", movimientos=movimientos(),
    conjunto=CONJUNTO, tiempo_limite_s=480.0, fuente=reglamento("Anexo II, apartado B, pág. 69-71"),
    max_puntos_hoja=270,
    notas=["Reprise de diseño libre: sin ruta ni puntos de paso (se analiza como sesión libre).",
           "Solo existe como hoja del apartado B (concursos internacionales); falta confirmar la hoja nacional."],
)
