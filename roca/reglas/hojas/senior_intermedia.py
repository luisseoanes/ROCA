"""Hoja de ejercicios: jinetes seniors intermedia (Anexo II, pág. 66-68 del Reglamento ET 2026).

Diseño libre (sin letras): ver `_diseno_libre.py`. La hoja añade (pág. 68): "las riendas serán llevadas a dos manos,
no pudiendo ser llevadas a una mano; hacerlo de esta forma será causa de eliminación". El Art. 17, 1.3 (pág. 19) dice
"motivo de descalificación". ROCA aplica el artículo y lo marca "pendiente de juez".
"""
from __future__ import annotations

from ..fuentes import reglamento
from ._diseno_libre import CONJUNTO, movimientos
from .comun import Hoja

HOJA = Hoja(
    clave="senior_intermedia", nombre="Prueba de doma para jinetes seniors intermedia", movimientos=movimientos(),
    conjunto=CONJUNTO, tiempo_limite_s=480.0, fuente=reglamento("Anexo II, pág. 66-68"), max_puntos_hoja=270,
    notas=["Reprise de diseño libre: sin ruta ni puntos de paso (se analiza como sesión libre).",
           "A dos manos y cuatro riendas; a una mano descalifica (Art. 17, 1.3, pág. 19; la hoja dice eliminación)."],
)
