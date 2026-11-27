"""Hojas de ejercicios del Anexo II (Reglamento ET 2026). Una por categoría; `hoja(clave)` devuelve la `Hoja`."""
from __future__ import annotations

from . import alevines, senior_domados, senior_iniciados, senior_intermedia
from .comun import GAIT_ES, GAITS, TP, TRACK_INSET, Hoja, Movement, Segment  # noqa: F401

HOJAS: dict[str, Hoja] = {h.clave: h for h in (senior_iniciados.HOJA, senior_intermedia.HOJA, senior_domados.HOJA,
                                               alevines.HOJA)}


def hoja(clave: str) -> Hoja:
    try:
        return HOJAS[clave]
    except KeyError:
        raise KeyError(f"Hoja desconocida: {clave!r}. Hojas: {', '.join(HOJAS)}") from None
