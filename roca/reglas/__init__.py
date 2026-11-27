"""Reglas de Equitación de Trabajo para ROCA: una sola fuente de verdad (Reglamento ET 2026 y Manual de jueces FEI 2025).

    categorias       Art. 17: categoría -> riendas, hoja y normas (CATEGORIAS, CATEGORIA_POR_DEFECTO, tiene_hoja)
    hojas            Anexo II: una hoja por categoría (hoja(clave) -> Hoja)
    penalizaciones   Art. 19: penalizaciones, descalificaciones y eliminaciones de la prueba de doma
    umbrales         todos los umbrales de nota y de aviso, con fuente o justificación

La trazabilidad regla a regla está en docs/reglas/TRAZABILIDAD.md.
"""
from __future__ import annotations

from .categorias import (A_ELEGIR, CATEGORIA_COMPAT, CATEGORIA_POR_DEFECTO, CATEGORIAS, DOS_MANOS,  # noqa: F401
                         UNA_MANO_IZQUIERDA, Categoria, categoria, tiene_hoja)
from .hojas import HOJAS, Hoja, Movement, Segment, hoja  # noqa: F401
from .penalizaciones import SANCIONES, Sancion  # noqa: F401


def hoja_de_categoria(clave: str | None = None) -> Hoja:
    """Hoja del Anexo II de la categoría (por defecto, senior iniciados)."""
    return hoja(categoria(clave).hoja)
