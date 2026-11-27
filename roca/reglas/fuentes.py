"""Nombres cortos de los documentos que citan las reglas (texto en `docs/documentacionDOMA/txt/`).

Las páginas son las del PDF, que coinciden con las marcas `===== PÁGINA n =====` del texto extraído y con el número
impreso al pie. Una cita siempre lleva documento y página o artículo, para que un juez la compruebe.
"""
REGLAMENTO = "Reglamento ET 2026 (RFHE)"
MANUAL_FEI = "Manual de jueces FEI 2025"
CRITERIO_ROCA = "criterio de entrenamiento ROCA"


def reglamento(donde: str) -> str:
    """Cita del reglamento de Equitación de Trabajo: `reglamento("Art. 19, pág. 24")`."""
    return f"{REGLAMENTO}, {donde}"


def manual_fei(donde: str) -> str:
    """Cita del manual de jueces FEI, que en ET es criterio de juicio, no norma: `manual_fei("p. 25")`."""
    return f"{MANUAL_FEI}, {donde}"
