"""Capa de compatibilidad: la hoja de alevines con los nombres de siempre.

La fuente de verdad de las hojas, categorías, penalizaciones y umbrales es `roca/reglas/`. Este módulo reexporta la
hoja de alevines (`roca/reglas/hojas/alevines.py`) para que el código y los tests anteriores a la ola 4 sigan igual.
El código nuevo debe usar `roca.reglas.hoja(clave)` y recibir la categoría como parámetro.
"""
from __future__ import annotations

from ..reglas.hojas.alevines import (BOUNDARIES, COLLECTIVE, CONJUNTO, DEMO_PROFILE, GAIT_ES, GAITS, HOJA,  # noqa: F401
                                     IDEAL_PROFILE, MOVEMENTS, TP, YT, Movement, Segment, T, TRACK_INSET, _arc,
                                     _pts, build_route)
