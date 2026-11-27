"""Piezas comunes a todas las hojas de ejercicios del Anexo II: letras de la pista, ejercicio, tramo de ruta y hoja.

Coordenadas de pista de `roca/__init__.py`: x de A (0) a C (40), y positiva hacia K-E-H. Las letras se proyectan sobre
la pista de trabajo (por donde pisa el caballo, `TRACK_INSET` dentro del cercado), porque las figuras y los puntos de
paso se comparan con la trayectoria del centro del caballo, no con el cercado.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

TRACK_INSET = 0.6  # la pisada va ~0.6 m dentro del cercado
T = TRACK_INSET
YT = 10.0 - T

# Letras proyectadas sobre la pista de trabajo (por donde pasa el caballo)
TP = {
    "A": (T, 0.0), "C": (40.0 - T, 0.0), "X": (20.0, 0.0), "G": (34.0, 0.0), "D": (6.0, 0.0),
    "K": (6.0, YT), "E": (20.0, YT), "H": (34.0, YT),
    "F": (6.0, -YT), "B": (20.0, -YT), "M": (34.0, -YT),
    "cAK": (T, YT), "cAF": (T, -YT), "cCH": (40.0 - T, YT), "cCM": (40.0 - T, -YT),
}

GAITS = ("halt", "walk", "trot", "canter_L", "canter_R")
GAIT_ES = {"halt": "parada", "walk": "paso", "trot": "trote", "canter_L": "galope a mano izquierda",
           "canter_R": "galope a mano derecha", "canter": "galope", "unknown": "indeterminado"}


@dataclass
class Movement:
    """Fila de la hoja: número y letras tal cual; texto y directrices resumidos (la hoja oficial está en el PDF).

    `checks` son los controles medibles en 3D del ejercicio (ver `roca/offline/analysis.py`); `gaits` los aires
    permitidos (None = varios), que deciden qué es "romper el aire" o "galope a mano contraria".
    """
    n: int
    letters: str
    text: str
    directives: str
    coef: int = 1
    checks: list[dict] = field(default_factory=list)
    gaits: tuple[str, ...] | None = None  # aires permitidos en el ejercicio (None = varios)


@dataclass
class Segment:
    """Tramo de la ruta de referencia: polilínea y aire. Lo usan el generador sintético y el seguimiento en vivo.

    `yaw_off_deg` gira el cuerpo del caballo respecto a la dirección de avance (cesión, travers) y `flex_deg` dobla
    cabeza y cuello hacia un lado (+ = izquierda); los dos son 0 en las hojas que no tienen movimientos laterales.
    """
    mov: int
    gait: str
    pts: np.ndarray            # (n,2) polilínea; para 'halt' un único punto
    halt_s: float = 0.0
    speed: float | None = None  # velocidad objetivo específica (p.ej. galope largo)
    tag: str = ""
    yaw_off_deg: float | None = None
    flex_deg: float = 0.0


@dataclass
class Hoja:
    """Hoja de ejercicios del Anexo II del reglamento.

    `limites` son los puntos de paso para segmentar (`roca/offline/segmentation.py`): lista de (ejercicio, vías,
    punto de inicio); una vía puede llevar su propia tolerancia como tercer valor. Las hojas de diseño libre
    (intermedia y domados: la hoja no fija letras, el jinete diseña la reprise y se valora en la nota artística) no
    tienen ruta ni límites: `ruta()` devuelve None.
    """
    clave: str
    nombre: str
    movimientos: list[Movement]
    conjunto: list[dict]
    tiempo_limite_s: float | None
    fuente: str
    limites: list | None = None
    _ruta: Callable[[dict], list[Segment]] | None = None
    perfil_ideal: dict | None = None
    notas: list[str] = field(default_factory=list)
    max_puntos_hoja: int | None = None   # "Máximo N puntos" impreso en la hoja, para comprobar los coeficientes

    @property
    def max_puntos(self) -> int:
        """Máximo de la hoja: 10 por coeficiente en ejercicios y notas de conjunto (incluida la E, no medible)."""
        return sum(10 * m.coef for m in self.movimientos) + sum(10 * c["coef"] for c in self.conjunto)

    @property
    def conjunto_medible(self) -> list[dict]:
        """Notas de conjunto que ROCA puede estimar (la E, presentación y nota artística, no)."""
        return [c for c in self.conjunto if c.get("medible", True)]

    @property
    def tiene_ruta(self) -> bool:
        return self._ruta is not None

    def ruta(self, perfil: dict | None = None) -> list[Segment] | None:
        if self._ruta is None:
            return None
        return self._ruta(perfil if perfil is not None else self.perfil_ideal)

    def movimiento(self, n: int) -> Movement:
        return self.movimientos[n - 1]


def _arc(center, r, a0_deg, sweep_deg, step_m=0.5):
    n = max(8, int(abs(np.radians(sweep_deg)) * r / step_m))
    a = np.radians(a0_deg + np.linspace(0, sweep_deg, n + 1))
    return np.column_stack([center[0] + r * np.cos(a), center[1] + r * np.sin(a)])


def _pts(*names_or_pts):
    return np.array([TP[p] if isinstance(p, str) else p for p in names_or_pts], dtype=float)
