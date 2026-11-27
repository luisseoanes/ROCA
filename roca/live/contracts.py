"""Contratos del modo en vivo de ROCA (fábrica de agentes, docs/fabrica/ESPEC_TIEMPO_REAL.md).

Este fichero es la ÚNICA interfaz compartida entre los módulos del modo en vivo. Cada agente implementa su
módulo contra estas clases y no debe cambiarlas: si un contrato no basta, se anota en docs/fabrica/TAREAS.md
(sección "Cambios de contrato") y lo resuelve el integrador.

Flujo:
    FrameSource ──Frame──▶ LiveDetector (uno por cámara) ──Detection2D──▶ Fusion ──LiveState──▶ Coach ──Cue──▶ Speaker
         │                                                                   │                      │
         └── Recorder (graba TODO a disco para el 3D de después)            └──── registro (jsonl) ──┘

Convenciones (las mismas que el resto de ROCA):
  * Coordenadas de pista en metros: A=(0,0), C=(40,0), K-E-H en y=+10, F-B-M en y=-10, z hacia arriba (roca/core/arena.py).
  * Píxeles TAL CUAL salen de la imagen (con distorsión). La corrección de distorsión la hace Fusion.
  * Orden de puntos: HORSE_KP (26) y RIDER_KP (18) de roca/core/skeleton.py; en LiveState, caballo + jinete = 44.
  * NaN = sin dato. Confianzas en [0, 1].
  * Tiempos: `t` en segundos en el reloj común de la sesión (0 = primer frame sincronizado);
    `t_wall` = time.monotonic() del momento en que se capturó (o se leyó, en reproducción) la imagen.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np

from ..core.skeleton import HORSE_KP, RIDER_KP

N_H = len(HORSE_KP)          # 26
N_R = len(RIDER_KP)          # 18
ALL_KP = HORSE_KP + RIDER_KP  # 44
N_ALL = len(ALL_KP)

# Valores de LiveState.source
SRC_NONE = 0        # sin dato
SRC_PREDICTED = 1   # predicción del filtro (ninguna cámara lo ve ahora; hueco corto)
SRC_SINGLE = 2      # una sola cámara: rayo cortado con un plano de altura conocida (suelo, cruz…)
SRC_TRIANGULATED = 3  # 2 o más cámaras inlier


# ----------------------------------------------------------------------------- captura

@dataclass
class Frame:
    cam: int                 # índice de la cámara en el rig (orden de session.json)
    index: int               # número de frame en su propia fuente (vídeo o cámara)
    t: float                 # segundos en el reloj común
    image: np.ndarray        # BGR (H, W, 3) uint8
    t_wall: float            # time.monotonic() de captura / lectura


@runtime_checkable
class FrameSource(Protocol):
    """N cámaras con reloj común. Implementaciones: roca/live/sources.py (FileSource, CameraSource)."""
    names: list[str]
    fps: float
    sizes: list[tuple[int, int]]   # (ancho, alto) por cámara

    def start(self) -> None: ...

    def latest(self, cam: int) -> Frame | None:
        """El frame MÁS RECIENTE de esa cámara que aún no se haya entregado (descarta los intermedios).
        No bloquea: None si no hay nada nuevo."""
        ...

    @property
    def finished(self) -> bool:
        """True cuando todas las fuentes se han agotado (fin de vídeo) o se ha llamado a stop()."""
        ...

    def stop(self) -> None: ...


# ----------------------------------------------------------------------------- detección 2D

@dataclass
class Detection2D:
    cam: int
    index: int
    t: float
    t_wall: float                       # el del Frame de origen
    horse_kp: np.ndarray                # (26, 2) píxeles con distorsión, NaN si no hay
    horse_conf: np.ndarray              # (26,)
    rider_kp: np.ndarray                # (18, 2)
    rider_conf: np.ndarray              # (18,)
    infer_s: float = 0.0                # tiempo de inferencia de este frame
    meta: dict = field(default_factory=dict)   # libre: modo de seguimiento, cajas, etc.

    @staticmethod
    def empty(cam: int, index: int, t: float, t_wall: float) -> "Detection2D":
        return Detection2D(cam, index, t, t_wall, np.full((N_H, 2), np.nan), np.zeros(N_H),
                           np.full((N_R, 2), np.nan), np.zeros(N_R))


@runtime_checkable
class LiveDetector(Protocol):
    """Un objeto por cámara (guarda estado de seguimiento). Implementación: roca/live/detect.py."""

    def __call__(self, frame: Frame) -> Detection2D: ...


# ----------------------------------------------------------------------------- fusión multicámara

@dataclass
class LiveState:
    t: float                     # instante que representa este estado (reloj común)
    t_wall: float                # el t_wall MÁS ANTIGUO de las detecciones usadas (para medir latencia)
    X: np.ndarray                # (44, 3) posición filtrada CAUSAL (sólo pasado), NaN si no hay
    X_std: np.ndarray            # (44,) desviación típica posterior (m), NaN si no hay
    n_views: np.ndarray          # (44,) cámaras inlier que han visto el punto en este paso
    source: np.ndarray           # (44,) int8, SRC_* de arriba
    horse_xy: np.ndarray         # (2,) posición del caballo en la pista (m): proyección al suelo de la cruz
    horse_speed: float           # m/s (NaN si no se sabe)
    heading: float               # rad, rumbo del caballo en la pista (atan2(dy, dx)), NaN si no se sabe
    cams: tuple[int, ...] = ()   # cámaras que aportaron detección a este paso
    meta: dict = field(default_factory=dict)

    @property
    def horse(self) -> np.ndarray:
        return self.X[:N_H]

    @property
    def rider(self) -> np.ndarray:
        return self.X[N_H:]


class FusionProto(Protocol):
    """Implementación: roca/live/fusion.py, clase Fusion(rig, dists, fps, ...)."""

    def update(self, dets: list[Detection2D]) -> LiveState:
        """dets: la detección más reciente de cada cámara disponible (0..C). Siempre devuelve un estado
        (con NaN si no hay nada), con t = máximo t de dets (o el anterior + 1/fps si dets está vacía)."""
        ...


# ----------------------------------------------------------------------------- avisos

PRIORITY_SAFETY = 0      # seguridad (caballo desbocado, jinete fuera del caballo)
PRIORITY_GAIT = 1        # aire (rompe el aire, se para)
PRIORITY_FIGURE = 2      # figura / recorrido (círculo, letra, transición)
PRIORITY_POSTURE = 3     # postura del jinete o del caballo


@dataclass
class Cue:
    t: float                 # reloj común en el que se decide
    key: str                 # identificador estable del catálogo, p. ej. "tronco_atras"
    text: str                # frase corta en español, lo que se dice (≤ 6 palabras)
    priority: int            # PRIORITY_*; menor = más urgente
    category: str            # "seguridad" | "aire" | "figura" | "jinete" | "caballo"
    evidence: dict = field(default_factory=dict)   # valores medidos que justifican el aviso
    t_wall: float = 0.0      # time.monotonic() en que se emitió (latencia imagen→aviso = t_wall - state.t_wall)


class CoachProto(Protocol):
    """Implementación: roca/live/coach.py, clase Coach(fps, ...)."""

    def update(self, state: LiveState) -> list[Cue]:
        """0 o 1 aviso por llamada. Respeta separación mínima, histéresis y prioridades."""
        ...


# ----------------------------------------------------------------------------- voz

@runtime_checkable
class Speaker(Protocol):
    """Implementaciones: roca/live/voice.py (MacSaySpeaker, WebSpeaker, NullSpeaker, MultiSpeaker)."""

    def say(self, cue: Cue) -> None:
        """No bloquea. Si está hablando, se queda sólo con el aviso pendiente más prioritario y reciente."""
        ...

    def close(self) -> None: ...


# ----------------------------------------------------------------------------- utilidades comunes

def nan_points(n: int, d: int = 3) -> np.ndarray:
    return np.full((n, d), np.nan)


def empty_state(t: float = 0.0, t_wall: float = 0.0) -> LiveState:
    return LiveState(t=t, t_wall=t_wall, X=nan_points(N_ALL), X_std=np.full(N_ALL, np.nan),
                     n_views=np.zeros(N_ALL, int), source=np.zeros(N_ALL, np.int8),
                     horse_xy=np.full(2, np.nan), horse_speed=float("nan"), heading=float("nan"))
