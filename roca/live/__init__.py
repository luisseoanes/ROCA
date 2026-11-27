"""Modo en vivo de ROCA: avisos por voz al jinete mientras se graba (docs/fabrica/ESPEC_TIEMPO_REAL.md).

Módulos (cada uno tiene un agente dueño, ver docs/fabrica/TAREAS.md):
    contracts.py  interfaces compartidas (no se cambia sin el integrador)
    sources.py    captura de N cámaras con reloj común + grabación      (roca-captura)
    detect.py     detección 2D rápida por cámara                         (roca-detector)
    filter.py     Kalman causal (sólo hacia delante)                     (roca-fusion)
    fusion.py     triangulación en vivo + respaldo con una cámara         (roca-fusion)
    metrics.py    métricas de doma en ventana deslizante                 (roca-avisos)
    catalog.py    catálogo de frases                                     (roca-avisos)
    coach.py      decide qué aviso dar y cuándo                          (roca-avisos)
    voice.py      voz local (say) y página para el móvil del jinete      (roca-voz)
    engine.py     une todo, registra y lanza el 3D al terminar           (roca-integrador)
"""
from .contracts import (ALL_KP, N_ALL, N_H, N_R, Cue, Detection2D, Frame, FrameSource, LiveDetector,  # noqa: F401
                        LiveState, Speaker, empty_state)
