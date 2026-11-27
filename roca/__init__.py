"""ROCA: captura 3D multicámara de caballo y jinete, avisos de doma en vivo y puntuación asistida.

Subpaquetes:
    roca.core       geometría y base: pista, cámara, calibración, triangulación, suavizado, esqueleto, vídeo
    roca.detectors  detectores 2D de caballo y jinete
    roca.metrics    métricas de doma sobre la reconstrucción 3D
    roca.offline    análisis de después: sesión, pipeline, análisis, nota, informe, consejos, hoja de ejercicios
    roca.live       modo en vivo: captura, detección rápida, fusión causal, avisos y voz
    roca.data       datos y entrenamiento: PFERD, etiquetado, multivista, generador sintético

Sistema de coordenadas de pista (metros):
    x: a lo largo del lado largo, A (x=0) -> C (x=40)
    y: transversal, línea central en y=0, positivo hacia el lado K-E-H
    z: vertical hacia arriba, suelo en z=0
"""
import importlib
import importlib.abc
import importlib.util
import sys

__version__ = "0.2.0"

# Compatibilidad con las rutas anteriores a la reorganización (27-11-2026): `roca.triangulation` sigue funcionando y
# devuelve el MISMO módulo que `roca.core.triangulation` (también sus nombres privados). El código nuevo debe usar
# las rutas nuevas; esto es solo para scripts y cuadernos antiguos.
_MOVED = {
    **{m: "core" for m in ("arena", "camera", "calibration", "triangulation", "smoothing", "skeleton", "video")},
    **{m: "offline" for m in ("session", "pipeline", "analysis", "segmentation", "scoring", "report", "advice",
                              "free_session", "protocol")},
    **{m: "data" for m in ("pferd", "dlc_io", "labeling", "multiview", "synth")},
}


class _RutaAntigua(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname, path=None, target=None):
        head, _, tail = fullname.partition(".")
        if head != "roca" or "." in tail or tail not in _MOVED:
            return None
        return importlib.util.spec_from_loader(fullname, self)

    def create_module(self, spec):
        nuevo = importlib.import_module(f"roca.{_MOVED[spec.name.split('.')[1]]}.{spec.name.split('.')[1]}")
        sys.modules[spec.name] = nuevo
        return nuevo

    def exec_module(self, module):
        pass


if not any(isinstance(f, _RutaAntigua) for f in sys.meta_path):
    sys.meta_path.append(_RutaAntigua())
