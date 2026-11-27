"""Sesión libre: análisis e "informe sin nota" cuando la trayectoria no sigue la reprise.

La mayoría de las clases que graba el modo en vivo son entrenamientos libres (slalom, círculos sueltos, trabajo
de aires), no la reprise de `roca/offline/protocol.py`. Con ellas `roca.offline.segmentation.segment` no encuentra los ejercicios y
`analysis.analyze` falla, y antes se perdía todo (ni reconstrucción ni informe). Aquí se calcula lo que no depende
de los ejercicios (aires, velocidades, transiciones, nuca, jinete y caídas en toda la sesión) con las mismas
funciones de `roca.metrics` que `analyze`, y una "nota" vacía con la forma que espera el informe web: un único
"ejercicio" que ocupa toda la sesión, sin puntos, y el motivo en `not_evaluable` y en `meta`.

Sin datos 3D suficientes (grabación corta, cámaras mal orientadas: el caballo casi nunca se reconstruye) ni siquiera
eso se puede calcular: `analyze_empty` da un análisis vacío con la misma forma, para que haya informe con la línea de
tiempo y los avisos dados en vivo, y el motivo (VERIFICACION F11).
"""
from __future__ import annotations

import numpy as np

from .analysis import _fam, _leg, _nm, _nsd, _r
from ..metrics import events as EV
from ..metrics import gait as G
from ..metrics import kinematics as KIN
from ..metrics import posture as POS
from ..core.skeleton import RIDER_KP, hidx

FREE_TEXT = "Sesión libre: no se ha reconocido la reprise"
EMPTY_TEXT = "Sin datos 3D suficientes"
# Fracción mínima de frames con el tronco del caballo reconstruido para analizar (aires, velocidad, postura). Con
# menos, los filtros de velocidad (Savitzky-Golay de 1 s) no tienen tramos seguidos y las métricas no significan
# nada; el 10 % es el que propuso la verificación (F11) y en una clase normal se supera con mucho (12-11: 20-60 %).
MIN_COBERTURA_CABALLO = 0.10


def horse_coverage(H: np.ndarray) -> float:
    """Fracción de frames con algún punto del tronco del caballo (cruz, dorso, grupa, pecho) reconstruido."""
    if len(H) == 0:
        return 0.0
    torso = [hidx(n) for n in ("withers", "mid_back", "croup", "chest")]
    return float(np.isfinite(H[:, torso, 0]).any(axis=1).mean())


def analyze_empty(H: np.ndarray, R: np.ndarray, fps: float, reason: str = "", categoria: str | None = None) -> dict:
    """Análisis vacío con la forma de `analyze_free`: series sin datos, sin aires ni eventos."""
    F = len(H)
    nan = np.full(F, np.nan)
    whole = {"n": 1, "f0": 0, "f1": F, "t0": 0.0, "t1": _r(F / fps, 1), "checks": [], "regularity": {}, "hnp": {},
             "rider": {}, "speed_mean": None}
    return {
        "fps": fps, "n_frames": int(F), "duration_s": _r(F / fps, 1), "movements": [whole], "by_gait": {},
        "events": {"caress": [], "two_hands": [], "fall": []}, "rider_present": False, "transitions": [],
        "strides": [],
        "series": {"labels": ["unknown"] * F, "speed": nan, "hnp": nan, "lean": nan, "bounce": nan, "hand": nan,
                   "heel": nan, "leg_offset": nan, "xy": np.full((F, 2), np.nan)},
        "segments": [], "free": True, "empty": True, "free_reason": reason, "categoria": categoria,
    }


def analyze_free(H: np.ndarray, R: np.ndarray, fps: float, reason: str = "", categoria: str | None = None) -> dict:
    """Como `analysis.analyze`, sin segmentar en ejercicios. `movements` lleva un único tramo con toda la sesión
    (sin comprobaciones) para que el informe pueda situarse en la línea de tiempo."""
    fr = KIN.horse_frame(H, fps)
    xy, speed, fwd = fr["center"], fr["speed"], fr["fwd"]
    contacts = G.detect_contacts(H, fps)
    strides = G.classify_strides(contacts, speed, fps)
    labels = G.frame_labels(strides, speed, fps)
    halts = G.detect_halts(speed, fps)
    runs = G.gait_runs(strides, halts)
    trans = G.transitions(runs, fps, speed)
    hnp = POS.hnp_angle(H, fwd)
    rider = POS.rider_posture(R, H, fwd, fps)
    caress = EV.detect_caress(R, H, fwd, fps)
    two_hands = EV.detect_two_hands(R, fps)
    F = len(xy)
    hips_seen = np.isfinite(R[:, [RIDER_KP.index("L_hip"), RIDER_KP.index("R_hip")], 0]).any(axis=1)
    rider_present = bool(hips_seen.mean() > 0.05)
    falls = EV.detect_fall(R, H, fps, 0, F) if rider_present else []
    fam = np.array([_fam(g) for g in labels])
    by_gait = {}
    for g in ("walk", "trot", "canter"):
        m = fam == g
        if m.sum() < fps:
            continue
        by_gait[g] = {
            "seconds": _r(m.sum() / fps, 1),
            "speed_mean": _r(speed[m].mean(), 2),
            "hnp": POS.hnp_summary(hnp["nasal_deg"][m]),
            "rider_lean_deg": _nm(rider["lean_deg"][m]),
            "rider_bounce_cm": _nsd(rider["bounce_m"][m], 100),
            "hand_jitter_cm": _nm(rider["hand_jitter_m"][m], 100),
            **{f"rider_{k}": v for k, v in _leg(rider, m).items()},
        }
    whole = {"n": 1, "f0": 0, "f1": F, "t0": 0.0, "t1": _r(F / fps, 1), "checks": [], "regularity": {},
             "hnp": POS.hnp_summary(hnp["nasal_deg"]),
             "rider": {"lean_mean_deg": _nm(rider["lean_deg"]), "bounce_std_cm": _nsd(rider["bounce_m"], 100),
                       "hand_jitter_cm": _nm(rider["hand_jitter_m"], 100), **_leg(rider, slice(0, F))},
             "speed_mean": _r(np.nanmean(speed), 2) if np.isfinite(speed).any() else None}
    return {
        "fps": fps, "n_frames": int(F), "duration_s": _r(F / fps, 1),
        "movements": [whole], "by_gait": by_gait,
        "events": {"caress": [{**e, "t": _r(e["f0"] / fps, 1)} for e in caress],
                   "two_hands": [{**e, "t": _r(e["f0"] / fps, 1)} for e in two_hands],
                   "fall": [{**e, "t": _r(e["f0"] / fps, 1)} for e in falls]},
        "rider_present": rider_present,
        "transitions": [{**t, "t": _r(t["f"] / fps, 1)} for t in trans],
        "strides": strides,
        "series": {"labels": labels, "speed": speed, "hnp": hnp["nasal_deg"], "lean": rider["lean_deg"],
                   "bounce": rider["bounce_m"], "hand": rider["hand_jitter_m"], "heel": rider["heel_down_deg"],
                   "leg_offset": rider["leg_offset_m"], "xy": xy},
        "segments": [],
        "free": True, "free_reason": reason, "categoria": categoria,
    }


def free_score(analysis: dict) -> dict:
    """"Nota" vacía con la forma de `scoring.score`: sin puntos ni porcentaje (None), el motivo en `not_evaluable`.
    Caídas y jinete no visible sí se señalan (`elimination` vacío: sin reprise no hay prueba que eliminar)."""
    mv = analysis["movements"][0]
    falls = analysis["events"].get("fall", [])
    review = [{"t": e["t"], "reason": "Posible caída del jinete" if e["kind"] == "fall" else
               "Jinete no visible: posible caída",
               "evidence": f"Durante {e['dur_s']} s el jinete no está sobre el caballo en la reconstrucción 3D. "
                           "Revisar el vídeo."} for e in falls]
    why = analysis.get("free_reason") or "la trayectoria no sigue la hoja de la reprise"
    empty = bool(analysis.get("empty"))
    ne = ({"reason": EMPTY_TEXT, "why": f"{why}. Sin análisis de aires, figura ni postura: se muestran la línea de "
                                        "tiempo y los avisos dados en vivo."} if empty else
          {"reason": "Nota de la reprise", "why": f"No se ha reconocido la reprise ({why}): se muestran el 3D, los "
                                                  "aires y la postura, sin nota."})
    return {
        "categoria": analysis.get("categoria"), "empty": empty,
        "movements": [{"n": 1, "letters": "Libre", "text": EMPTY_TEXT if empty else FREE_TEXT, "directives": "",
                       "coef": 0, "base": None,
                       "note": None, "deductions": [], "capped": False, "t0": mv["t0"], "t1": mv["t1"]}],
        "collective": [], "penalties": [],
        "not_evaluable": [ne],
        "disqualified": False, "disqualification_events": [], "eliminated": False, "elimination": [],
        "review": review, "gross": None, "penalty_pts": 0, "total": None, "max": 0, "percent": None,
        "free": True,
    }
