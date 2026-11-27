"""Eventos sancionables detectables con visión (Art. 19 del reglamento).

* Acariciar al caballo por delante de las riendas (-5 puntos en doma).
* Uso de la mano derecha en las riendas (descalificación > 3 s, senior domados).
* Arrear con la voz / chasquidos (-2): requiere AUDIO; no evaluable sólo con vídeo.
* Caída del jinete: eliminación (detect_fall, en 3D con todas las cámaras).
"""
from __future__ import annotations

import numpy as np

from ..core.skeleton import hidx, ridx
from .gait import _runs


def _dist_point_segment(p, a, b):
    ab = b - a
    t = np.clip(np.sum((p - a) * ab, axis=1) / (np.sum(ab * ab, axis=1) + 1e-9), 0, 1)
    proj = a + t[:, None] * ab
    return np.linalg.norm(p - proj, axis=1)


def detect_caress(R: np.ndarray, H: np.ndarray, fwd: np.ndarray, fps: float, thr: float = 0.16, min_s: float = 0.4) -> list[dict]:
    rh = R[:, ridx("R_hand")]
    lh = R[:, ridx("L_hand")]
    d = _dist_point_segment(rh, H[:, hidx("withers")], H[:, hidx("poll")])
    ahead = np.sum((rh - lh) * fwd, axis=1) > 0.05
    m = np.nan_to_num(d, nan=9) < thr
    m &= ahead
    ev = []
    for a, b in _runs(m):
        if b - a >= int(min_s * fps):
            ev.append({"f0": int(a), "f1": int(b), "dur_s": round((b - a) / fps, 2), "min_dist_m": round(float(np.nanmin(d[a:b])), 2)})
    return ev


def detect_two_hands(R: np.ndarray, fps: float, thr: float = 0.10, max_s: float = 3.0) -> list[dict]:
    """Mano derecha junto a la izquierda (sobre las riendas) de forma prolongada."""
    d = np.linalg.norm(R[:, ridx("R_hand")] - R[:, ridx("L_hand")], axis=1)
    ev = []
    for a, b in _runs(np.nan_to_num(d, nan=9) < thr):
        dur = (b - a) / fps
        if dur >= 0.5:
            ev.append({"f0": int(a), "f1": int(b), "dur_s": round(dur, 2), "disqualifying": dur > max_s})
    return ev


def detect_fall(R: np.ndarray, H: np.ndarray, fps: float, f0: int = 0, f1: int | None = None,
                min_off_s: float = 1.0, min_lost_s: float = 2.0, max_drop_m: float = 0.35, max_horiz_m: float = 1.0) -> list[dict]:
    """Caída del jinete (eliminación) a partir de la reconstrucción 3D de todas las cámaras.

    Montado: caderas a menos de `max_drop_m` por debajo de la cruz y a menos de `max_horiz_m` en horizontal del
    centro del dorso. Sólo cuenta después de que el jinete haya ido montado al menos 1 s, y dentro de [f0, f1).
      kind "fall"        caderas fuera del caballo >= min_off_s: caída vista en 3D (jinete en el suelo, de pie
                         junto al caballo...). Evidencia directa.
      kind "rider_lost"  jinete no reconstruido en ninguna pareja de cámaras >= min_lost_s con el caballo a la
                         vista: posible caída sin evidencia directa (o fallo del detector). Requiere revisión.
    """
    F = len(R)
    f1 = F if f1 is None else min(F, f1)
    hips = np.stack([R[:, ridx("L_hip")], R[:, ridx("R_hip")]])
    n = np.isfinite(hips[..., 0]).sum(axis=0)
    pelvis = np.where(n[:, None] > 0, np.nansum(hips, axis=0) / np.maximum(n, 1)[:, None], np.nan)
    withers, back = H[:, hidx("withers")], H[:, hidx("mid_back")]
    horse_ok = np.isfinite(withers[:, 0]) & np.isfinite(back[:, 0])
    rider_ok = np.isfinite(pelvis[:, 0])
    with np.errstate(invalid="ignore"):
        drop = withers[:, 2] - pelvis[:, 2]
        horiz = np.linalg.norm(pelvis[:, :2] - back[:, :2], axis=1)
    mounted = rider_ok & horse_ok & (drop < max_drop_m) & (horiz < max_horiz_m)
    cum = np.cumsum(mounted)
    if cum[-1] < fps:
        return []  # nunca hubo un jinete montado (sesión sin jinete)
    start = max(f0, int(np.argmax(cum >= int(fps))))
    win = np.zeros(F, bool)
    win[start:f1] = True
    off = rider_ok & horse_ok & ~mounted & win
    lost = ~rider_ok & horse_ok & win
    ev = []
    for a, b in _runs(off):
        if b - a >= int(min_off_s * fps):
            ev.append({"kind": "fall", "f0": int(a), "f1": int(b), "dur_s": round((b - a) / fps, 2),
                       "hip_height_m": round(float(np.nanmin(pelvis[a:b, 2])), 2),
                       "drop_m": round(float(np.nanmax(drop[a:b])), 2), "dist_m": round(float(np.nanmax(horiz[a:b])), 2)})
    for a, b in _runs(lost):
        if b - a >= int(min_lost_s * fps) and not any(e["f0"] <= b and a <= e["f1"] for e in ev):
            ev.append({"kind": "rider_lost", "f0": int(a), "f1": int(b), "dur_s": round((b - a) / fps, 2)})
    return sorted(ev, key=lambda e: e["f0"])
