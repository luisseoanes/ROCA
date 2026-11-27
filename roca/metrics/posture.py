"""Postura: posición cabeza-cuello (HNP) del caballo y posición del jinete.

HNP: ángulo del plano nasal (nuca -> nariz) respecto a la vertical, en el plano
sagital del caballo. Convención de este módulo: positivo = POR DELANTE de la
vertical, negativo = DETRÁS de la vertical (BV). Los artículos de la carpeta
usan el signo opuesto (positivo = detrás); el informe lo explicita en texto.
Categorías (Kienapfel et al. 2014): por delante / hasta 10° detrás / >10° detrás.
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy.ndimage import uniform_filter1d

from ..core.skeleton import hidx, ridx


def hnp_angle(H: np.ndarray, fwd: np.ndarray) -> dict:
    poll = H[:, hidx("poll")]
    nose = H[:, hidx("nose")]
    withers = H[:, hidx("withers")]
    n = nose - poll
    ang = np.degrees(np.arctan2(np.sum(n * fwd, axis=1), -n[:, 2]))
    neck = poll - withers
    neck_elev = np.degrees(np.arctan2(neck[:, 2], np.sum(neck * fwd, axis=1)))
    poll_height = poll[:, 2]
    return {"nasal_deg": ang, "neck_elev_deg": neck_elev, "poll_height_m": poll_height}


def hnp_summary(ang: np.ndarray) -> dict:
    a = ang[~np.isnan(ang)]
    if len(a) == 0:
        return {}
    return {
        "mean_deg": round(float(np.mean(a)), 1),
        "min_deg": round(float(np.min(a)), 1),
        "pct_behind": round(float(np.mean(a < 0) * 100), 1),
        "pct_behind10": round(float(np.mean(a < -10) * 100), 1),
    }


def _band(x: np.ndarray, fps: float, hp_s: float) -> np.ndarray:
    """Paso banda por medias móviles (paso bajo 0,1 s menos la tendencia de `hp_s` s) sobre el eje 0.

    Los huecos (NaN) se rellenan por interpolación lineal antes de filtrar y se devuelven como NaN:
    rellenarlos con 0 metería un escalón falso (p. ej. 0,5 m en la mano) que el filtro convierte en
    "movimiento parásito" durante ±hp_s/2 alrededor de cada hueco.
    """
    x = np.asarray(x, float)
    x2 = x.reshape(len(x), -1).copy()
    bad = ~np.isfinite(x2)
    t = np.arange(len(x2))
    for k in range(x2.shape[1]):
        b = bad[:, k]
        if b.all():
            continue
        if b.any():
            x2[b, k] = np.interp(t[b], t[~b], x2[~b, k])
    lp = uniform_filter1d(np.nan_to_num(x2), max(1, int(0.1 * fps)), axis=0)
    out = lp - uniform_filter1d(lp, max(1, int(hp_s * fps)), axis=0)
    out[bad] = np.nan
    return out.reshape(x.shape)


def rider_posture(R: np.ndarray, H: np.ndarray, fwd: np.ndarray, fps: float) -> dict:
    pelvis = (R[:, ridx("L_hip")] + R[:, ridx("R_hip")]) / 2
    neck = R[:, ridx("neck")]
    tr = neck - pelvis
    lean = np.degrees(np.arctan2(np.sum(tr * fwd, axis=1), tr[:, 2]))
    # rebote: movimiento vertical de la pelvis del jinete relativo al dorso del caballo
    # banda ~1-8 Hz: quita la deriva lenta y el ruido de reconstrucción de alta frecuencia
    bounce = _band(pelvis[:, 2] - H[:, hidx("mid_back"), 2], fps, 1.0)
    # estabilidad de la mano de las riendas respecto a la cruz (marco del caballo)
    hand_jit = np.linalg.norm(_band(R[:, ridx("L_hand")] - H[:, hidx("withers")], fps, 1.5), axis=1)
    out = {"lean_deg": lean, "bounce_m": bounce, "hand_jitter_m": hand_jit}
    out.update(rider_leg_and_hands(R, H, fwd, fps))
    return out


def _side_mean(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Media de izquierda y derecha ignorando el lado que falte."""
    s = np.stack([a, b])
    n = np.isfinite(s).sum(axis=0)
    return np.where(n > 0, np.nansum(s, axis=0) / np.maximum(n, 1), np.nan)


def rider_leg_and_hands(R: np.ndarray, H: np.ndarray, fwd: np.ndarray, fps: float) -> dict:
    """Pierna, pie y manos del jinete (requiere talón y punta: detector de cuerpo completo).

    heel_down_deg   ángulo talón -> punta sobre la horizontal: + talón más bajo que la punta (correcto),
                    - talón subido. Media de los dos pies.
    leg_offset_m    posición del talón respecto a la cadera en la dirección de avance: ≈ 0 talón bajo la
                    cadera (línea clásica hombro-cadera-talón), + pierna adelantada ("silla"), - atrasada.
    alignment_m     desviación media de oreja, hombro y talón respecto a la vertical de la cadera.
    hands_level_m   diferencia de altura entre las dos manos.
    leg_jitter_m    movimiento parásito del talón respecto a la cruz (como el de la mano), 1-8 Hz.
    Las series valen NaN donde faltan los puntos (p. ej. detector COCO-17 sin pies).
    """
    def p(name):
        return R[:, ridx(name)]

    def horiz(v):
        return np.linalg.norm(v[:, :2], axis=1)

    heel_deg = []
    for s in ("L", "R"):
        d = p(f"{s}_toe") - p(f"{s}_heel")
        with np.errstate(invalid="ignore"):
            heel_deg.append(np.degrees(np.arctan2(d[:, 2], horiz(d))))
    hip = _side_mean(p("L_hip").T, p("R_hip").T).T
    sh = _side_mean(p("L_shoulder").T, p("R_shoulder").T).T
    heel = _side_mean(p("L_heel").T, p("R_heel").T).T
    along = lambda v: np.sum(v * fwd, axis=1)  # noqa: E731
    leg_off = along(heel - hip)
    with warnings.catch_warnings():  # frames sin ningún punto -> NaN sin aviso
        warnings.simplefilter("ignore", RuntimeWarning)
        align = np.nanmean(np.abs(np.stack([along(p("head") - hip), along(sh - hip), leg_off])), axis=0)
    align[~np.isfinite(leg_off)] = np.nan  # sin talón no hay línea completa
    hands_level = np.abs(p("L_hand")[:, 2] - p("R_hand")[:, 2])
    rel = heel - H[:, hidx("withers")]
    if np.isfinite(rel).all(axis=1).sum() > int(2 * fps):
        leg_jit = np.linalg.norm(_band(rel, fps, 1.5), axis=1)
    else:
        leg_jit = np.full(len(R), np.nan)
    return {"heel_down_deg": _side_mean(*heel_deg), "leg_offset_m": leg_off, "alignment_m": align,
            "hands_level_m": hands_level, "leg_jitter_m": leg_jit}


def window_std(x: np.ndarray, fps: float) -> np.ndarray:
    """Desviación típica móvil (1 s)."""
    m = uniform_filter1d(x, int(fps))
    m2 = uniform_filter1d(x * x, int(fps))
    return np.sqrt(np.clip(m2 - m * m, 0, None))
