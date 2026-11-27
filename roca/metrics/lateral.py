"""Controles de la hoja de seniors iniciados que no había: movimientos laterales, paso atrás, galope y cambios de pie,
círculos decrecientes, incurvación y tempo (ESPEC_AMATEUR §2.4). Todo en 3D, sobre la reconstrucción del caballo.

Ejes del caballo (vista cenital):
  * eje del cuerpo: grupa -> cruz (el `fwd` de kinematics.horse_frame);
  * dirección de avance: velocidad del centro del tronco, suavizada;
  * flexión lateral de cabeza y cuello: ángulo de cruz -> nuca frente al eje del cuerpo (+ = hacia la izquierda).
Ángulos en grados, positivos en sentido antihorario visto desde arriba (hacia la izquierda del caballo).

Referencias de juicio: Manual de jueces FEI 2025, p. 14 (paso atrás), p. 15 (cambio simple, incurvación en los
cambios de dirección), p. 17 (cesión a la pierna), p. 18 (travers), p. 9 (galope trocado).
"""
from __future__ import annotations

import numpy as np
from scipy.signal import savgol_filter

from ..core.skeleton import hidx
from ..reglas import umbrales as U
from .gait import _runs, detect_contacts
from .geometry import fit_circle


def _wrap_deg(a):
    return (np.asarray(a, float) + 180.0) % 360.0 - 180.0


def _r(x, n=1):
    return None if x is None or not np.isfinite(x) else round(float(x), n)


def ejes(H: np.ndarray, fps: float) -> dict:
    """Rumbo del cuerpo, del avance y del cuello, y velocidad, por fotograma (grados y m/s)."""
    from .kinematics import horse_frame
    fr = horse_frame(H, fps)
    vel = savgol_filter(fr["center"], int(fps * 0.6) | 1, 2, deriv=1, axis=0) * fps
    body = np.degrees(np.arctan2(fr["fwd"][:, 1], fr["fwd"][:, 0]))
    travel = np.degrees(np.arctan2(vel[:, 1], vel[:, 0]))
    neck = H[:, hidx("poll"), :2] - H[:, hidx("withers"), :2]
    neck_yaw = np.degrees(np.arctan2(neck[:, 1], neck[:, 0]))
    return {"center": fr["center"], "vel": vel, "speed": np.linalg.norm(vel, axis=1), "body_deg": body,
            "travel_deg": travel, "flex_deg": _wrap_deg(neck_yaw - body), "fwd": fr["fwd"]}


# ---------------------------------------------------------------------------------------------- cesión a la pierna
def cesion(E: dict, f0: int, f1: int, a, b, pierna: str) -> dict | None:
    """Cesión a la pierna en la diagonal a -> b (hoja de iniciados, ej. 4; Manual FEI, p. 17).

    "Ceder a la pierna izquierda" = la pierna izquierda empuja y el caballo se desplaza hacia la derecha, casi
    paralelo al lado largo, con la nuca ligeramente hacia la pierna que cede (la izquierda).
      eje_dev_deg      eje del cuerpo frente al lado largo (0 = paralelo; + = espaldas hacia la izquierda)
      cruce_deg        ángulo entre el avance y el eje (cuánto se desplaza de lado)
      lado             "L"/"R": hacia dónde se desplaza respecto a su eje
      despl_ratio      desplazamiento lateral medido / el de la figura (1 = llega a la letra)
      nuca_deg         flexión de la nuca hacia la pierna que cede (+ = correcto)
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    ab = b - a
    L = np.linalg.norm(ab)
    u = ab / L
    n = np.array([-u[1], u[0]])
    rel = E["center"][f0:f1] - a
    s = rel @ u / L
    lat = rel @ n
    sel = (s > 0.15) & (s < 0.85) & (np.abs(lat) < 2.5) & (E["speed"][f0:f1] > 0.5)
    if sel.sum() < 10:
        return None
    idx = np.arange(f0, f1)[sel]
    eje_ref = 0.0 if ab[0] >= 0 else 180.0                # lado largo en el sentido de la marcha
    eje_dev = _wrap_deg(E["body_deg"][idx] - eje_ref)
    cruce = _wrap_deg(E["travel_deg"][idx] - E["body_deg"][idx])
    lado = "L" if np.median(cruce) > 0 else "R"
    esperado = "R" if pierna == "L" else "L"
    c = E["center"][idx]
    along = np.array([np.cos(np.radians(eje_ref)), np.sin(np.radians(eje_ref))])
    perp = np.array([-along[1], along[0]])
    d = c[-1] - c[0]
    ratio_obs = abs(d @ perp) / max(abs(d @ along), 1e-6)
    ratio_exp = abs(ab @ perp) / max(abs(ab @ along), 1e-6)
    nuca = np.median(E["flex_deg"][idx]) * (1 if pierna == "L" else -1)
    return {"pierna": pierna, "n": int(sel.sum()),
            "eje_dev_deg": _r(np.median(eje_dev)), "eje_dev_abs_deg": _r(np.median(np.abs(eje_dev))),
            "cruce_deg": _r(np.median(np.abs(cruce))), "lado": lado, "lado_ok": lado == esperado,
            "despl_ratio": _r(ratio_obs / ratio_exp, 2), "nuca_deg": _r(nuca)}


# ---------------------------------------------------------------------------------------------- travers
def travers(E: dict, f0: int, f1: int, center, radio: float, dentro: str) -> dict | None:
    """Travers (grupa dentro) en un semicírculo (hoja de iniciados, ej. 14 y 17; Manual FEI, p. 18: ~35°).

      angulo_deg      ángulo del eje frente al avance, + = grupa hacia dentro de la curva (correcto)
      grupa_dentro    la grupa va hacia el lado pedido
      incurv_deg      flexión de cabeza y cuello hacia donde avanza (+ = correcta)
    """
    c = np.asarray(center, float)
    d = np.linalg.norm(E["center"][f0:f1] - c, axis=1)
    sel = (np.abs(d - radio) < max(1.5, 0.5 * radio)) & (E["speed"][f0:f1] > 0.8)
    if sel.sum() < 8:
        return None
    idx = np.arange(f0, f1)[sel]
    delta = _wrap_deg(E["body_deg"][idx] - E["travel_deg"][idx])   # + = espaldas a la izquierda, grupa a la derecha
    s = 1.0 if dentro == "R" else -1.0
    ang = np.median(delta) * s
    incurv = -np.median(E["flex_deg"][idx]) * s
    return {"dentro": dentro, "n": int(sel.sum()), "angulo_deg": _r(ang), "grupa_dentro": bool(ang > 0),
            "incurv_deg": _r(incurv)}


# ---------------------------------------------------------------------------------------------- paso atrás
def paso_atras(H: np.ndarray, E: dict, fps: float, f0: int, f1: int, contacts: dict | None = None) -> dict | None:
    """Paso atrás (hoja de iniciados, ej. 6; Manual FEI, p. 14: "los pasos se cuentan por cada anterior que retrocede").

    Tramo: la racha más larga en la ventana con la velocidad sobre el eje < -0,12 m/s durante al menos 0,5 s.
      pasos          número de levantamientos de un anterior que vuelve a apoyar > 5 cm más atrás
      distancia_m    retroceso del centro sobre el eje
      desvio_m       desviación lateral máxima de la línea recta
      giro_deg       giro del eje del cuerpo durante el paso atrás (torcido)
      cv_pct         regularidad: CV de los intervalos entre pasos
    """
    v_axis = np.sum(E["vel"][f0:f1] * E["fwd"][f0:f1, :2], axis=1)
    runs = [(a, b) for a, b in _runs(v_axis < -0.12) if b - a >= int(0.5 * fps)]
    if not runs:
        return None
    a, b = max(runs, key=lambda r: r[1] - r[0])
    pad = int(0.8 * fps)
    a, b = max(0, f0 + a - pad), min(len(H), f0 + b + pad)
    contacts = detect_contacts(H[a:b], fps) if contacts is None else {k: v[a:b] for k, v in contacts.items()}
    axis = E["fwd"][a:b, :2]
    onsets = []
    for leg in ("LF", "RF"):
        p = H[a:b, hidx(f"{leg}_hoof"), :2]
        for s0, s1 in _runs(~contacts[leg]):
            if s1 - s0 < int(0.08 * fps):
                continue
            mv = np.sum((p[s1 - 1] - p[s0]) * axis[s0])
            if mv < -0.05:                     # el casco vuelve a apoyar al menos 5 cm más atrás
                onsets.append(s0)
    onsets = sorted(onsets)
    c = E["center"][a:b]
    ax0 = axis[0] / (np.linalg.norm(axis[0]) + 1e-9)
    rel = c - c[0]
    along = rel @ ax0
    lat = rel @ np.array([-ax0[1], ax0[0]])
    giro = _wrap_deg(E["body_deg"][b - 1] - E["body_deg"][a])
    iv = np.diff(onsets) / fps
    cv = 100 * iv.std() / iv.mean() if len(iv) >= 2 else float("nan")
    return {"t0": _r(a / fps), "t1": _r(b / fps), "pasos": len(onsets), "distancia_m": _r(-along.min(), 2),
            "desvio_m": _r(np.max(np.abs(lat)), 2), "giro_deg": _r(giro), "cv_pct": _r(cv)}


# ---------------------------------------------------------------------------------------------- galope y cambios
def mano_pista(xy: np.ndarray) -> str | None:
    """Mano a la que se va en la pista ("L" = a izquierdas, antihorario) por el giro acumulado de la trayectoria."""
    if len(xy) < 5:
        return None
    d = np.diff(xy, axis=0)
    d = d[np.linalg.norm(d, axis=1) > 1e-4]
    if len(d) < 3:
        return None
    h = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    turn = np.degrees(h[-1] - h[0])
    return None if abs(turn) < 45 else ("L" if turn > 0 else "R")


def galope_trocado(labels: np.ndarray, xy: np.ndarray, f0: int, f1: int, pedido: str) -> dict:
    """Mano del galope y mano de la pista en la ventana. El trocado pedido por la hoja (ej. 13 y 16) no es un error:
    lo que se comprueba es que el galope vaya a la mano que pide la hoja (Manual FEI, p. 9: galope trocado)."""
    lab = labels[f0:f1]
    nl, nr = int(np.sum(lab == "canter_L")), int(np.sum(lab == "canter_R"))
    lead = None if nl + nr == 0 else ("canter_L" if nl >= nr else "canter_R")
    rein = mano_pista(xy[f0:f1])
    troc = None if lead is None or rein is None else (lead[-1] != rein)
    frac = None if nl + nr == 0 else round(100 * max(nl, nr) / (nl + nr), 1)
    return {"pedido": pedido, "lead": lead, "rein": rein, "trocado": troc, "lead_ok": lead == pedido,
            "pct_mano_mayoritaria": frac}


def cambios_pie(runs: list[dict], fps: float, f0: int, f1: int, max_simple_s: float = U.CAMBIO_SIMPLE_MAX_S,
                strides: list[dict] | None = None) -> list[dict]:
    """Cambios de mano del galope en [f0, f1): de una racha de galope a la de la otra mano.

      tipo "aire"    sin pasos de otro aire entre las dos rachas
      tipo "simple"  con trote o paso entre medias (Manual FEI, p. 15; iniciados admite los dos, Art. 17, 1.2)
    Si entre las dos rachas hay más de `max_simple_s` sin galope no se cuenta como cambio. Con `strides`, un solo
    tranco de trote o paso entre las rachas basta para "simple" (las rachas de un tranco se descartan como ruido).
    """
    can = [r for r in runs if r["gait"].startswith("canter") and r["f1"] > f0 and r["f0"] < f1]
    out = []
    for r0, r1 in zip(can[:-1], can[1:]):
        if r0["gait"] == r1["gait"]:
            continue
        mid = [r for r in runs if r["f0"] >= r0["f1"] - 1 and r["f1"] <= r1["f0"] + 1 and not r["gait"].startswith("canter")]
        gap = (r1["f0"] - r0["f1"]) / fps
        if gap > max_simple_s:
            continue
        via = {r["gait"] for r in mid}
        if strides is not None:
            via |= {st["gait"] for st in strides if st["f0"] >= r0["f1"] - 1 and st["f1"] <= r1["f0"] + 1
                    and st["gait"] in ("trot", "walk")}
        via = sorted(via)
        # instante del cambio como en gait.transitions: con hueco, medio tranco tras la racha anterior; sin hueco,
        # medio tranco antes del primer tranco clasificado con la mano nueva
        if r1["f0"] > r0["f1"] + 2:
            f = r0["f1"] + min((r1["f0"] - r0["f1"]) // 2, int(0.5 * r0.get("T_last", 0.6) * fps))
        else:
            f = max(r0["f0"], r1["f0"] - int(0.5 * r1.get("T_first", 0.6) * fps))
        out.append({"f": int(f), "t": round(f / fps, 1), "from": r0["gait"], "to": r1["gait"],
                    "tipo": "simple" if via else "aire", "via": via, "hueco_s": round(gap, 2)})
    return out


# ---------------------------------------------------------------------------------------------- círculos decrecientes
def circulos_decrecientes(E: dict, f0: int, f1: int, start_pt, radios, direction: str) -> dict | None:
    """Tres círculos seguidos con inicio y fin en el mismo punto, cada uno con 2 m menos de radio (iniciados, ej. 9 y
    11). Cada vuelta se corta por el giro del rumbo de avance (360° por vuelta) desde el primer paso por la letra."""
    xy = E["center"][f0:f1]
    d = np.linalg.norm(xy - np.asarray(start_pt), axis=1)
    near = np.where(d < 3.0)[0]
    if len(near) == 0:
        return None
    e = near[0]
    while e + 1 < len(d) and d[e + 1] < 3.0:
        e += 1
    i0 = near[0] + int(np.argmin(d[near[0]:e + 1]))
    h = np.unwrap(np.radians(E["travel_deg"][f0 + i0:f1]))
    turn = np.degrees(h - h[0]) * (1 if direction == "L" else -1)
    circles = []
    k0 = 0
    for k in range(len(radios)):
        hit = np.where(turn >= 360.0 * (k + 1) - 5)[0]
        if not len(hit):
            break
        k1 = int(hit[0])
        seg = xy[i0 + k0:i0 + k1 + 1]
        cen, r, rms = fit_circle(seg)
        circles.append({"diameter_m": round(2 * r, 2), "expected_m": 2 * radios[k],
                        "diam_err_pct": round(100 * (r - radios[k]) / radios[k], 1),
                        "center": [round(float(cen[0]), 2), round(float(cen[1]), 2)], "roundness_rms_m": round(rms, 2)})
        k0 = k1
    rr = [c["diameter_m"] / 2 for c in circles]
    return {"vueltas": len(circles), "esperadas": len(radios), "circulos": circles,
            "decrementos_m": [round(a - b, 2) for a, b in zip(rr[:-1], rr[1:])],
            "giro_total_deg": _r(float(turn.max()) if len(turn) else 0.0, 0)}


# ---------------------------------------------------------------------------------------------- incurvación y tempo
def incurvacion(E: dict, sel, tol_deg: float = U.INCURVACION_TOL_DEG) -> dict | None:
    """Flexión lateral de cabeza y cuello frente a la curva de la trayectoria (Manual FEI, p. 15). "dentro" si la
    cabeza va hacia el lado al que se gira, "contra" si va hacia fuera, "recta" si casi no hay flexión."""
    idx = np.arange(len(E["center"]))[sel]
    if len(idx) < 10:
        return None
    h = np.unwrap(np.radians(E["travel_deg"][idx]))
    turn = np.sign(h[-1] - h[0])
    if turn == 0:
        return None
    flex_in = float(np.median(E["flex_deg"][idx]) * turn)
    clase = "dentro" if flex_in > tol_deg else "contra" if flex_in < -tol_deg else "recta"
    return {"flex_dentro_deg": round(flex_in, 1), "clase": clase, "giro": "L" if turn > 0 else "R"}


def tempo(strides: list[dict], gait: str, ref_hz: float | None = None) -> dict | None:
    """Frecuencia del tranco y regularidad de un aire (CV robusto), frente a la referencia del propio caballo
    (prisa si la frecuencia sube, falta de actividad si baja; nota de conjunto A)."""
    T = np.array([s["T"] for s in strides if s["gait"] == gait])
    if len(T) < 3:
        return None
    med = float(np.median(T))
    cv = 100 * 1.4826 * float(np.median(np.abs(T - med))) / med
    hz = 1.0 / med
    out = {"gait": gait, "n": int(len(T)), "freq_hz": round(hz, 3), "cv_pct": round(cv, 1)}
    if ref_hz:
        r = hz / ref_hz
        out.update({"ref_hz": round(ref_hz, 3), "ratio": round(r, 3),
                    "tempo": "prisa" if r > 1 + U.TEMPO_TOL_PCT / 100 else
                    "falta de actividad" if r < 1 - U.TEMPO_TOL_PCT / 100 else "bien"})
    return out
