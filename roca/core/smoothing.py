"""Suavizado temporal con incertidumbre: filtro de Kalman + suavizador RTS sobre los puntos 3D.

Alternativa al Butterworth de `triangulation.fill_and_smooth`. Inspirado en el Ensemble Kalman
Smoother (EKS) de Lightning Pose (Biderman et al., Nature Methods 2024), con dos diferencias:
  * la incertidumbre de cada observación no sale de un conjunto de modelos sino de la propia
    triangulación (error de reproyección, número de cámaras inlier y distancia a las cámaras);
  * trabaja directamente en 3D, donde el modelo de movimiento es físico (m, m/s, m/s²).

Ventajas frente al paso bajo:
  * pesa cada observación según su fiabilidad (un punto visto por 2 cámaras con 9 px de
    reproyección cuenta menos que uno visto por 5 con 1 px);
  * rechaza saltos imposibles (puerta de innovación) en lugar de suavizarlos;
  * rellena huecos con una predicción física y da la varianza posterior de cada punto, que
    sirve como confianza en el informe y para elegir qué frames etiquetar.

Modelo por coordenada: velocidad constante con aceleración aleatoria (ruido blanco de
densidad espectral q, m²/s³). q alto = el punto puede acelerar mucho (cascos); q bajo = se
mueve suave (tronco). Los valores por defecto son un punto de partida a ajustar con PFERD
(scripts/validate_pferd.py --smoother kalman --q-scale ...).
"""
from __future__ import annotations

import numpy as np

# densidad espectral de la aceleración (m²/s³) por tipo de punto; se busca por subcadena del nombre
DEFAULT_Q = [
    ("hoof", 400.0), ("fetlock", 300.0), ("toe", 60.0), ("heel", 60.0), ("ankle", 60.0),
    ("knee", 120.0), ("hock", 120.0), ("hand", 40.0), ("elbow", 30.0),
    ("nose", 40.0), ("eye", 25.0), ("poll", 25.0), ("throat", 25.0), ("head", 20.0),
    ("tail_tip", 80.0), ("tail_base", 15.0),
]
DEFAULT_Q_OTHER = 12.0  # tronco del caballo, hombros, caderas, cuello del jinete


def q_for_names(names: list[str], scale: float = 1.0, table=DEFAULT_Q, other: float = DEFAULT_Q_OTHER) -> np.ndarray:
    out = []
    for n in names:
        q = next((v for k, v in table if k in n), other)
        out.append(q * scale)
    return np.asarray(out, float)


def observation_sigma(X: np.ndarray, reproj_px: np.ndarray, n_inliers: np.ndarray, rig: list,
                      floor_px: float = 1.5) -> np.ndarray:
    """Desviación típica (m) de cada punto triangulado.

    sigma ≈ error_px · profundidad / focal / sqrt(n_vistas): el error en píxeles llevado a metros a la
    distancia de las cámaras, reducido por el número de vistas que coinciden.
    X (F,J,3), reproj_px (F,J), n_inliers (F,J) -> (F,J) (NaN donde X es NaN).
    """
    depths = []
    for cam in rig:
        z = X @ cam.R[2] + cam.t[2]  # profundidad en esa cámara
        depths.append(z / cam.K[0, 0])
    m_per_px = np.nanmean(np.abs(np.stack(depths)), axis=0)  # (F,J)
    e = np.maximum(np.nan_to_num(reproj_px, nan=floor_px), floor_px)
    n = np.maximum(n_inliers, 1)
    sig = e * m_per_px / np.sqrt(n)
    sig[np.isnan(X[..., 0])] = np.nan
    return sig


def kf_q(qn: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Covarianza del ruido de proceso del modelo de velocidad constante en un paso dt: Q11, Q12, Q22."""
    return qn * dt ** 3 / 3, qn * dt ** 2 / 2, qn * dt


def kf_predict(p, v, a, b, c, dt, Q11, Q12, Q22):
    """Paso de predicción por serie: x = A x; P = A P Aᵀ + Q, con A = [[1, dt], [0, 1]].

    Estado [p, v] y covarianza simétrica [[a, b], [b, c]], todo vectores (N,). Compartido por `kalman_smooth`
    (pasada hacia delante) y por el filtro causal del modo en vivo (`roca/live/filter.py`).
    """
    return p + dt * v, v, a + 2 * dt * b + dt * dt * c + Q11, b + dt * c + Q12, c + Q22


def kf_update(p, v, a, b, c, obs, r, started, n_rej, gate, max_rej, init_var_v):
    """Paso de corrección por serie con puerta de innovación y (re)inicio de las series.

    Una serie empieza en su primera observación, y se reinicia si lleva `max_rej` observaciones seguidas
    rechazadas (la pista se ha perdido y el estado viejo ya no sirve). obs, r (N,) observación y varianza (NaN = no hay).
    Devuelve (p, v, a, b, c, started, n_rej, out) con out = observaciones descartadas como atípicas.
    """
    has = ~np.isnan(obs) & ~np.isnan(r)
    new = has & (~started | (n_rej >= max_rej))
    n_rej = np.where(new, 0, n_rej)
    p = np.where(new, obs, p)
    v = np.where(new, 0.0, v)
    a = np.where(new, r, a)
    b = np.where(new, 0.0, b)
    c = np.where(new, init_var_v, c)
    started = started | new
    upd = has & ~new
    S = a + r
    with np.errstate(invalid="ignore", divide="ignore"):
        innov = obs - p
        out = upd & (innov * innov > gate * gate * S)
        upd &= ~out
        k1, k2 = a / S, b / S
    n_rej = np.where(out, n_rej + 1, np.where(upd, 0, n_rej))
    p = np.where(upd, p + k1 * innov, p)
    v = np.where(upd, v + k2 * innov, v)
    a_n = np.where(upd, (1 - k1) * a, a)
    b_n = np.where(upd, (1 - k1) * b, b)
    c_n = np.where(upd, c - k2 * b, c)
    return p, v, a_n, b_n, c_n, started, n_rej, out


def kalman_smooth(Y: np.ndarray, sigma: np.ndarray, fps: float, q: np.ndarray,
                  gate: float = 5.0, max_gap_s: float = 0.6, init_var_v: float = 25.0) -> dict:
    """Kalman + RTS, vectorizado sobre todos los puntos y ejes.

    Y (F,J,D) observaciones con NaN; sigma (F,J) desviación típica (m) de cada observación;
    q (J,) densidad espectral de la aceleración. gate: número de desviaciones de la innovación
    a partir del cual la observación se descarta como atípica.
    Devuelve {"X": (F,J,D) suavizado (NaN en huecos > max_gap_s), "var": (F,J) varianza posterior
    media por eje (m²), "rejected": (F,J) bool observaciones descartadas}.
    """
    F, J, D = Y.shape
    dt = 1.0 / fps
    N = J * D
    y = Y.reshape(F, N)
    r = np.repeat(np.asarray(sigma, float) ** 2, D, axis=1)  # (F,N)
    qn = np.repeat(np.asarray(q, float), D)  # (N,)
    Q11, Q12, Q22 = kf_q(qn, dt)

    # estado [p, v] y covarianza simétrica [[a, b], [b, c]] por serie
    p = np.full(N, np.nan)
    v = np.zeros(N)
    a = np.full(N, np.inf)
    b = np.zeros(N)
    c = np.full(N, init_var_v)
    started = np.zeros(N, bool)
    n_rej = np.zeros(N, int)
    max_rej = max(2, int(0.2 * fps))  # tras 0,2 s rechazando todo, la pista se ha perdido: reiniciar

    Pp = np.empty((F, 2, N))   # predicción
    Cp = np.empty((F, 3, N))
    Pf = np.empty((F, 2, N))   # filtrado
    Cf = np.empty((F, 3, N))
    rejected = np.zeros((F, N), bool)

    err_fwd = np.seterr(invalid="ignore", over="ignore")
    for f in range(F):
        # predicción (x = A x; P = A P Aᵀ + Q), A = [[1, dt], [0, 1]]
        if f > 0:
            p, v, a, b, c = kf_predict(p, v, a, b, c, dt, Q11, Q12, Q22)
        Pp[f, 0], Pp[f, 1] = p, v
        Cp[f, 0], Cp[f, 1], Cp[f, 2] = a, b, c
        p, v, a, b, c, started, n_rej, out = kf_update(p, v, a, b, c, y[f], r[f], started, n_rej,
                                                      gate, max_rej, init_var_v)
        rejected[f] = out
        Pf[f, 0], Pf[f, 1] = p, v
        Cf[f, 0], Cf[f, 1], Cf[f, 2] = a, b, c
    np.seterr(**err_fwd)

    # RTS hacia atrás: G = Pf Aᵀ Pp⁻¹ (antes de la 1ª observación de una serie hay inf/NaN: se descartan con `ok`)
    Xs = Pf.copy()
    Cs = Cf.copy()
    err_state = np.seterr(invalid="ignore", divide="ignore", over="ignore")
    for f in range(F - 2, -1, -1):
        a_f, b_f, c_f = Cf[f]
        a_p, b_p, c_p = Cp[f + 1]
        # Pf Aᵀ = [[a+dt b, b], [b+dt c, c]]
        m11, m12, m21, m22 = a_f + dt * b_f, b_f, b_f + dt * c_f, c_f
        det = a_p * c_p - b_p * b_p
        with np.errstate(invalid="ignore", divide="ignore"):
            i11, i12, i22 = c_p / det, -b_p / det, a_p / det
        g11, g12 = m11 * i11 + m12 * i12, m11 * i12 + m12 * i22
        g21, g22 = m21 * i11 + m22 * i12, m21 * i12 + m22 * i22
        dp = Xs[f + 1, 0] - Pp[f + 1, 0]
        dv = Xs[f + 1, 1] - Pp[f + 1, 1]
        ok = np.isfinite(det) & (det > 0) & np.isfinite(Pf[f, 0])
        Xs[f, 0] = np.where(ok, Pf[f, 0] + g11 * dp + g12 * dv, Pf[f, 0])
        Xs[f, 1] = np.where(ok, Pf[f, 1] + g21 * dp + g22 * dv, Pf[f, 1])
        da, db, dc = Cs[f + 1, 0] - a_p, Cs[f + 1, 1] - b_p, Cs[f + 1, 2] - c_p
        # P_s = Pf + G (P_s' - Pp') Gᵀ
        Cs[f, 0] = np.where(ok, a_f + g11 * (g11 * da + g12 * db) + g12 * (g11 * db + g12 * dc), a_f)
        Cs[f, 1] = np.where(ok, b_f + g11 * (g21 * da + g22 * db) + g12 * (g21 * db + g22 * dc), b_f)
        Cs[f, 2] = np.where(ok, c_f + g21 * (g21 * da + g22 * db) + g22 * (g21 * db + g22 * dc), c_f)

    np.seterr(**err_state)
    X = Xs[:, 0].reshape(F, J, D)
    var = Cs[:, 0].reshape(F, J, D).mean(axis=2)

    # antes de la primera observación no hay estimación; huecos largos -> NaN
    valid_obs = ~np.isnan(Y[..., 0]) & ~np.isnan(sigma)
    max_gap = int(max_gap_s * fps)
    for j in range(J):
        idx = np.where(valid_obs[:, j])[0]
        if len(idx) == 0:
            X[:, j] = np.nan
            var[:, j] = np.nan
            continue
        bad = np.ones(F, bool)
        bad[idx[0]:idx[-1] + 1] = False
        gaps = np.diff(idx) - 1
        for k in np.where(gaps > max_gap)[0]:
            bad[idx[k] + 1:idx[k + 1]] = True
        X[bad, j] = np.nan
        var[bad, j] = np.nan
    return {"X": X, "var": var, "rejected": rejected.reshape(F, J, D).any(axis=2)}
