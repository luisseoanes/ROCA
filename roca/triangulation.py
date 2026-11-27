"""Triangulación multicámara robusta y filtrado temporal.

Pipeline por punto clave y frame:
  1. Hipótesis DLT con cada par de cámaras que ven el punto (RANSAC exhaustivo).
  2. Se elige la hipótesis con más inliers (error de reproyección < umbral).
  3. DLT final con todos los inliers.
Después: relleno de huecos cortos e interpolación + filtro Butterworth de fase cero.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
from scipy.signal import butter, filtfilt


def _dlt(Ps: np.ndarray, uv: np.ndarray, w: np.ndarray) -> np.ndarray:
    """DLT por lotes. Ps (C,3,4), uv (C,N,2), w (C,N) pesos -> X (N,3).

    La solución es el vector singular derecho de A con menor valor singular, que es el autovector
    de AᵀA (4x4) con menor autovalor: mismo resultado que la SVD de A, pero mucho más rápido
    (eigh sobre matrices 4x4 en lugar de SVD sobre 2C x 4).
    """
    _, V = np.linalg.eigh(_normal_matrix(Ps, uv, w))  # autovalores en orden ascendente
    Xh = V[:, :, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        return Xh[:, :3] / Xh[:, 3:4]


def _normal_matrix(Ps: np.ndarray, uv: np.ndarray, w: np.ndarray) -> np.ndarray:
    """AᵀA (N,4,4) del sistema DLT con filas normalizadas y ponderadas."""
    u = np.nan_to_num(uv[..., 0])[..., None]
    v = np.nan_to_num(uv[..., 1])[..., None]
    rows_u = u * Ps[:, None, 2, :] - Ps[:, None, 0, :]  # (C,N,4)
    rows_v = v * Ps[:, None, 2, :] - Ps[:, None, 1, :]
    A = np.concatenate([rows_u, rows_v], axis=0)  # (2C,N,4)
    ww = np.concatenate([w, w], axis=0)[..., None]
    norm = np.linalg.norm(A, axis=-1, keepdims=True) + 1e-12
    A = np.transpose((A / norm) * ww, (1, 0, 2))  # (N,2C,4)
    return np.transpose(A, (0, 2, 1)) @ A


def _dlt_inhomogeneous(Ps: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """DLT inhomogénea (X₄ = 1) resuelta en forma cerrada (regla de Cramer, sin LAPACK).

    Para las hipótesis de RANSAC con 2 cámaras: con rayos casi concurrentes coincide con la DLT
    homogénea a efectos de clasificar inliers, y es ~10 veces más rápida. Ps (C,3,4), uv (C,N,2) -> (N,3).
    """
    M = _normal_matrix(Ps, uv, np.ones(uv.shape[:2]))
    c0, c1, c2, b = M[:, :3, 0], M[:, :3, 1], M[:, :3, 2], -M[:, :3, 3]
    c12 = np.cross(c1, c2)
    det = np.sum(c0 * c12, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        X = np.stack([np.sum(b * c12, axis=1), np.sum(c0 * np.cross(b, c2), axis=1),
                      np.sum(c0 * np.cross(c1, b), axis=1)], axis=1) / det[:, None]
    return X


def _fundamental(P1: np.ndarray, P2: np.ndarray) -> np.ndarray:
    """Matriz fundamental F (x2ᵀ F x1 = 0) a partir de dos matrices de proyección."""
    C1 = np.linalg.svd(P1)[2][-1]                      # centro de la cámara 1 (núcleo de P1)
    e2 = P2 @ C1
    ex = np.array([[0, -e2[2], e2[1]], [e2[2], 0, -e2[0]], [-e2[1], e2[0], 0]])
    F = ex @ P2 @ np.linalg.pinv(P1)
    return F / np.linalg.norm(F)


def _epipolar_correct(F: np.ndarray, uv1: np.ndarray, uv2: np.ndarray, iters: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Corrige el mínimo dos píxeles correspondientes para que cumplan la geometría epipolar
    (pasos de Sampson iterados; para correcciones de pocos píxeles coincide con Hartley-Sturm).

    Con los puntos corregidos los dos rayos se cortan y cualquier DLT da el triangulado óptimo. Sin esto,
    con dos cámaras de rayos casi paralelos (poca separación, objeto lejos) la DLT lineal coloca el punto a
    una profundidad arbitraria y su error de reproyección puede superar el umbral aunque las detecciones
    sean coherentes. uv1, uv2 (N,2) -> (N,2), (N,2).
    """
    x1, x2 = uv1.astype(float).copy(), uv2.astype(float).copy()
    for _ in range(iters):
        h1 = np.c_[x1, np.ones(len(x1))]
        h2 = np.c_[x2, np.ones(len(x2))]
        Fx1 = h1 @ F.T                                   # (N,3) = F x1
        Ftx2 = h2 @ F                                    # (N,3) = Fᵀ x2
        e = np.sum(h2 * Fx1, axis=1)
        den = Fx1[:, 0] ** 2 + Fx1[:, 1] ** 2 + Ftx2[:, 0] ** 2 + Ftx2[:, 1] ** 2
        with np.errstate(divide="ignore", invalid="ignore"):
            k = np.where(den > 0, e / den, 0.0)[:, None]
        x1 = x1 - k * Ftx2[:, :2]                        # paso de Newton hacia la curva epipolar
        x2 = x2 - k * Fx1[:, :2]
    return x1, x2


def _reproj_err(Ps: np.ndarray, X: np.ndarray, uv: np.ndarray) -> np.ndarray:
    Xh = np.concatenate([X, np.ones((X.shape[0], 1))], axis=1)
    proj = np.einsum("cij,nj->cni", Ps, Xh)
    with np.errstate(divide="ignore", invalid="ignore"):
        p2 = proj[..., :2] / proj[..., 2:3]
        err = np.linalg.norm(p2 - uv, axis=-1)
    err[proj[..., 2] <= 0] = np.inf
    return err


def triangulate(Ps: np.ndarray, uv: np.ndarray, thr_px: float = 10.0, chunk: int = 60000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ps (C,3,4); uv (C,N,2) con NaN donde no hay detección.

    Devuelve X (N,3) (NaN si <2 vistas inlier), n_inliers (N,), err medio px (N,).
    """
    C, N, _ = uv.shape
    X_out = np.full((N, 3), np.nan)
    n_in = np.zeros(N, dtype=int)
    e_out = np.full(N, np.nan)
    pairs = list(combinations(range(C), 2))
    for s in range(0, N, chunk):
        sl = slice(s, min(N, s + chunk))
        uvc = uv[:, sl]
        valid = ~np.isnan(uvc[..., 0])
        n = uvc.shape[1]
        best_cnt = np.zeros(n, dtype=int)
        best_err = np.full(n, np.inf)
        best_mask = np.zeros((C, n), dtype=bool)
        best_X = np.full((n, 3), np.nan)
        for i, j in pairs:
            # sólo los puntos que ven las dos cámaras del par (el resto no cambia)
            sub = np.where(valid[i] & valid[j])[0]
            if len(sub) == 0:
                continue
            # hipótesis con sólo 2 cámaras: se corrigen los dos píxeles a la geometría epipolar
            # (triangulación óptima) y se cortan los rayos con un sistema 4x4 por punto
            u1, u2 = _epipolar_correct(_fundamental(Ps[i], Ps[j]), uvc[i, sub], uvc[j, sub])
            Xp = _dlt_inhomogeneous(Ps[[i, j]], np.stack([u1, u2]))
            err = _reproj_err(Ps, np.nan_to_num(Xp), uvc[:, sub])
            inl = valid[:, sub] & (err < thr_px)
            cnt = inl.sum(0)
            merr = np.where(inl, err, 0).sum(0) / np.maximum(cnt, 1)
            better = (cnt > best_cnt[sub]) | ((cnt == best_cnt[sub]) & (merr < best_err[sub]))
            upd = sub[better]
            best_cnt[upd] = cnt[better]
            best_err[upd] = merr[better]
            best_mask[:, upd] = inl[:, better]
            best_X[upd] = Xp[better]
        good = np.where(best_cnt >= 2)[0]
        Xf = np.full((n, 3), np.nan)
        ef = np.full(n, np.nan)
        if len(good):
            m = best_mask[:, good]
            Xg = _dlt(Ps, uvc[:, good], m.astype(float))
            # con sólo dos vistas inlier la DLT lineal no es óptima: se queda la hipótesis del par
            two = best_cnt[good] == 2
            Xg[two] = best_X[good[two]]
            err = _reproj_err(Ps, np.nan_to_num(Xg), uvc[:, good])
            Xf[good] = Xg
            ef[good] = np.where(m, err, 0).sum(0) / best_cnt[good]
        X_out[sl] = Xf
        n_in[sl] = np.where(best_cnt >= 2, best_cnt, 0)
        e_out[sl] = ef
    return X_out, n_in, e_out


def fill_and_smooth(X: np.ndarray, fps: float, cutoff_hz: float = 8.0, max_gap_s: float = 0.6) -> np.ndarray:
    """X (F,J,3) con NaN. Interpola huecos cortos y aplica filtro paso bajo de fase cero."""
    F, J, _ = X.shape
    out = X.copy()
    t = np.arange(F)
    max_gap = int(max_gap_s * fps)
    b, a = butter(4, cutoff_hz / (fps / 2))
    for j in range(J):
        for k in range(3):
            y = out[:, j, k]
            nan = np.isnan(y)
            if nan.all():
                continue
            if nan.any():
                y[nan] = np.interp(t[nan], t[~nan], y[~nan])
                # huecos demasiado largos se marcan como no fiables
                run = 0
                for f in range(F):
                    run = run + 1 if nan[f] else 0
                    if run > max_gap:
                        y[f - run + 1:f + 1] = np.nan
            seg_ok = ~np.isnan(y)
            if seg_ok.sum() > 30:
                yy = y.copy()
                yy[~seg_ok] = np.interp(t[~seg_ok], t[seg_ok], y[seg_ok])
                yy = filtfilt(b, a, yy)
                yy[~seg_ok] = np.nan
                y = yy
            out[:, j, k] = y
    return out
