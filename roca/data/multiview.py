"""Herramientas multivista para reentrenar los detectores con poco etiquetado manual.

Tres piezas, todas sobre la reconstrucción de una sesión (`session.reconstruct`):

1. Pseudo-etiquetas: los puntos 3D en los que coinciden >= 3 cámaras con poco error de
   reproyección se proyectan de vuelta a TODAS las cámaras. La cámara que falló (oclusión,
   confusión de patas) recibe la etiqueta correcta que le dan las demás: son justo los ejemplos
   difíciles que el detector necesita aprender. (Feng et al., WACV 2023; Kocabas et al., CVPR 2019.)
2. Selección de frames para etiquetar a mano: puntúa cada frame por desacuerdo entre cámaras,
   puntos perdidos, error de reproyección y saltos temporales, y elige un conjunto diverso
   (posturas distintas, separados en el tiempo) más una parte al azar, que en la literatura de
   aprendizaje activo es una base difícil de batir.
3. Geometría para la herramienta de etiquetado: proyección con distorsión, triangulación de
   clics y líneas epipolares.

Convenciones: píxeles "con distorsión" = tal cual en la imagen (lo que ve el detector y lo que se
etiqueta); píxeles "sin distorsión" = cámara pinhole ideal con la misma K (lo que usa la
triangulación).
"""
from __future__ import annotations

import numpy as np

from ..core.camera import Camera
from ..core.triangulation import _dlt


# ----------------------------------------------------------------------------- proyección

def project_distorted(cam: Camera, D: np.ndarray | None, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Puntos 3D (..., 3) -> píxeles con distorsión (..., 2) y máscara "delante de la cámara".

    Modelo de OpenCV: D = [k1, k2, p1, p2, k3(, k4, k5, k6)] (mismo resultado que cv2.projectPoints).
    """
    X = np.asarray(X, float)
    Xc = X @ cam.R.T + cam.t
    z = Xc[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        x, y = Xc[..., 0] / z, Xc[..., 1] / z
    if D is not None and len(D) and np.any(D):
        d = np.zeros(8)
        d[:min(8, len(D))] = np.asarray(D, float).ravel()[:8]
        k1, k2, p1, p2, k3, k4, k5, k6 = d
        r2 = x * x + y * y
        radial = (1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3) / (1 + k4 * r2 + k5 * r2 ** 2 + k6 * r2 ** 3)
        xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        x, y = xd, yd
    K = cam.K
    u = K[0, 0] * x + K[0, 1] * y + K[0, 2]
    v = K[1, 1] * y + K[1, 2]
    return np.stack([u, v], axis=-1), z > 0.1


def in_image(cam: Camera, uv: np.ndarray, margin: float = 0.0) -> np.ndarray:
    return ((uv[..., 0] >= -margin) & (uv[..., 0] < cam.width + margin)
            & (uv[..., 1] >= -margin) & (uv[..., 1] < cam.height + margin))


def project_ideal(cam: Camera, X: np.ndarray) -> np.ndarray:
    """Proyección pinhole sin distorsión (el espacio de `uv` de la sesión)."""
    Xc = np.asarray(X, float) @ cam.R.T + cam.t
    with np.errstate(divide="ignore", invalid="ignore"):
        p = Xc @ cam.K.T
        return p[..., :2] / p[..., 2:3]


# ----------------------------------------------------------------------------- acuerdo entre vistas

def view_agreement(uv: np.ndarray, X: np.ndarray, rig: list[Camera], thr_px: float) -> dict:
    """Para cada cámara, frame y punto: ¿la detección coincide con el 3D?

    uv (C,F,J,2) sin distorsión, X (F,J,3). Devuelve máscaras (C,F,J):
      detected  la cámara dio el punto
      inlier    lo dio y está a < thr_px de la proyección del 3D
      outlier   lo dio pero lejos (confusión de patas, oclusión mal resuelta)
      err_px    distancia a la proyección (NaN si no hay detección o 3D)
    """
    det = ~np.isnan(uv[..., 0])
    err = np.stack([np.linalg.norm(project_ideal(cam, X) - uv[c], axis=-1) for c, cam in enumerate(rig)])
    has3d = ~np.isnan(X[..., 0])[None]
    inl = det & has3d & (err < thr_px)
    return {"detected": det, "inlier": inl, "outlier": det & has3d & ~inl, "err_px": err}


# ----------------------------------------------------------------------------- pseudo-etiquetas

def accepted_points(rec: dict, min_views: int = 3, max_reproj_px: float = 8.0, max_dev_m: float = 0.05,
                    max_std_m: float | None = None) -> np.ndarray:
    """(F,J) bool: puntos 3D lo bastante fiables para usarlos como etiqueta.

    Requiere >= min_views cámaras inlier, reproyección media <= max_reproj_px y que el punto crudo
    no se aleje más de max_dev_m de la trayectoria suavizada (descarta saltos aislados).
    Con suavizado Kalman se puede exigir además una desviación típica posterior <= max_std_m.
    """
    Xr, Xs = rec["X_raw"], rec["X"]
    ok = (rec["n_inliers"] >= min_views) & (rec["reproj_px"] <= max_reproj_px) & ~np.isnan(Xr[..., 0])
    with np.errstate(invalid="ignore"):
        dev = np.linalg.norm(Xr - Xs, axis=-1)
    ok &= np.nan_to_num(dev, nan=np.inf) <= max_dev_m
    if max_std_m is not None and "X_std" in rec:
        ok &= np.nan_to_num(rec["X_std"], nan=np.inf) <= max_std_m
    return ok


def pseudo_labels(recon: dict, joints: slice | list[int], min_views: int = 3, max_reproj_px: float = 8.0,
                  max_dev_m: float = 0.05, max_std_m: float | None = None, min_points: int = 12,
                  thr_px: float = 12.0, margin_px: float = 0.0) -> list[dict]:
    """Pseudo-etiquetas por cámara a partir de `session.reconstruct(...)`.

    joints: qué puntos (p. ej. slice(0, 26) para el caballo).
    Devuelve, por cámara: {"name", "frames" (índices del vídeo de esa cámara), "kp" (n,J,2) píxeles
    con distorsión (NaN = sin etiqueta), "hard" (n,J) la cámara no dio ese punto o lo dio mal,
    "base_idx" (n,) índice en la línea de tiempo de la sesión}.
    Sólo se incluyen frames con >= min_points puntos aceptados.
    """
    rec, rig, dists = recon["rec"], recon["rig"], recon["dists"]
    jj = np.arange(rec["X_raw"].shape[1])[joints]
    acc = accepted_points(rec, min_views, max_reproj_px, max_dev_m, max_std_m)[:, jj]
    keep = np.where(acc.sum(axis=1) >= min_points)[0]
    X = rec["X_raw"][keep][:, jj]
    A = acc[keep]
    ag = view_agreement(recon["uv"][:, keep][:, :, jj], X, rig, thr_px)
    out = []
    for c, (cam, D) in enumerate(zip(rig, dists)):
        uv, front = project_distorted(cam, D, X)
        ok = A & front & in_image(cam, uv, -margin_px)
        kp = np.where(ok[..., None], uv, np.nan)
        hard = ok & ~ag["inlier"][c]
        out.append({"name": cam.name, "frames": np.asarray(recon["per_cam_frames"][c])[keep], "kp": kp, "hard": hard,
                    "base_idx": keep})
    return out


def pick_label_frames(labels: list[dict], every: int = 10, max_frames: int | None = None, hard_frac: float = 0.5,
                      seed: int = 0) -> np.ndarray:
    """Elige qué frames de las pseudo-etiquetas exportar (índices en `labels[c]["kp"]`, comunes a todas las cámaras).

    La mitad (hard_frac) son los frames con más vistas "difíciles" (la cámara falló y la etiqueta la
    ponen las demás); el resto se reparte uniformemente (1 de cada `every`) para no olvidar lo fácil.
    """
    n = len(labels[0]["base_idx"])
    if n == 0:
        return np.zeros(0, int)
    budget = max_frames or max(1, n // every)
    budget = min(budget, n)
    hard = sum(lb["hard"].sum(axis=1) for lb in labels)
    n_hard = int(round(budget * hard_frac))
    order = np.argsort(-hard, kind="stable")
    chosen = [int(i) for i in order[:n_hard] if hard[i] > 0]
    rest = np.setdiff1d(np.arange(n), chosen)
    if len(rest) and budget > len(chosen):
        k = budget - len(chosen)
        idx = np.linspace(0, len(rest) - 1, k).round().astype(int)
        chosen += [int(rest[i]) for i in np.unique(idx)]
    return np.array(sorted(set(chosen)), int)


# ----------------------------------------------------------------------------- selección de frames

def frame_scores(recon: dict, joints: slice | list[int], thr_px: float = 12.0) -> dict:
    """Puntuación de "dificultad" por frame (cuanto más alta, más útil etiquetarlo a mano).

    Componentes (valores brutos devueltos aparte; la puntuación los compara con la mediana de la sesión):
      disagreement  fracción de detecciones que no coinciden con el 3D (confusión de patas, oclusión)
      missing       fracción de puntos sin 3D (ninguna pareja de cámaras coincidió)
      reproj        error de reproyección medio / umbral
      jump          distancia media del punto crudo a la trayectoria suavizada / 5 cm
      uncertainty   desviación típica posterior del Kalman / 5 cm (si está disponible)
    """
    rec = recon["rec"]
    jj = np.arange(rec["X_raw"].shape[1])[joints]
    Xr, Xs = rec["X_raw"][:, jj], rec["X"][:, jj]
    uv = recon["uv"][:, :, jj]
    ag = view_agreement(uv, Xs, recon["rig"], thr_px)
    n_det = ag["detected"].sum(axis=(0, 2))
    dis = ag["outlier"].sum(axis=(0, 2)) / np.maximum(n_det, 1)
    missing = np.isnan(Xr[..., 0]).mean(axis=1)
    with np.errstate(invalid="ignore"):
        rp = np.nanmean(np.where(np.isnan(Xr[..., 0]), np.nan, rec["reproj_px"][:, jj]), axis=1) / thr_px
        jump = np.nanmean(np.linalg.norm(Xr - Xs, axis=-1), axis=1) / 0.05
    comp = {"disagreement": dis, "missing": missing, "reproj": np.nan_to_num(rp, nan=1.0),
            "jump": np.clip(np.nan_to_num(jump, nan=1.0), 0, 3)}
    if "X_std" in rec:
        with np.errstate(invalid="ignore"):
            comp["uncertainty"] = np.clip(np.nan_to_num(np.nanmean(rec["X_std"][:, jj], axis=1) / 0.05, nan=1.0), 0, 3)
    # cada componente, relativo a lo normal en ESTA sesión (mediana y MAD): el ruido de base cambia mucho
    # entre montajes (resolución, distancia) y lo que interesa es qué frames son peores que el resto
    floor = {"disagreement": 0.01, "missing": 0.02, "reproj": 0.05, "jump": 0.05, "uncertainty": 0.05}
    w = {"disagreement": 2.0, "missing": 1.0, "reproj": 0.5, "jump": 1.0, "uncertainty": 1.0}
    total = np.zeros(len(dis))
    for k, v in comp.items():
        med = np.median(v)
        mad = 1.4826 * np.median(np.abs(v - med))
        total += w[k] * np.clip((v - med) / max(mad, floor[k]), 0, 6) / 6
    total /= sum(w[k] for k in comp)
    return {"score": total, **comp}


def pose_features(X: np.ndarray, front: int, back: int) -> np.ndarray:
    """Postura normalizada para medir diversidad: puntos relativos al centro, girados al rumbo del
    caballo (back -> front en horizontal) y divididos por la longitud del cuerpo. NaN -> 0."""
    F, J, _ = X.shape
    c = np.nanmean(X, axis=1, keepdims=True)
    h = X[:, front, :2] - X[:, back, :2]
    L = np.linalg.norm(h, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        ux, uy = h[:, 0] / L, h[:, 1] / L
    rel = X - c
    fx = rel[..., 0] * ux[:, None] + rel[..., 1] * uy[:, None]
    fy = -rel[..., 0] * uy[:, None] + rel[..., 1] * ux[:, None]
    feat = np.stack([fx, fy, rel[..., 2]], axis=-1) / np.where(L > 0.2, L, np.nan)[:, None, None]
    return np.nan_to_num(feat.reshape(F, J * 3))


def select_frames(score: np.ndarray, feats: np.ndarray, n: int, min_gap: int = 10, diversity: float = 0.5,
                  random_frac: float = 0.2, valid: np.ndarray | None = None, seed: int = 0) -> list[int]:
    """Elige n frames: (1 - random_frac) por dificultad + diversidad (greedy) y el resto al azar.

    El criterio greedy maximiza (1 - diversity)·score_normalizado + diversity·distancia_normalizada
    a los ya elegidos; ningún par queda a menos de min_gap frames.
    """
    F = len(score)
    rng = np.random.default_rng(seed)
    ok = np.ones(F, bool) if valid is None else valid.copy()
    s = np.nan_to_num(score, nan=0.0)
    s = (s - s[ok].min()) / max(1e-9, np.ptp(s[ok])) if ok.any() else s
    chosen: list[int] = []
    n_greedy = int(round(n * (1 - random_frac)))
    dmin = np.full(F, np.inf)

    def block(i):
        ok[max(0, i - min_gap + 1):i + min_gap] = False

    for _ in range(n_greedy):
        if not ok.any():
            break
        if chosen:
            d = dmin.copy()
            dn = d / max(1e-9, d[ok & np.isfinite(d)].max()) if np.isfinite(d[ok]).any() else np.ones(F)
            val = (1 - diversity) * s + diversity * dn
        else:
            val = s.copy()
        val[~ok] = -np.inf
        i = int(np.argmax(val))
        chosen.append(i)
        dmin = np.minimum(dmin, np.linalg.norm(feats - feats[i], axis=1))
        block(i)
    while len(chosen) < n and ok.any():
        i = int(rng.choice(np.where(ok)[0]))
        chosen.append(i)
        block(i)
    return sorted(chosen)


# ----------------------------------------------------------------------------- etiquetado multivista

def undistort(cam: Camera, D: np.ndarray | None, uv: np.ndarray) -> np.ndarray:
    from ..core.calibration import undistort_points
    return undistort_points(np.asarray(uv, float), cam.K, D)


def triangulate_clicks(rig: list[Camera], dists: list, clicks: dict[int, tuple[float, float]]) -> tuple[np.ndarray | None, float | None]:
    """Clics en píxeles con distorsión {cámara: (u, v)} (>= 2) -> (punto 3D, error de reproyección medio px)."""
    if len(clicks) < 2:
        return None, None
    cs = sorted(clicks)
    Ps = np.stack([rig[c].P for c in cs])
    uv = np.stack([undistort(rig[c], dists[c], np.array(clicks[c], float)) for c in cs])[:, None, :]
    X = _dlt(Ps, uv, np.ones((len(cs), 1)))[0]
    if not np.all(np.isfinite(X)):
        return None, None
    err = [float(np.linalg.norm(project_ideal(rig[c], X) - uv[k, 0])) for k, c in enumerate(cs)]
    return X, float(np.mean(err))


def epipolar_curve(rig: list[Camera], dists: list, src: int, uv: tuple[float, float], dst: int,
                   near: float = 1.0, far: float = 120.0, n: int = 48) -> np.ndarray:
    """Polilínea (k,2) en la cámara dst (con distorsión) de los puntos 3D que se ven en `uv` de la cámara src.
    Con distorsión la "línea" epipolar es una curva: se muestrea el rayo a profundidades log-espaciadas."""
    cs, cd = rig[src], rig[dst]
    u = undistort(cs, dists[src], np.array(uv, float))
    ray_cam = np.linalg.solve(cs.K, np.array([u[0], u[1], 1.0]))
    ray = cs.R.T @ ray_cam
    ray /= np.linalg.norm(ray)
    depth = np.geomspace(near, far, n)
    P = cs.center[None] + depth[:, None] * ray[None]
    q, front = project_distorted(cd, dists[dst], P)
    pad = 0.5 * max(cd.width, cd.height)
    keep = front & in_image(cd, q, pad)
    return q[keep]
