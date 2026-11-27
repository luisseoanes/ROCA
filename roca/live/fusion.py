"""Triangulación multicámara en vivo (ESPEC §4.3): de las detecciones 2D de cada cámara a un `LiveState`.

Cada llamada a `Fusion.update` hace, para un único instante:
  1. Sincronía: se quedan las detecciones cuya `t` diste ≤ `sync_tol_s` de la más reciente. Las más viejas no se
     triangulan con las demás (mezclar instantes distintos da puntos falsos que pasan el RANSAC) y se anotan en
     `meta["stale_cams"]`.
  2. Distorsión con `roca.core.calibration.undistort_points` y triangulación con `roca.core.triangulation.triangulate`
     (RANSAC + triangulación óptima de dos vistas), la misma del carril de después.
  3. Respaldo de una cámara para lo que no se puede triangular: el rayo del píxel se corta con un plano de altura
     conocida (suelo para los cascos, altura de la cruz aprendida en línea para la cruz) o, para el resto, con el
     plano perpendicular al eje de la cámara que pasa por la posición predicha por el filtro. Sigma inflada.
  4. Filtro de Kalman causal (`roca.live.filter.CausalKalman`, mismo modelo que `roca.core.smoothing`) con la sigma de
     cada observación calculada como `roca.core.smoothing.observation_sigma`.
  5. Posición, velocidad y rumbo del caballo en la pista desde una trayectoria 2D propia (`_horse_track`), que en
     cada paso usa la mejor fuente disponible: la cruz, otro punto del tronco o la mediana de los cascos, llevados a
     la cruz con su desplazamiento a lo largo del caballo. Rechaza saltos imposibles y publica su fiabilidad en
     `meta["horse_xy_std_m"]` y `meta["horse_xy_src"]`.

Cámaras bajas (las del 12-11 están a 1,3 m): el plano de la cruz casi pasa por la cámara y el corte del rayo no
vale a partir de pocos metros, pero el del suelo para los cascos sí. Por eso la trayectoria no depende de la cruz, y
los puntos sin plano propio ni triangulación reciente se cortan con el plano perpendicular al eje de la cámara que
pasa por la posición del caballo en la trayectoria (sigma de ~1 m: sirven para cobertura y dibujo, no para avisos).

Todo está vectorizado sobre puntos y cámaras; no hay estado global (cada `Fusion` es independiente).
"""
from __future__ import annotations

import math
import warnings
from pathlib import Path

import numpy as np

from ..core.calibration import load_camera, undistort_points
from ..core.camera import Camera
from ..core.smoothing import observation_sigma, q_for_names
from ..core.triangulation import triangulate
from .contracts import (ALL_KP, N_ALL, N_H, SRC_NONE, SRC_PREDICTED, SRC_SINGLE, SRC_TRIANGULATED, Detection2D,
                        LiveState)
from .filter import CausalKalman

HOOF_Z_M = 0.05                 # altura del casco apoyado
WITHERS_Z_DEFAULT_M = 1.60      # altura de la cruz hasta aprenderla de los frames triangulados
# incertidumbre de la altura supuesta en cada plano del respaldo de una cámara: el casco se levanta hasta ~0,3 m al
# trote, la cruz sube y baja unos ±5 cm con cada tranco
HOOF_DZ_M = 0.12
WITHERS_DZ_M = 0.05
OTHER_DEPTH_M = 0.25            # puntos sin plano propio: error en profundidad del plano por la posición predicha
SINGLE_PX = 3.0                 # error en píxeles supuesto para una sola vista (no hay reproyección que lo mida)
# Rayo casi rasante al plano: el error de la altura supuesta se multiplica por (distancia horizontal / altura de
# la cámara sobre el plano). Cascos: hasta 30 (cámara a 1,3 m, casco a < 37 m). Cruz: hasta 15, porque su altura
# varía con el tranco y con el caballo, y con cámaras a la altura de la cruz (1,3 m frente a 1,6 m) el corte ya no
# vale a partir de 4-5 m: en la sesión del 12-11 daba saltos de 4 m entre pasos con sigma de 0,3 m. Sin corte, la
# cruz pasa al plano por la posición del caballo (tipo 3) y la trayectoria sale de los cascos.
MAX_PLANE_RATIO = 30.0
MAX_PLANE_RATIO_WITHERS = 15.0
# Trayectoria del caballo en la pista (velocidad y rumbo): la cruz en el plano del suelo con un q propio, mucho
# menor que el del punto 3D. El q de la cruz (12 m²/s³) tiene que dejar pasar el rebote del tranco en z; para la
# velocidad horizontal del caballo, que acelera como mucho 1-2 m/s², deja casi todo el ruido de la triangulación
# en la derivada (0,5 m/s de error medio en el sintético).
TRACK_Q = 1.0
BODY_DEPTH_M = 0.8              # plano por la posición del caballo: el cuerpo ocupa ±1,2 m alrededor de la cruz
# Desplazamiento a lo largo del caballo (m, + hacia la cabeza) de cada referencia respecto a la cruz. Valores del
# esqueleto sintético; se reajustan en línea cuando la cruz y la referencia se triangulan a la vez.
TRUNK_OFFSETS_M = {"chest": 0.3, "mid_back": -0.55, "croup": -1.2}
HOOFS_OFFSET_M = -0.53          # mediana de los cascos (los delanteros bajo la cruz, los traseros bajo la grupa)
HOOF_SPREAD_M = 0.15            # dispersión de esa mediana con el tranco
# Saltos imposibles en la trayectoria: 2 m más lo que puede correr un caballo en pista (7 m/s) desde la última
# observación aceptada. A 25 Hz son 2,3 m entre pasos seguidos.
MAX_JUMP_M = 2.0
# Suelo de la sigma de cada observación de la trayectoria: la de un punto 3D mide el error de ese punto, no lo que
# se separa del centro del caballo ni los errores del detector que pasan el RANSAC (en real, metros de vez en cuando)
TRACK_FLOOR_M = 0.25
XY_AGREE_M = 1.0                # cruz 3D y trayectoria se dan por coherentes hasta esta distancia
V_MAX_MS = 7.0
MIN_HEADING_SPEED_MS = 0.8      # por debajo, la dirección de la velocidad es ruido: se usa el eje cruz-grupa o la última


def load_session_rig(session_json: str) -> tuple[list[Camera], list, float]:
    """Cámaras, distorsiones y fps de un `session.json` existente (el mismo formato que `roca/offline/session.py`)."""
    from ..offline.session import load_session

    cfg = load_session(session_json)
    rig, dists = [], []
    for c in cfg["cameras"]:
        cam, D = load_camera(c["calibration"])
        cam.name = c["name"]
        rig.append(cam)
        dists.append(D)
    fps = float(rig[0].fps)
    if not Path(cfg["cameras"][0]["video"]).exists() or fps <= 0:
        return rig, dists, fps
    try:   # la frecuencia del vídeo manda sobre la que se guardó en la calibración
        from ..core.video import probe
        fps = float(probe(cfg["cameras"][0]["video"]).fps)
    except Exception:   # noqa: BLE001 - sin OpenCV o vídeo ilegible: queda la de la calibración
        pass
    return rig, dists, fps


class Fusion:
    """Cumple `FusionProto`. rig y dists en el orden de `session.json` (Detection2D.cam indexa en ellos)."""

    def __init__(self, rig: list[Camera], dists: list, fps: float, thr_px: float = 12.0,
                 sync_tol_s: float | None = None, min_conf: float = 0.3, q_scale: float = 1.0,
                 gate: float = 5.0, max_gap_s: float = 0.6):
        self.rig = list(rig)
        self.dists = list(dists) if dists is not None else [None] * len(self.rig)
        self.fps = float(fps)
        self.thr_px = float(thr_px)
        self.sync_tol_s = 0.5 / self.fps if sync_tol_s is None else float(sync_tol_s)
        self.min_conf = float(min_conf)
        self.max_gap_s = float(max_gap_s)
        self.kf = CausalKalman(q_for_names(ALL_KP, q_scale), gate=gate, max_gap_s=max_gap_s)
        self.track = CausalKalman(np.array([TRACK_Q * q_scale]), gate=gate, max_gap_s=max_gap_s, dims=2)
        # geometría de cada cámara precalculada para el respaldo de una vista
        self.Ps = np.stack([c.P for c in self.rig]) if self.rig else np.zeros((0, 3, 4))
        self.centers = np.stack([c.center for c in self.rig]) if self.rig else np.zeros((0, 3))
        self.axes = np.stack([c.R[2] for c in self.rig]) if self.rig else np.zeros((0, 3))
        # rayo en el mundo de un píxel (u, v): R^T K^-1 [u, v, 1]
        self.M = np.stack([c.R.T @ np.linalg.inv(c.K) for c in self.rig]) if self.rig else np.zeros((0, 3, 3))
        self.focal = np.array([c.K[0, 0] for c in self.rig], float)

        names = ALL_KP
        self.hoofs = np.array([i for i, n in enumerate(names[:N_H]) if n.endswith("_hoof")])
        self.withers = names.index("withers")
        self.withers_z_m = WITHERS_Z_DEFAULT_M
        self._n_withers = 0
        self._t: float | None = None
        self._last: LiveState | None = None
        self._seen: dict[int, tuple[int, float]] = {}
        self._t_tri = np.full(N_ALL, -np.inf)   # último instante en que cada punto se trianguló (y se aceptó)
        self.trunk = {names.index(k): v for k, v in TRUNK_OFFSETS_M.items()}   # índice -> desplazamiento (m)
        self.hoofs_offset_m = HOOFS_OFFSET_M
        self._fwd = np.full(2, np.nan)          # dirección del caballo en la pista (unitaria)
        self._t_track_ok = -np.inf              # última observación aceptada por la trayectoria
        self._prev_xy = np.full(2, np.nan)

    # ------------------------------------------------------------------ pasos internos
    def _uv(self, d: Detection2D) -> np.ndarray:
        """(44,2) píxeles sin distorsión, NaN donde la confianza es baja."""
        kp = np.concatenate([d.horse_kp, d.rider_kp], axis=0).astype(float)
        conf = np.concatenate([d.horse_conf, d.rider_conf], axis=0)
        kp[~(conf >= self.min_conf)] = np.nan
        cam = self.rig[d.cam]
        D = self.dists[d.cam] if d.cam < len(self.dists) else None
        return undistort_points(kp, cam.K, D)

    def _single_view(self, cams: np.ndarray, uv: np.ndarray, pred: np.ndarray,
                     body_ref: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Estimación de una vista por cámara y punto: (C,J,3), sigma (C,J) y tipo de corte (C,J).

        Tipo 1: plano de altura conocida (cascos al suelo, cruz a su altura); 2: plano perpendicular al eje de la
        cámara por la posición predicha del punto (solo si se trianguló hace poco); 3: el mismo plano por la
        posición del caballo `body_ref` (3,). 0 = no se puede. Un punto de plano propio cuyo rayo es casi rasante
        (cámara a la altura de la cruz) pasa a los tipos 2 o 3.
        """
        C, J = uv.shape[:2]
        h = np.concatenate([uv, np.ones((C, J, 1))], axis=2)
        d = np.einsum("cij,cnj->cni", self.M[cams], h)                     # (C,J,3) direcciones del rayo
        O = self.centers[cams][:, None, :]                                 # (C,1,3)
        axis = np.broadcast_to(self.axes[cams][:, None, :], d.shape)
        z_plane = np.full(J, np.nan)
        z_plane[self.hoofs] = HOOF_Z_M
        z_plane[self.withers] = self.withers_z_m
        dz_m = np.full(J, np.nan)
        dz_m[self.hoofs] = HOOF_DZ_M
        dz_m[self.withers] = WITHERS_DZ_M
        with np.errstate(divide="ignore", invalid="ignore"):
            d_ax = np.einsum("cnk,cnk->cn", d, axis)                       # profundidad por unidad de s
            s_z = (z_plane[None] - O[..., 2]) / d[..., 2]
            s_ax = np.einsum("cnk,cnk->cn", pred[None] - O, axis) / d_ax
            s_body = np.einsum("ck,cnk->cn", body_ref[None] - O[:, 0], axis) / d_ax
            horiz = np.linalg.norm(d[..., :2], axis=-1)
            ratio = horiz / np.abs(d[..., 2])
            dir_n = np.linalg.norm(d, axis=-1)
        seen = np.isfinite(uv[..., 0])
        max_ratio = np.full(J, MAX_PLANE_RATIO)
        max_ratio[self.withers] = MAX_PLANE_RATIO_WITHERS
        ok_z = seen & np.isfinite(s_z) & (s_z > 0) & (ratio <= max_ratio[None])
        ok_ax = seen & np.isfinite(s_ax) & (s_ax > 0)
        ok_body = seen & np.isfinite(s_body) & (s_body > 0)
        kind = np.where(ok_z, 1, np.where(ok_ax, 2, np.where(ok_body, 3, 0)))
        s = np.select([kind == 1, kind == 2, kind == 3], [s_z, s_ax, s_body], np.nan)
        with np.errstate(invalid="ignore"):
            X = O + s[..., None] * d
            # metros por píxel a esa distancia (como observation_sigma) y error de la profundidad supuesta
            m_per_px = np.abs(s * d_ax) / self.focal[cams][:, None]
            sig_plane = np.select([kind == 1, kind == 2, kind == 3],
                                  [dz_m[None] * ratio, OTHER_DEPTH_M * horiz / dir_n, BODY_DEPTH_M * horiz / dir_n],
                                  np.nan)
            sig = np.hypot(SINGLE_PX * m_per_px, sig_plane)
        X[kind == 0] = np.nan
        sig[kind == 0] = np.nan
        return X, sig, kind

    def _ray_sin(self, cams: np.ndarray, uv: np.ndarray, X: np.ndarray) -> np.ndarray:
        """(J,) seno del mayor ángulo entre los rayos de las cámaras que ven cada punto (≥ 0,1).

        `observation_sigma` lleva el error en píxeles a metros en el plano de la imagen, pero en profundidad el
        error crece como 1/sen(ángulo entre rayos). En el sintético las cámaras rodean la pista (30-130°) y apenas
        cambia; con dos móviles a 9 m uno de otro y el caballo a 25 m (≈ 20°) la profundidad es 3 veces peor que lo
        que dice la reproyección, y sin esto la trayectoria rechazaba la mitad de las observaciones reales.
        """
        r = X[None] - self.centers[cams][:, None, :]                     # (C,J,3)
        with np.errstate(invalid="ignore", divide="ignore"):
            r = r / np.linalg.norm(r, axis=-1, keepdims=True)
        seen = np.isfinite(uv[..., 0]) & np.isfinite(r[..., 0])
        r = np.where(seen[..., None], r, 0.0)
        cos = np.einsum("ajk,bjk->abj", r, r)                             # (C,C,J)
        pair = seen[:, None, :] & seen[None, :, :]
        cos = np.where(pair, np.abs(cos), 1.0)
        return np.maximum(np.sqrt(np.clip(1.0 - cos.min(axis=(0, 1)) ** 2, 0.0, 1.0)), 0.1)

    # ------------------------------------------------------------------ API
    def update(self, dets: list[Detection2D]) -> LiveState:
        dets = [d for d in (dets or []) if 0 <= d.cam < len(self.rig)]
        latest: dict[int, Detection2D] = {}
        for d in dets:                                   # una por cámara: la más reciente
            if d.cam not in latest or d.t > latest[d.cam].t:
                latest[d.cam] = d
        dets = list(latest.values())

        if not dets:
            t = (self._t + 1.0 / self.fps) if self._t is not None else 0.0
            dt = (t - self._t) if self._t is not None else 0.0
            return self._finish(t, float("nan"), dt, np.full((N_ALL, 3), np.nan), np.full(N_ALL, np.nan),
                                np.zeros(N_ALL, int), np.zeros(N_ALL, bool), (), (), {"n_dets": 0})

        t = max(d.t for d in dets)
        fresh = sorted([d for d in dets if t - d.t <= self.sync_tol_s], key=lambda d: d.cam)
        stale = tuple(sorted(d.cam for d in dets if t - d.t > self.sync_tol_s))
        new = [d for d in fresh if self._seen.get(d.cam) != (d.index, d.t)]
        if not new and self._last is not None:
            # nada nuevo desde el último paso (la fusión va más rápida que los detectores): mismo estado
            return self._last
        for d in fresh:
            self._seen[d.cam] = (d.index, d.t)
        dt = (t - self._t) if self._t is not None else 0.0

        cams = np.array([d.cam for d in fresh])
        uv = np.stack([self._uv(d) for d in fresh])                     # (C,44,2)
        y = np.full((N_ALL, 3), np.nan)
        sig = np.full(N_ALL, np.nan)
        n_in = np.zeros(N_ALL, int)
        if len(cams) >= 2:
            Xt, n_in, err = triangulate(self.Ps[cams], uv, thr_px=self.thr_px)
            sub = [self.rig[c] for c in cams]
            with warnings.catch_warnings():   # puntos sin triangular: nanmean de nada, NaN esperado
                warnings.simplefilter("ignore", RuntimeWarning)
                sig = observation_sigma(Xt[None], err[None], n_in[None], sub)[0]
            sig = sig / self._ray_sin(cams, uv, Xt)
            y = Xt
        tri = np.isfinite(y[:, 0])

        # respaldo de una cámara para los puntos sin triangular que alguna cámara ve
        single = np.zeros(N_ALL, bool)
        kind = np.zeros(N_ALL, int)
        need = ~tri & np.isfinite(uv[..., 0]).any(axis=0)
        if need.any():
            pred = self.kf.peek(dt)
            # El plano por la posición predicha solo vale si esa posición viene de una triangulación reciente: con
            # una sola cámara la profundidad no se observa, y encadenar planos por predicciones que a su vez salen
            # de una sola vista deja que la velocidad a lo largo del eje la haga derivar sin límite (metros).
            plane_ref = pred.copy()
            plane_ref[t - self._t_tri > self.max_gap_s] = np.nan
            body_ref = np.append(self.track.peek(dt)[0], self.withers_z_m)
            Xs, ss, ks = self._single_view(cams, uv, plane_ref, body_ref)
            ok = np.isfinite(Xs[..., 0])
            # con varias candidatas (vistas que no coinciden entre sí), la más cercana a la predicción del filtro;
            # sin predicción, la de menor sigma
            dist = np.linalg.norm(Xs - pred[None], axis=-1)
            score = np.where(np.isfinite(dist), dist, 1e6 + np.nan_to_num(ss, nan=1e9))
            score[~ok] = np.inf
            best = np.argmin(score, axis=0)
            j = np.arange(N_ALL)
            cand = ok[best, j] & need
            y[cand] = Xs[best[cand], j[cand]]
            sig[cand] = ss[best[cand], j[cand]]
            single = cand
            kind[cand] = ks[best[cand], j[cand]]

        t_wall = min(d.t_wall for d in fresh)
        meta = {"n_dets": len(dets), "stale_cams": stale, "withers_z_m": self.withers_z_m}
        return self._finish(t, t_wall, dt, y, sig, n_in, single, tuple(int(c) for c in cams), stale, meta, kind)

    def _forward(self, y: np.ndarray, tri: np.ndarray) -> np.ndarray:
        """Dirección del caballo: la de su velocidad si se mueve; si no, el eje grupa→cruz triangulado; si no, la
        última conocida (NaN al principio)."""
        v = self.track.velocity()[0]
        sp = math.hypot(v[0], v[1]) if np.isfinite(v).all() else 0.0
        if sp >= MIN_HEADING_SPEED_MS:
            self._fwd = v / sp
        else:
            cr = self.withers, ALL_KP.index("croup")
            if tri[cr[0]] and tri[cr[1]]:
                ax = y[cr[0], :2] - y[cr[1], :2]
                n = math.hypot(ax[0], ax[1])
                if 0.5 < n < 2.5:
                    self._fwd = ax / n
        return self._fwd

    def _horse_track(self, t, dt, y, sig, acc, tri, kind, X, X_std, meta) -> tuple[np.ndarray, float, float]:
        """Trayectoria 2D del caballo: candidatas de este paso llevadas a la cruz, la de menor sigma, puerta de
        saltos imposibles y filtro de q bajo. Devuelve horse_xy, velocidad y rumbo, y anota la fiabilidad en meta."""
        w = self.withers
        fwd = self._forward(y, tri)
        has_fwd = np.isfinite(fwd).all()
        # Solo observaciones con profundidad medida: triangulación o plano de altura conocida (tipo 1). Las de un
        # plano por la propia predicción no aportan profundidad y harían derivar la trayectoria. Se toman antes de la
        # puerta del filtro 3D: en real su sigma se queda corta y rechaza de más; aquí decide la puerta de la
        # trayectoria, con su suelo de sigma y el límite de saltos.
        has = np.isfinite(y[:, 0]) & np.isfinite(sig)
        tri = has & (kind == 0)
        anchored = has & (kind <= 1)

        def shift(xy, off, s):
            if has_fwd:
                return xy - off * fwd, s
            return xy, math.hypot(s, off)        # sin dirección: sin corregir y con la duda del desplazamiento

        cands = []                                # (xy, sigma, fuente)
        if anchored[w]:
            cands.append((y[w, :2], math.hypot(float(sig[w]), TRACK_FLOOR_M), "cruz_3d" if tri[w] else "cruz_1cam"))
        for j, off in self.trunk.items():
            if tri[j]:
                xy, s = shift(y[j, :2], off, math.hypot(float(sig[j]), 0.05, TRACK_FLOOR_M))
                cands.append((xy, s, "tronco_3d"))
                if tri[w] and has_fwd:            # desplazamiento aprendido en línea
                    d_off = float((y[j, :2] - y[w, :2]) @ fwd)
                    if abs(d_off - TRUNK_OFFSETS_M[ALL_KP[j]]) < 0.5:   # fuera de eso es un error del 3D
                        self.trunk[j] += 0.01 * (d_off - off)
        hf = self.hoofs[anchored[self.hoofs]]
        if len(hf) >= 2:
            med = np.median(y[hf, :2], axis=0)
            s_h = float(np.median(sig[hf]))
            xy, s = shift(med, self.hoofs_offset_m, math.hypot(s_h, HOOF_SPREAD_M, TRACK_FLOOR_M))
            cands.append((xy, s, "cascos_3d" if tri[hf].all() else "cascos_1cam"))
            if tri[w] and tri[hf].all() and len(hf) >= 3 and has_fwd:
                d_off = float((med - y[w, :2]) @ fwd)
                if abs(d_off - HOOFS_OFFSET_M) < 0.5:
                    self.hoofs_offset_m += 0.01 * (d_off - self.hoofs_offset_m)

        src, rejected_jump = "prediccion", False
        obs, s_obs = np.full((1, 2), np.nan), np.full(1, np.nan)
        if cands:
            xy, s, name = min(cands, key=lambda c: c[1])
            pred = self.track.peek(dt)[0]
            limit = MAX_JUMP_M + V_MAX_MS * max(t - self._t_track_ok, 0.0)
            if np.isfinite(pred).all() and math.hypot(*(xy - pred)) > limit:
                rejected_jump = True              # físicamente imposible: no se usa
            else:
                obs[0], s_obs[0], src = xy, s, name
        _, std, rej = self.track.step(obs, s_obs, dt)
        if np.isfinite(obs[0, 0]) and not rej[0]:
            self._t_track_ok = t
        else:
            src = "prediccion"
        pos = self.track._out()[0][0]
        if not np.isfinite(pos).all():
            src = "ninguna"
        v = self.track.velocity()[0]
        if np.isfinite(v).all():
            speed, heading = float(math.hypot(v[0], v[1])), float(math.atan2(v[1], v[0]))
        else:
            speed = heading = float("nan")
        pos_std = float(std[0])
        if (src.startswith("cruz") and np.isfinite(X[w, :2]).all()
                and math.hypot(*(X[w, :2] - pos)) <= max(XY_AGREE_M, 3 * math.hypot(pos_std, s_obs[0]))):
            # la cruz vista, aceptada y coherente con la trayectoria: su posición filtrada en 3D (q mayor) va con
            # menos retraso. Si discrepa, manda la trayectoria (la cruz 3D salta metros con un mal emparejamiento).
            pos, pos_std = X[w, :2], float(X_std[w])
        meta["horse_xy_src"] = src
        meta["horse_xy_std_m"] = pos_std if np.isfinite(pos_std) else float("nan")
        meta["horse_xy_jump_rejected"] = rejected_jump
        prev, self._prev_xy = self._prev_xy, pos.copy()
        meta["horse_xy_step_m"] = float(math.hypot(*(pos - prev))) if np.isfinite(prev).all() else float("nan")
        return pos.copy(), speed, heading

    def _finish(self, t, t_wall, dt, y, sig, n_in, single, cams, stale, meta, kind=None) -> LiveState:
        X, std, rej = self.kf.step(y, sig, dt, adapt_mask=~single)
        obs = np.isfinite(y[:, 0]) & np.isfinite(sig)
        acc = obs & ~rej
        tri = acc & ~single
        source = np.full(N_ALL, SRC_NONE, np.int8)
        source[np.isfinite(X[:, 0])] = SRC_PREDICTED
        source[acc & single] = SRC_SINGLE
        source[tri] = SRC_TRIANGULATED
        n_views = np.where(tri, n_in, np.where(acc & single, 1, 0)).astype(int)
        self._t_tri[tri] = t

        w = self.withers
        if tri[w] and n_in[w] >= 2:   # altura de la cruz aprendida en línea (media y luego media móvil)
            self._n_withers += 1
            alpha = max(1.0 / self._n_withers, 0.02)
            self.withers_z_m += alpha * (y[w, 2] - self.withers_z_m)

        kind = np.zeros(N_ALL, int) if kind is None else kind
        horse_xy, speed, heading = self._horse_track(t, dt, y, sig, acc, tri, kind, X, std, meta)
        meta["rejected"] = int((obs & rej).sum())
        self._t = t
        st = LiveState(t=float(t), t_wall=float(t_wall), X=X, X_std=std, n_views=n_views, source=source,
                       horse_xy=horse_xy, horse_speed=speed, heading=heading, cams=cams, meta=meta)
        self._last = st
        return st
