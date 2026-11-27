"""Métricas de doma en vivo: ventanas deslizantes sobre LiveState, mirando solo al pasado (ESPEC §4.4).

Mismas definiciones que el análisis de después (`roca/metrics/posture.py`, `gait.py`, `geometry.py`), pero
calculadas en cada paso con lo que ha llegado en los últimos segundos:

  rider_lean_deg       inclinación del tronco (pelvis -> cuello) sobre la vertical en el plano de avance;
                       + hacia delante, - hacia atrás (posture.rider_posture).
  rider_head_drop_deg  cabeza (orejas) caída por delante de la línea del tronco: "mira al suelo".
  heel_down_deg        talón -> punta sobre la horizontal: + talón más bajo que la punta (correcto).
  leg_offset_m         talón respecto a la cadera en la dirección de avance: + pierna adelantada, - atrasada.
  hand_jitter_cm       movimiento parásito de la mano de las riendas respecto a la cruz (paso banda), con el
                       ruido de medida descontado.
  seat_bounce_cm       amplitud del rebote de la pelvis respecto al dorso al ritmo del aire (asiento que no
                       acompaña). Se mide con un ajuste seno/coseno a la frecuencia del aire ("lock-in"): el
                       ruido de triangulación es de banda ancha y casi no cuela en esa frecuencia. Es una cota
                       inferior (amplitud menos 2 desviaciones típicas del ruido): con más ruido, baja.
  hnp_deg              plano nasal frente a la vertical: + por delante, - detrás (posture.hnp_angle).
  speed_ms             velocidad del caballo (mediana del último segundo).
  track_speed_ms       la misma, comprobada con el desplazamiento de las posiciones fiables (sin saltos).
  gait                 aire estimado (halt/walk/trot/canter) por la velocidad y la frecuencia del movimiento
                       vertical del tronco del caballo: el trote sube y baja dos veces por tranco (≈ 2,3-3 Hz),
                       el galope una (≈ 1,4-1,8 Hz) y el paso va despacio (< 1,75 m/s).
  circle_diam_m        diámetro del círculo que está trazando (ajuste de Kåsa, geometry.fit_circle, a los
                       últimos 5 s); solo si ha girado lo bastante y la trayectoria es redonda.
  track_dist_m         distancia a la pista de trabajo (la pisada, protocol.TRACK_INSET dentro del cercado).
  movement, next_letter, next_letter_dist_m   seguimiento de la reprise (RepriseTracker, `limites` de la hoja).

Fiabilidad (ESPEC §4.4): un punto vale si es finito, su `source` no es SRC_NONE ni SRC_SINGLE y su `X_std` es
≤ 8 cm. Una métrica con menos de la mitad de su ventana con datos válidos devuelve None. Las métricas que
necesitan el sentido de avance (tronco, pierna, nuca, cabeza) lo sacan de `state.heading`: sin rumbo, None.
"""
from __future__ import annotations

import warnings
from collections import deque

import numpy as np
from scipy.ndimage import uniform_filter1d

from ..metrics.geometry import fit_circle
from ..reglas.hojas import TP, TRACK_INSET, Hoja
from ..reglas.hojas import hoja as _hoja
from ..offline.segmentation import PT_TOL, VIA_TOL
from ..core.arena import HALF_W, LENGTH
from ..core.skeleton import hidx, ridx
from .contracts import N_H, SRC_NONE, SRC_SINGLE, SRC_TRIANGULATED, LiveState

MAX_STD_M = 0.08          # X_std máximo de un punto fiable (criterio general de la ESPEC §4.4)
# Fiabilidad por métrica (verificación F4): 8 cm valen para una posición, no para un ángulo entre dos puntos a 25 cm.
# Para los ángulos se pide que el error angular de 1 sigma (≈ √2·σ / L) no pase de MAX_ANG_ERR_DEG: σ ≤ 0,1·L.
MAX_ANG_ERR_DEG = 8.0
SEG_M = {"tronco": 0.55, "cabeza": 0.25, "pie": 0.25, "nasal": 0.58, "pierna": 0.80,   # longitudes nominales (m)
         "hombros": 0.38, "caderas": 0.32, "cuello": 0.95, "dorso": 1.20}
SEG_TOL = (0.6, 1.5)      # longitud medida / nominal admitida: fuera de eso, un punto está mal triangulado
DORSO_EJE_M = 0.10        # dorso a la línea cruz-grupa: más, el eje del caballo está mal triangulado (V11)
POS_STD_M = 0.03          # posiciones que se comparan con umbrales de pocos cm (mano, pierna, asiento, rebote)
HEEL_RANGE_DEG = (-20.0, 45.0)   # un talón 20° por encima de la punta no es una postura de montar
HAND_MAX_M = 0.8          # mano a más de 80 cm de la cruz: punto mal asignado
XY_STD_M = 0.25           # cruz para seguir la reprise
MIN_FRAC = 0.5            # fracción mínima de la ventana con datos
POSTURE_S = 0.6           # promedio de las métricas de postura (dentro de la ventana): reacciona en < 1 s
SPEED_S = 1.0
HALT_SPEED = 0.3          # m/s: por debajo, parado (detect_halts usa 0,15 con la velocidad suavizada)
WALK_MAX = 1.75           # m/s: paso medio ≤ 1,6; el trote más lento del sintético va a 1,9
TROT_MIN_HZ = 2.05        # frecuencia vertical del tronco: trote ≥ 2,3 Hz, galope ≤ 1,8 Hz
TROT_BOB_M = 0.025        # amplitud vertical del tronco que el paso no alcanza (sintético: paso 1,2 cm, trote 3,5)
CIRCLE_S = 5.0
CIRCLE_MIN_TURN_DEG = 100.0
CIRCLE_MAX_RMS_M = 0.12        # más: el ajuste mezcla el arco con la recta de entrada y engorda el radio
GAIT_S = 1.5              # ventana de la frecuencia del aire: más corta que la general para reaccionar antes
IRREG_S = 2.0             # ventana de la irregularidad (≈ 5 medias zancadas al trote)
TWO_HANDS_S = 0.3         # mano derecha en las riendas: ventana corta, el aviso tiene que salir a ≤ 1,5 s
EDGE_S = 0.3              # cascos junto a la valla: ventana corta (seguridad)
GAIT_VOTE_S = 0.4         # el aire publicado es la moda de las estimaciones de los últimos 0,4 s

# Puntos del tronco del caballo que suben y bajan juntos (el "bob" de roca.data.synth / el dorso real)
_TORSO = [hidx(n) for n in ("withers", "chest", "mid_back", "croup", "tail_base",
                            "LF_shoulder", "RF_shoulder", "LH_hip", "RH_hip")]
_W, _BACK, _POLL, _NOSE = hidx("withers"), hidx("mid_back"), hidx("poll"), hidx("nose")


def _r(name: str) -> int:
    return N_H + ridx(name)


_HEAD, _NECK = _r("head"), _r("neck")
_LHIP, _RHIP = _r("L_hip"), _r("R_hip")
_LHAND, _RHAND = _r("L_hand"), _r("R_hand")
_LSH, _RSH = _r("L_shoulder"), _r("R_shoulder")
_LELB, _RELB = _r("L_elbow"), _r("R_elbow")
_CROUP = hidx("croup")
_HOOVES = [hidx(f"{leg}_hoof") for leg in ("LF", "RF", "LH", "RH")]
_HEEL = (_r("L_heel"), _r("R_heel"))
_TOE = (_r("L_toe"), _r("R_toe"))


def _to_horse(v: np.ndarray, fwd: np.ndarray, left: np.ndarray) -> np.ndarray:
    """Vector del mundo en el marco del caballo: (avance, izquierda, arriba)."""
    return np.array([v @ fwd, v @ left, v[2]])


def _ang_std(length_m: float) -> float:
    """X_std máximo de los dos extremos de un segmento de `length_m` para un error angular ≤ MAX_ANG_ERR_DEG."""
    return float(length_m * np.tan(np.radians(MAX_ANG_ERR_DEG)) / np.sqrt(2))


def point_ok(st: LiveState) -> np.ndarray:
    """(44,) bool: puntos fiables para medir postura (ver docstring del módulo)."""
    fin = np.isfinite(st.X).all(axis=1)
    src = np.asarray(st.source)
    with np.errstate(invalid="ignore"):
        std_ok = np.asarray(st.X_std) <= MAX_STD_M
    return fin & (src != SRC_NONE) & (src != SRC_SINGLE) & std_ok


def _abs(x: float | None) -> float | None:
    return None if x is None else abs(x)


def _nanmean_ok(vals: np.ndarray, n_expected: int) -> float | None:
    v = vals[np.isfinite(vals)]
    if n_expected <= 0 or len(v) < MIN_FRAC * n_expected or len(v) == 0:
        return None
    return float(np.mean(v))


def _route_polylines(h: Hoja) -> dict[int, np.ndarray]:
    """Trayectoria de referencia de cada ejercicio (la ruta ideal de la hoja), densa cada ~0,5 m."""
    out: dict[int, list] = {}
    for sg in h.ruta():
        pts = np.asarray(sg.pts, float).reshape(-1, 2)
        dense = [pts[:1]]
        for a, b in zip(pts[:-1], pts[1:]):
            n = max(1, int(np.ceil(np.linalg.norm(b - a) / 0.5)))
            dense.append(a + (b - a) * (np.arange(1, n + 1) / n)[:, None])
        out.setdefault(sg.mov, []).append(np.vstack(dense))
    return {k: np.vstack(v) for k, v in out.items()}


class RepriseTracker:
    """Sigue en qué ejercicio de la hoja va el binomio, en vivo, con la misma lógica que
    `roca.offline.segmentation.segment` (puntos de paso `limites` de la hoja de `roca.reglas.hojas`) pero paso a paso.

    El inicio de un ejercicio se fija en el mínimo de distancia a su punto, y se confirma al salir de la zona
    de tolerancia (o al alejarse 0,75 m del mínimo). Para no "encontrar" la reprise en una clase libre (verificación
    F1, sesión del 12-11), y como más vale callar:
      * solo se alimenta con posiciones fiables (LiveMetrics: cruz triangulada) y descarta saltos imposibles
        (> MAX_SPEED_MS entre dos posiciones aceptadas);
      * mientras va en un ejercicio, el caballo tiene que seguir la trayectoria de la hoja (a menos de
        ROUTE_TOL_M de la del ejercicio en curso o del siguiente); fuera de ella más de OFF_ROUTE_S, se pierde;
      * no se usa hasta llevar CONFIRM_S siguiendo la hoja desde la entrada, ni si la última posición fiable tiene
        más de STALE_S;
      * un ejercicio que dura más de `max_mov_s` también lo pierde. Perdido, ya no vuelve en la sesión.
    """

    MAX_SPEED_MS = 8.0
    ROUTE_TOL_M = 4.0
    OFF_ROUTE_S = 3.0
    CONFIRM_S = 10.0
    STALE_S = 1.5
    _ROUTES: dict[str, dict] = {}      # por hoja

    def __init__(self, hoja: Hoja | str = "alevines", max_mov_s: float = 60.0):
        self.hoja = _hoja(hoja) if isinstance(hoja, str) else hoja
        if not self.hoja.tiene_ruta:
            raise ValueError(f"la hoja {self.hoja.clave} no tiene ruta: no se puede seguir (modo libre)")
        self.limites = self.hoja.limites
        self.max_mov_s = max_mov_s
        self.k = 0               # índice en BOUNDARIES del próximo ejercicio por empezar
        self.j = 0               # punto vía pendiente de ese ejercicio
        self.inside = False
        self.dmin = np.inf
        self.t_min = 0.0
        self.mov: int | None = None    # ejercicio en curso
        self.t_start: float | None = None
        self.t_entry: float | None = None   # inicio del ejercicio 1
        self.lost = False
        self.done = False
        self.passed: set[str] = set()   # letras de transición/parada ya pasadas en el ejercicio en curso
        self.last_xy: np.ndarray | None = None
        self.t_last: float | None = None
        self.t_off: float | None = None    # desde cuándo está fuera de la trayectoria
        self.t_now = 0.0
        if self.hoja.clave not in RepriseTracker._ROUTES:
            RepriseTracker._ROUTES[self.hoja.clave] = _route_polylines(self.hoja)
        self.routes = RepriseTracker._ROUTES[self.hoja.clave]

    @property
    def movement(self):
        """Movement (protocol.MOVEMENTS) en curso, o None si no se sabe con seguridad."""
        if self.mov is None or self.lost or self.t_entry is None:
            return None
        if self.t_last is None or self.t_now - self.t_last > self.STALE_S:
            return None
        if self.t_now - self.t_entry < self.CONFIRM_S:
            return None
        return self.hoja.movimiento(self.mov)

    def elapsed(self, t: float) -> float:
        return float("nan") if self.t_start is None else t - self.t_start

    def _off_route(self, xy: np.ndarray) -> bool:
        movs = [m for m in (self.mov, self.mov + 1) if m in self.routes]
        d = min(float(np.min(np.hypot(*(self.routes[m] - xy).T))) for m in movs)
        return d > self.ROUTE_TOL_M

    def update(self, t: float, xy: np.ndarray | None) -> None:
        """xy: posición fiable del caballo, o None si en este paso no la hay."""
        self.t_now = t
        if self.lost:
            return
        if self.t_start is not None and t - self.t_start > self.max_mov_s and not self.done:
            self.lost = True
            return
        if xy is None or not np.isfinite(xy).all():
            return
        if self.last_xy is not None:
            dt = t - self.t_last
            if dt < 2.0 and np.hypot(*(xy - self.last_xy)) > self.MAX_SPEED_MS * max(dt, 1e-3):
                return       # salto imposible: no se acepta (tras 2 s sin aceptar, se vuelve a empezar)
        self.last_xy, self.t_last = np.asarray(xy, float).copy(), t
        if self.mov is not None:
            if self._off_route(xy):
                self.t_off = t if self.t_off is None else self.t_off
                if t - self.t_off > self.OFF_ROUTE_S:
                    self.lost = True
                    return
            else:
                self.t_off = None
        mv = self.hoja.movimiento(self.mov) if self.mov is not None else None
        if mv is not None:
            for ck in mv.checks:
                if ck["type"] in ("transition", "halt") and np.hypot(*(xy - np.asarray(TP[ck["at"]]))) < 1.5:
                    self.passed.add(ck["at"])
        if self.k >= len(self.limites):
            return
        mov, vias, pt = self.limites[self.k]
        if self.j < len(vias):
            v = vias[self.j]
            if np.hypot(*(xy - np.asarray(v[:2]))) < (v[2] if len(v) > 2 else VIA_TOL):
                self.j += 1
            return
        d = float(np.hypot(*(xy - np.asarray(pt))))
        if d < PT_TOL and d <= self.dmin + 0.75:
            self.inside = True
            if d < self.dmin:
                self.dmin, self.t_min = d, t
            return
        if self.inside:
            self.mov, self.t_start = mov, self.t_min
            if mov == 1:
                self.t_entry = self.t_min
            self.passed = set()
            self.k += 1
            self.j = 0
            self.inside = False
            self.dmin = np.inf
            self.t_off = None
            if self.k >= len(self.limites):
                self.done = True

    def next_letter(self) -> tuple[str | None, np.ndarray | None]:
        """Siguiente letra relevante: la de la próxima transición o parada del ejercicio en curso, o el
        inicio del siguiente ejercicio."""
        mv = self.movement
        if mv is not None:
            for ck in mv.checks:
                if ck["type"] in ("transition", "halt") and ck["at"] not in self.passed:
                    return ck["at"], np.asarray(TP[ck["at"]], float)
        if self.k < len(self.limites):
            pt = self.limites[self.k][2]
            name = next((n for n, p in TP.items() if np.allclose(p, pt)), None)
            return name, np.asarray(pt, float)
        return None, None


def arena_edge_distance(xy: np.ndarray) -> float:
    """Distancia (m) de un punto a la valla de la pista de doma (40 × 20 m, Art. 15): + dentro, - fuera."""
    x, y = float(xy[0]), float(xy[1])
    inside = min(x - 0.0, LENGTH - x, HALF_W - y, y + HALF_W)
    if inside >= 0:
        return float(inside)
    cx, cy = np.clip(x, 0.0, LENGTH), np.clip(y, -HALF_W, HALF_W)
    return -float(np.hypot(x - cx, y - cy))


def track_distance(xy: np.ndarray) -> float:
    """Distancia (m) a la pista de trabajo: el rectángulo de la pisada, TRACK_INSET dentro del cercado."""
    x0, x1, y1 = TRACK_INSET, 40.0 - TRACK_INSET, 10.0 - TRACK_INSET
    x, y = float(xy[0]), float(xy[1])
    cx, cy = np.clip(x, x0, x1), np.clip(y, -y1, y1)
    inside = (x0 <= x <= x1) and (-y1 <= y <= y1)
    if inside:
        return float(min(x - x0, x1 - x, y1 - y, y + y1))
    return float(np.hypot(x - cx, y - cy))


class LiveMetrics:
    """Métricas actuales a partir de los LiveState recibidos (solo pasado). `update` devuelve un dict en el que
    cada valor es None si no hay datos fiables (ver docstring del módulo)."""

    def __init__(self, fps: float, window_s: float = 2.0, reprise: bool = True, hoja: Hoja | str | None = "alevines"):
        """hoja: la que sigue RepriseTracker (por defecto la de alevines, la de los tests antiguos; el Coach pasa la de
        su categoría). Sin hoja, o una hoja sin ruta, no se sigue ninguna reprise."""
        self.fps = float(fps)
        self.window_s = float(window_s)
        self.long_s = max(CIRCLE_S, 3.0 * window_s)
        self.buf: deque = deque()
        self.raw_gait: deque = deque()     # (t, aire estimado sin votar)
        h = None if hoja is None else (_hoja(hoja) if isinstance(hoja, str) else hoja)
        self.tracker = RepriseTracker(h) if reprise and h is not None and h.tiene_ruta else None
        self._strides_cache: tuple | None = None
        self.last: dict = {}

    # ------------------------------------------------------------------ muestra de un paso
    def _sample(self, st: LiveState) -> dict:
        X = np.asarray(st.X, float)
        ok = point_ok(st)
        h = float(st.heading)
        fwd = np.array([np.cos(h), np.sin(h), 0.0]) if np.isfinite(h) else None
        nan = float("nan")
        s = {"t": float(st.t), "speed": float(st.horse_speed), "heading": h,
             "xy": np.asarray(st.horse_xy, float).copy()}
        std = np.asarray(st.X_std, float)
        src = np.asarray(st.source)

        def good(idx, max_std, triang=False):
            """Todos los puntos fiables y con X_std ≤ max_std (y triangulados, si se pide)."""
            return all(ok[j] and std[j] <= max_std and (not triang or src[j] == SRC_TRIANGULATED) for j in idx)

        def length_ok(a, b, nominal):
            d = float(np.linalg.norm(a - b))
            return SEG_TOL[0] * nominal <= d <= SEG_TOL[1] * nominal

        # pelvis: media de las dos caderas (si falta una, la otra)
        hips = [j for j in (_LHIP, _RHIP) if ok[j]]
        pelvis = X[hips].mean(axis=0) if hips else None
        lean = head_drop = leg_off = hnp = nan
        if (fwd is not None and pelvis is not None and good(hips + [_NECK], _ang_std(SEG_M["tronco"]))
                and length_ok(X[_NECK], pelvis, SEG_M["tronco"])):
            tr = X[_NECK] - pelvis
            lean = np.degrees(np.arctan2(tr @ fwd, tr[2]))
            if good([_HEAD, _NECK], _ang_std(SEG_M["cabeza"])) and length_ok(X[_HEAD], X[_NECK], SEG_M["cabeza"]):
                hd = X[_HEAD] - X[_NECK]
                head_drop = np.degrees(np.arctan2(hd @ fwd, hd[2])) - lean
        heels = [X[hj] for hj in _HEEL if good([hj], POS_STD_M)]
        if fwd is not None and pelvis is not None and heels and good(hips, POS_STD_M):
            hh = np.mean(heels, axis=0)
            if length_ok(hh, pelvis, SEG_M["pierna"]):
                leg_off = float((hh - pelvis) @ fwd)
        hd_list = []
        for hj, tj in zip(_HEEL, _TOE):
            if good([hj, tj], _ang_std(SEG_M["pie"]), triang=True) and length_ok(X[tj], X[hj], SEG_M["pie"]):
                d = X[tj] - X[hj]
                a = np.degrees(np.arctan2(d[2], np.hypot(d[0], d[1])))
                if HEEL_RANGE_DEG[0] <= a <= HEEL_RANGE_DEG[1]:      # fuera de lo físico: error de medida
                    hd_list.append(a)
        heel_down = float(np.mean(hd_list)) if hd_list else nan
        left_h = np.array([-np.sin(h), np.cos(h), 0.0]) if np.isfinite(h) else None
        if (fwd is not None and good([_POLL, _NOSE], _ang_std(SEG_M["nasal"]))
                and length_ok(X[_NOSE], X[_POLL], SEG_M["nasal"])):
            n = X[_NOSE] - X[_POLL]
            hnp = np.degrees(np.arctan2(n @ fwd, -n[2]))
        hand_ok = good([_LHAND, _W], POS_STD_M) and np.linalg.norm(X[_LHAND] - X[_W]) <= HAND_MAX_M
        # en el marco del caballo (avance, izquierda, arriba): girar en una curva no es mover la mano
        hand = _to_horse(X[_LHAND] - X[_W], fwd, left_h) if hand_ok and fwd is not None else np.full(3, nan)
        hand_var = std[_LHAND] ** 2 + std[_W] ** 2 if hand_ok else nan
        if pelvis is not None and good(hips + [_BACK], POS_STD_M):
            seat = pelvis[2] - X[_BACK, 2]
            seat_var = np.mean(std[hips] ** 2) / len(hips) + std[_BACK] ** 2
        else:
            seat, seat_var = nan, nan
        torso_ok = ok[_TORSO] & (std[_TORSO] <= POS_STD_M)
        torso_z = np.where(torso_ok, X[_TORSO, 2], nan)
        # jinete montado: caderas cerca del dorso (events.detect_fall); umbrales de 0,35 y 1 m: basta 10 cm
        drop = horiz = nan
        if pelvis is not None and good(hips + [_W, _BACK], 0.10):
            drop = X[_W, 2] - pelvis[2]
            horiz = float(np.hypot(*(pelvis[:2] - X[_BACK, :2])))
        # posición fiable del caballo (para seguir la reprise): la cruz triangulada
        xy_ok = bool(ok[_W] and src[_W] == SRC_TRIANGULATED and std[_W] <= XY_STD_M and np.isfinite(s["xy"]).all())
        s["xy_ok"] = xy_ok
        # ---- ola 4 (ESPEC_AMATEUR §3.1): lateralidad del jinete, manos, codos, cuello, incurvación, rectitud ----
        left = np.array([-np.sin(h), np.cos(h), 0.0]) if np.isfinite(h) else None
        lat_lean = collapse = sh_rot = hand_h = hands_gap = hands_lvl = elbow_out = elbow_out_l = nan
        poll_h = head_bend = body_dev = rider_off = hoof_edge = two_hands = nan
        heel_rel = np.full(3, nan)
        # Las métricas LATERALES (inclinación de lado, jinete descolocado) necesitan las dos caderas: con una sola, la
        # "pelvis" es esa cadera, a media anchura (~16 cm) del centro, y el tronco sale ~16° inclinado de lado. Con 2
        # cámaras una cadera de una sola vista es lo normal: era el origen de los «Hombros nivelados» y «Al centro de
        # la silla» falsos del sintético de 2 cámaras y de la pista (verificación V11 y V12, ola 4)
        both_hips = len(hips) == 2
        if (left is not None and both_hips and good(hips + [_NECK], _ang_std(SEG_M["tronco"]))
                and length_ok(X[_NECK], pelvis, SEG_M["tronco"])):
            tr = X[_NECK] - pelvis
            lat_lean = np.degrees(np.arctan2(tr @ left, tr[2]))          # + hacia la izquierda
        sh_ok = good([_LSH, _RSH], _ang_std(SEG_M["hombros"])) and length_ok(X[_LSH], X[_RSH], SEG_M["hombros"])
        hip_ok = (good([_LHIP, _RHIP], _ang_std(SEG_M["caderas"]))
                  and length_ok(X[_LHIP], X[_RHIP], SEG_M["caderas"]))
        if sh_ok and hip_ok:
            def tilt(a, b):
                d = X[a] - X[b]
                return np.degrees(np.arctan2(d[2], np.hypot(d[0], d[1])))
            collapse = tilt(_LSH, _RSH) - tilt(_LHIP, _RHIP)      # con signo: se promedia y luego se toma |·|
        if sh_ok and fwd is not None:
            v = X[_LSH] - X[_RSH]
            sh_rot = np.degrees(np.arctan2(-(v @ fwd), v @ left))       # + girado a la izquierda (hombro izq. atrás)
        if good([_LHAND, _W], POS_STD_M) and np.linalg.norm(X[_LHAND] - X[_W]) <= HAND_MAX_M:
            hand_h = X[_LHAND, 2] - X[_W, 2]
        if good([_LHAND, _RHAND], POS_STD_M):
            hands_gap = float(np.linalg.norm(X[_LHAND] - X[_RHAND]))
            hands_lvl = abs(X[_LHAND, 2] - X[_RHAND, 2])
            two_hands = hands_gap
        if left is not None:
            outs = []
            for el, sh, sg in ((_LELB, _LSH, 1.0), (_RELB, _RSH, -1.0)):
                if good([el, sh], POS_STD_M):
                    outs.append(sg * float((X[el] - X[sh]) @ left))
                    if el == _LELB:
                        elbow_out_l = outs[-1]
            if outs:
                elbow_out = max(outs)
        heels_ok = [hj for hj in _HEEL if good([hj], POS_STD_M)]
        # los dos talones a la vez: si uno falta a ratos, la media salta 16 cm de lado y parece movimiento
        # respecto a la pelvis del jinete (no a la cruz): con la palanca corta, el error del rumbo no se convierte en
        # un falso movimiento lateral del talón
        if len(heels_ok) == 2 and pelvis is not None and len(hips) == 2 and good(hips, POS_STD_M) and fwd is not None:
            heel_rel = _to_horse(X[heels_ok].mean(axis=0) - pelvis, fwd, left)
        if good([_POLL, _W], POS_STD_M * 2):
            poll_h = X[_POLL, 2] - X[_W, 2]
        if good([_POLL, _W, _CROUP], _ang_std(SEG_M["cuello"])):
            ax = (X[_W] - X[_CROUP])[:2]
            nk = (X[_POLL] - X[_W])[:2]
            if np.linalg.norm(ax) > 0.5 and np.linalg.norm(nk) > 0.3:
                head_bend = np.degrees(np.arctan2(ax[0] * nk[1] - ax[1] * nk[0], ax @ nk))   # + cabeza a la izquierda
        # rectitud: cruz y grupa trianguladas y la posición (de la que sale el rumbo) medida en la cruz triangulada,
        # si la fusión lo dice: con la posición sacada del tronco o de una cámara, el rumbo se tuerce y parece que la
        # grupa se sale de la línea (verificación V5, 12-11: 19° falsos a 1,2 m de la pista)
        xy_src = st.meta.get("horse_xy_src") if isinstance(st.meta, dict) else None
        if (good([_W, _CROUP], _ang_std(SEG_M["dorso"]), triang=True) and np.isfinite(h)
                and xy_src in (None, "cruz_3d")):
            ax = (X[_W] - X[_CROUP])[:2]
            if np.linalg.norm(ax) > 0.6:
                body_dev = np.degrees(np.angle(np.exp(1j * (np.arctan2(ax[1], ax[0]) - h))))
        rider_off_sd = nan
        # «Al centro de la silla» (V11): caderas, cruz, grupa y dorso triangulados, y el eje del caballo coherente: el
        # dorso (bajo la silla) a menos de DORSO_EJE_M de la línea cruz-grupa. Con las 2 cámaras de la pista, la cruz o la
        # grupa mal colocadas desplazan el eje y el jinete entero (caderas, cuello y rodillas) parece 0,2-0,3 m a un
        # lado durante 0,5 s; entonces el dorso se sale de la línea 0,24-0,4 m (12-11, 275,8-276,3 s)
        if both_hips and good(hips + [_W, _CROUP, _BACK], 0.05, triang=True):
            ax = (X[_W] - X[_CROUP])[:2]
            n = np.linalg.norm(ax)
            lft = np.array([-ax[1], ax[0]]) / n if n > 0.6 else None
            # sin el dorso fiable no se comprueba el eje y no se mide: con el dorso opcional, el falso de la pista
            # vuelve (0,28 m a 276,1 s; en esos fotogramas el dorso no tiene dato)
            if lft is not None and abs(float((X[_BACK, :2] - X[_CROUP, :2]) @ lft)) <= DORSO_EJE_M:
                rider_off = float((pelvis[:2] - X[_CROUP, :2]) @ lft)
                # incertidumbre (1 sigma, m) de la desviación, propagada de X_std: la pelvis entra entera; la grupa y
                # la cruz, por el giro del eje, según dónde cae la pelvis entre las dos (a = 0 en la grupa, 1 en la
                # cruz). El Coach sube el umbral con ella (V11)
                a = float((pelvis[:2] - X[_CROUP, :2]) @ (ax / n)) / n
                rider_off_sd = float(np.sqrt((std[_LHIP] ** 2 + std[_RHIP] ** 2) / 4 + (1 - a) ** 2 * std[_CROUP] ** 2
                                             + a ** 2 * std[_W] ** 2))
        hd_edge = [arena_edge_distance(X[j, :2]) for j in _HOOVES if good([j], 0.10)]
        if len(hd_edge) >= 3:          # entrando por A: lo filtra el Coach (solo tras 3 s con los cascos dentro)
            # el tercero más cerca de la valla: con los cuatro fuera se descalifica (Art. 19); se avisa cuando ya
            # son tres los que la pisan. Con dos no: en un círculo de 20 m que toca la pista, los cascos de fuera
            # van sobre la línea (sintético: hasta 12 cm fuera) y no es un error
            hoof_edge = float(np.sort(hd_edge)[2])
        # caballo entero (puntos fiables, σ ≤ 10 cm) para las métricas de figura de roca.metrics.lateral en ventana
        hok = ok[:N_H] & (std[:N_H] <= 0.10)
        s["H"] = np.where(hok[:, None], X[:N_H], nan)
        s.update(lat_lean=lat_lean, collapse=collapse, sh_rot=sh_rot, hand_h=hand_h, hands_gap=hands_gap,
                 hands_lvl=hands_lvl, elbow_out=elbow_out, elbow_out_l=elbow_out_l, heel_rel=heel_rel, poll_h=poll_h, head_bend=head_bend,
                 body_dev=body_dev, rider_off=rider_off, rider_off_sd=rider_off_sd, hoof_edge=hoof_edge,
                 two_hands=two_hands)
        s.update(lean=lean, head_drop=head_drop, leg_off=leg_off, heel=heel_down, hnp=hnp, hand=hand,
                 hand_var=hand_var, seat=seat, seat_var=seat_var, torso_z=torso_z, drop=drop, horiz=horiz)
        return s

    # ------------------------------------------------------------------ utilidades de ventana
    def _since(self, span_s: float) -> list[dict]:
        t_now = self.buf[-1]["t"]
        return [s for s in self.buf if s["t"] > t_now - span_s - 1e-9]

    @property
    def rate(self) -> float:
        """Ritmo real de llegada de estados (Hz): la mediana de los intervalos, como mucho `fps`. La fusión puede ir
        más despacio que el vídeo; la regla de "la mitad de la ventana con datos" se mide contra este ritmo."""
        if len(self.buf) < 10:
            return self.fps
        t = np.fromiter((s["t"] for s in self.buf), float)
        dt = float(np.median(np.diff(t)))
        return min(self.fps, 1.0 / dt) if dt > 0 else self.fps

    def _n(self, span_s: float) -> int:
        return int(round(span_s * self.rate))

    def _mean(self, key: str, span_s: float) -> float | None:
        win = self._since(span_s)
        return _nanmean_ok(np.array([s[key] for s in win], float), self._n(span_s))

    def _vertical(self, span_s: float) -> tuple[np.ndarray, np.ndarray] | None:
        """Movimiento vertical medio del tronco del caballo (cada punto respecto a su mediana), o None."""
        win = self._since(span_s)
        Z = np.array([s["torso_z"] for s in win], float)          # (n, 9)
        if len(Z) < 4:
            return None
        cnt = np.isfinite(Z).sum(axis=0)
        cols = cnt >= MIN_FRAC * self._n(span_s)
        if cols.sum() < 3:
            return None
        Z = Z[:, cols] - np.nanmedian(Z[:, cols], axis=0)
        row_ok = np.isfinite(Z).sum(axis=1) >= 3
        if row_ok.sum() < MIN_FRAC * self._n(span_s):
            return None
        with warnings.catch_warnings():          # filas sin datos -> NaN, sin aviso
            warnings.simplefilter("ignore", RuntimeWarning)
            z = np.nanmean(np.where(row_ok[:, None], Z, np.nan), axis=1)
        t = np.array([s["t"] for s in win])
        return t[row_ok], z[row_ok]

    def _dominant_freq(self, span_s: float) -> tuple[float, float] | None:
        """(frecuencia Hz, amplitud m) del movimiento vertical del tronco en [1, 4] Hz."""
        v = self._vertical(span_s)
        if v is None:
            return None
        t, z = v
        rate = self.rate
        tg = np.arange(t[0], t[-1] + 1e-9, 1.0 / rate)
        if len(tg) < 8:
            return None
        zg = np.interp(tg, t, z)
        zg = zg - np.polyval(np.polyfit(tg - tg[0], zg, 1), tg - tg[0])
        win = np.hanning(len(zg))
        nfft = 512
        spec = np.abs(np.fft.rfft(zg * win, nfft))
        fr = np.fft.rfftfreq(nfft, 1.0 / rate)
        band = (fr >= 1.0) & (fr <= 4.0)
        if not band.any():
            return None
        i = int(np.argmax(np.where(band, spec, 0)))
        amp = 2 * spec[i] / win.sum()
        return float(fr[i]), float(amp)

    def _lockin_amp(self, key: str, var_key: str, f_hz: float, span_s: float) -> float | None:
        """Amplitud (m) de la serie `key` a la frecuencia f_hz (ajuste seno/coseno + recta), como cota inferior:
        se descuenta el sesgo del ruido de medida (la amplitud de puro ruido no es cero) y dos desviaciones típicas
        del estimador. Así, con más ruido el valor baja en vez de inventarse un rebote."""
        win = self._since(span_s)
        y = np.array([s[key] for s in win], float)
        t = np.array([s["t"] for s in win], float)
        okm = np.isfinite(y)
        if okm.sum() < MIN_FRAC * self._n(span_s) or okm.sum() < 8:
            return None
        t, y = t[okm], y[okm]
        w = 2 * np.pi * f_hz * (t - t[0])
        A = np.column_stack([np.cos(w), np.sin(w), np.ones_like(t), t - t[0]])
        c, *_ = np.linalg.lstsq(A, y, rcond=None)
        amp2 = c[0] ** 2 + c[1] ** 2
        var = np.nanmean([s[var_key] for s in win])
        if not np.isfinite(var):
            return None
        sd = np.sqrt(2 * var / len(y))            # desviación típica de cada coeficiente (a, b)
        amp2 -= 2 * sd ** 2                       # E[a²+b²] del ruido puro
        return float(max(np.sqrt(max(amp2, 0.0)) - 2 * sd, 0.0))

    def _hand_jitter(self, span_s: float, key: str = "hand") -> float | None:
        """Como posture.rider_posture (hand_jitter_m): paso bajo de 0,1 s menos la tendencia (aquí una recta en la
        ventana) y norma media. En vivo hay que protegerse de dos cosas:
          * ráfagas de error de la fusión (un punto mal triangulado unos frames): dispersión ROBUSTA (MAD) en vez
            de la media de cuadrados;
          * el ruido de medida, que no es movimiento de la mano: se estima de los propios datos (diferencias entre
            frames consecutivos, donde casi solo hay ruido) y se descuenta lo que deja pasar el paso bajo. `X_std`
            no sirve para esto: el Kalman causal suele ser más optimista que su error real."""
        win = self._since(span_s)
        H = np.array([s[key] for s in win], float)
        okm = np.isfinite(H).all(axis=1)
        if okm.sum() < MIN_FRAC * self._n(span_s) or okm.sum() < 8:
            return None
        t = np.array([s["t"] for s in win])[okm]
        H = H[okm]
        k = max(1, int(0.1 * self.rate))
        tt = t - t[0]
        res = H - np.column_stack([np.polyval(np.polyfit(tt, H[:, d], 1), tt) for d in range(3)])
        lp = uniform_filter1d(res, k, axis=0, mode="nearest")

        def mad_var(x):
            return (1.4826 * np.median(np.abs(x - np.median(x, axis=0)), axis=0)) ** 2

        var_tot = float(np.sum(mad_var(lp)))
        var_noise = float(np.sum(mad_var(np.diff(res, axis=0)))) / 2.0     # var(Δ) = 2σ² para ruido blanco
        var_sig = max(var_tot - var_noise / k, 0.0)
        return float(np.sqrt(var_sig) * np.sqrt(8 / (3 * np.pi)))   # norma media ≈ 0,92·RMS (3 ejes gaussianos)

    def frac(self, key: str, span_s: float) -> float:
        """Fracción de los estados de los últimos `span_s` con el dato `key` fiable (verificación F12: la persistencia
        de un aviso no puede apoyarse en unos pocos estados buenos entre muchos malos)."""
        if not self.buf:
            return 0.0
        win = self._since(span_s)
        n = max(self._n(span_s), len(win), 1)
        return float(sum(1 for s in win if np.all(np.isfinite(s[key]))) / n)

    def _turn_rate(self, span_s: float = 1.0) -> float | None:
        """Giro del caballo (°/s, + a la izquierda) en el último `span_s`, del rumbo."""
        win = [s for s in self._since(span_s) if np.isfinite(s["heading"])]
        if len(win) < MIN_FRAC * self._n(span_s) or len(win) < 3:
            return None
        t = np.array([s["t"] for s in win])
        hd = np.unwrap([s["heading"] for s in win])
        if t[-1] - t[0] < 0.5 * span_s:
            return None
        return float(np.degrees(hd[-1] - hd[0]) / (t[-1] - t[0]))

    def _asymmetry(self, span_s: float, f_hz: float) -> float | None:
        """Irregularidad del trote (%): amplitud del movimiento vertical del tronco a la MITAD de su frecuencia (la del
        tranco) respecto a la de su frecuencia. Al trote las dos diagonales suben y bajan igual: sin componente a f/2.
        Si una media zancada es más larga o más alta que la otra (pérdida de ritmo, cojera), aparece f/2. Es un
        ajuste seno/coseno (como el rebote del asiento): reacciona en ~1 s y el ruido casi no cuela."""
        v = self._vertical(span_s)
        if v is None or not np.isfinite(f_hz) or f_hz <= 0:
            return None
        t, z = v
        if len(t) < 8:
            return None
        tt = t - t[0]

        def amp(f):
            w = 2 * np.pi * f * tt
            A = np.column_stack([np.cos(w), np.sin(w), np.ones_like(tt), tt])
            c, *_ = np.linalg.lstsq(A, z, rcond=None)
            return float(np.hypot(c[0], c[1]))
        # referencia: la amplitud total del movimiento (no la del ajuste a f, que baja si f está algo desviada)
        zd = z - np.polyval(np.polyfit(tt, z, 1), tt)
        a1 = float(np.sqrt(2) * np.std(zd))
        if a1 < TROT_BOB_M * 0.5:
            return None
        return float(100 * amp(f_hz / 2) / a1)

    def _irregularity(self, span_s: float, f_hz: float) -> float | None:
        """Irregularidad del ritmo (%): variación robusta (MAD) de los intervalos entre máximos sucesivos del movimiento
        vertical del tronco, a la frecuencia del aire. Un caballo regular sube y baja con intervalos iguales; la
        cojera o la pérdida de ritmo los alterna largo/corto (USDF, IRREGULAR)."""
        v = self._vertical(span_s)
        if v is None or not np.isfinite(f_hz) or f_hz <= 0:
            return None
        t, z = v
        tg = np.arange(t[0], t[-1] + 1e-9, 1.0 / self.rate)
        if len(tg) < 10:
            return None
        zg = np.interp(tg, t, z)
        zg = uniform_filter1d(zg, max(1, int(0.08 * self.rate)))
        zg = zg - uniform_filter1d(zg, max(3, int(round(self.rate / f_hz))))     # quita la deriva (un periodo)
        # cruces por cero hacia arriba, interpolados: uno por periodo del movimiento vertical
        up = np.where((zg[:-1] < 0) & (zg[1:] >= 0))[0]
        tc = tg[up] + (tg[up + 1] - tg[up]) * (-zg[up] / (zg[up + 1] - zg[up] + 1e-12))
        per = 1.0 / f_hz
        keep = [tc[0]] if len(tc) else []
        for x in tc[1:]:
            if x - keep[-1] > 0.6 * per:          # cruces espurios por ruido dentro de un mismo periodo
                keep.append(x)
        iv = np.diff(keep)
        if len(iv) < 5:
            return None
        # diferencias entre intervalos consecutivos (no la dispersión de todos): el cambio lento de tempo en una
        # esquina o en una transición no cuenta; la alternancia largo/corto, sí
        dv = np.diff(iv)
        return float(100 * 1.4826 * np.median(np.abs(dv)) / np.sqrt(2) / np.median(iv))

    # ------------------------------------------------------------------ figura y galope (roca.metrics.lateral)
    def horse_window(self, span_s: float) -> tuple[np.ndarray, np.ndarray] | None:
        """(t, H) del caballo en los últimos `span_s` en una rejilla regular, con los huecos cortos interpolados. None si
        el tronco (cruz, dorso, grupa, pecho) no está en el 80 % de la ventana."""
        win = self._since(span_s)
        if len(win) < 8:
            return None
        t = np.array([s["t"] for s in win])
        H = np.array([s["H"] for s in win])                 # (n, 26, 3)
        torso = [_W, _BACK, _CROUP, hidx("chest")]
        if np.isfinite(H[:, torso, 0]).all(axis=1).mean() < 0.8 or t[-1] - t[0] < 0.6 * span_s:
            return None
        tg = np.arange(t[0], t[-1] + 1e-9, 1.0 / self.rate)
        out = np.full((len(tg), H.shape[1], 3), np.nan)
        for j in range(H.shape[1]):
            okj = np.isfinite(H[:, j, 0])
            if okj.sum() >= 0.5 * len(t):
                for d in range(3):
                    out[:, j, d] = np.interp(tg, t[okj], H[okj, j, d])
        return tg, out

    def ejes_window(self, span_s: float):
        """`roca.metrics.lateral.ejes` (rumbo del cuerpo, del avance y del cuello) sobre la ventana: (t, H, E)."""
        hw = self.horse_window(span_s)
        if hw is None:
            return None
        from ..metrics import lateral
        t, H = hw
        if len(t) < int(1.0 * self.rate) + 2:      # savgol de 1 s en kinematics.horse_frame
            return None
        return t, H, lateral.ejes(H, self.rate)

    def strides(self, span_s: float = 3.0) -> list[dict] | None:
        """Trancos de la ventana con su aire y mano de galope (`gait.detect_contacts` + `classify_strides`, los del
        análisis de después) y sus instantes absolutos. Se recalcula cada 0,2 s."""
        if self.buf and self._strides_cache is not None and self.buf[-1]["t"] - self._strides_cache[0] < 0.2:
            return self._strides_cache[1]
        res = None
        ew = self.ejes_window(span_s)
        if ew is not None:
            from ..metrics.gait import classify_strides, detect_contacts
            t, H, E = ew
            hooves = [hidx(f"{leg}_hoof") for leg in ("LF", "RF", "LH", "RH")]
            if np.isfinite(H[:, hooves, 2]).all():
                st = classify_strides(detect_contacts(H, self.rate), E["speed"], self.rate)
                res = [{**x, "t0": float(t[x["f0"]]), "t1": float(t[min(x["f1"], len(t) - 1)])} for x in st]
        self._strides_cache = (self.buf[-1]["t"] if self.buf else 0.0, res)
        return res

    def lead(self, span_s: float = 3.0, n_last: int = 2) -> tuple[str | None, list]:
        """Mano del galope ("canter_L"/"canter_R") de los últimos `n_last` trancos de galope clasificados, si
        coinciden; y la lista de trancos."""
        st = self.strides(span_s) or []
        can = [x for x in st if x["gait"].startswith("canter")]
        last = can[-n_last:]
        if len(last) < n_last or len({x["gait"] for x in last}) != 1:
            return None, st
        return last[-1]["gait"], st

    def _track_speed(self, span_s: float = 1.0) -> float | None:
        """Velocidad (m/s) comprobada con la trayectoria: desplazamiento de las posiciones fiables (cruz triangulada)
        en el último `span_s`. None si hay pocas o si entre dos seguidas hay un salto imposible (> 12 m/s): en la
        pista, la cruz mal triangulada salta 10 m en 0,3 s y la velocidad del filtro se dispara."""
        win = [s for s in self._since(span_s) if s["xy_ok"]]
        if len(win) < MIN_FRAC * self._n(span_s) or len(win) < 3:
            return None
        t = np.array([s["t"] for s in win])
        xy = np.array([s["xy"] for s in win])
        step = np.hypot(*np.diff(xy, axis=0).T) / np.maximum(np.diff(t), 1e-3)
        if (step > 12.0).any() or t[-1] - t[0] < 0.5 * span_s:
            return None
        return float(np.hypot(*(xy[-1] - xy[0])) / (t[-1] - t[0]))

    def _speed(self) -> float | None:
        return self._mean("speed", SPEED_S)

    def _gait_raw(self, speed: float | None, fq: tuple | None) -> str | None:
        if speed is None:
            return None
        if speed < HALT_SPEED:
            return "halt"
        if speed < WALK_MAX:
            # velocidad de paso pero rebote claro de trote: una de las dos medidas está mal (en la pista, la velocidad
            # de una sola cámara se queda corta con el caballo rápido junto a ella, verificación F1). Mejor no saber.
            if fq is not None and fq[0] >= TROT_MIN_HZ and fq[1] >= TROT_BOB_M:
                return None
            return "walk"
        if fq is None or fq[1] < 0.004:      # sin rebote medible: solo la velocidad
            return "canter" if speed > 3.8 else None
        f = fq[0]
        if f >= TROT_MIN_HZ:
            return "trot"
        return "walk" if speed < 2.1 else "canter"

    def _circle(self) -> tuple[float, float, float, np.ndarray] | None:
        """(diámetro m, giro °, rms m, centro) del arco de los últimos CIRCLE_S s, o None.

        El giro se mide con la propia trayectoria (ángulo barrido alrededor del centro ajustado, muestreado a 5 Hz),
        no con el rumbo: el rumbo en vivo es mucho más ruidoso que la posición."""
        win = self._since(CIRCLE_S)
        xy = np.array([s["xy"] for s in win], float)
        okm = np.isfinite(xy).all(axis=1)
        if okm.sum() < 0.8 * self._n(CIRCLE_S):
            return None
        t = np.array([s["t"] for s in win], float)[okm]
        xy = xy[okm]
        if t[-1] - t[0] < 0.8 * CIRCLE_S:
            return None
        center, r, rms = fit_circle(xy)
        if not np.isfinite(r) or rms > CIRCLE_MAX_RMS_M or r > 15.0:
            return None
        tg = np.arange(t[0], t[-1] + 1e-9, 0.2)
        px, py = np.interp(tg, t, xy[:, 0]) - center[0], np.interp(tg, t, xy[:, 1]) - center[1]
        ang = np.unwrap(np.arctan2(py, px))
        turn = float(np.degrees(ang[-1] - ang[0]))
        if abs(turn) < CIRCLE_MIN_TURN_DEG:
            return None
        if np.mean(np.sign(np.diff(ang)) == np.sign(turn)) < 0.9:    # giro sostenido en un solo sentido
            return None
        return 2 * r, turn, rms, center

    # ------------------------------------------------------------------ API
    def update(self, st: LiveState) -> dict:
        s = self._sample(st)
        if self.buf and s["t"] <= self.buf[-1]["t"]:
            return self.last       # estado repetido o desordenado: no cambia nada
        self.buf.append(s)
        while self.buf and self.buf[0]["t"] < s["t"] - self.long_s - 1e-9:
            self.buf.popleft()
        W = self.window_s
        speed = self._speed()
        fq = self._dominant_freq(min(W, GAIT_S))
        g = self._gait_raw(speed, fq)
        self.raw_gait.append((s["t"], g))
        while self.raw_gait and self.raw_gait[0][0] < s["t"] - GAIT_VOTE_S - 1e-9:
            self.raw_gait.popleft()
        votes = [x for _, x in self.raw_gait]
        gait = max(set(votes), key=votes.count) if votes else None
        if gait is not None and votes.count(gait) < 0.6 * len(votes):
            gait = None
        seat = None
        if fq is not None and gait in ("trot", "canter"):
            a = self._lockin_amp("seat", "seat_var", fq[0], 1.5 * W)
            seat = None if a is None else 100 * a
        hj = self._hand_jitter(1.5 * W)
        lj = self._hand_jitter(W, key="heel_rel")       # 2 s: la pierna del sintético es rígida, sin vaivén propio
        irr = self._asymmetry(IRREG_S, fq[0]) if fq is not None and gait == "trot" else None
        circ = self._circle()
        out = {
            "t": s["t"],
            "rider_lean_deg": self._mean("lean", POSTURE_S),
            "rider_head_drop_deg": self._mean("head_drop", POSTURE_S),
            "heel_down_deg": self._mean("heel", POSTURE_S),
            "leg_offset_m": self._mean("leg_off", POSTURE_S),
            "hand_jitter_cm": None if hj is None else 100 * hj,
            "seat_bounce_cm": seat,
            "hnp_deg": self._mean("hnp", POSTURE_S),
            "speed_ms": speed,
            "track_speed_ms": self._track_speed(),
            "gait": gait,
            "gait_freq_hz": None if fq is None else fq[0],
            "bob_amp_cm": None if fq is None else 100 * fq[1],
            "circle_diam_m": None if circ is None else float(circ[0]),
            "circle_turn_deg": None if circ is None else float(circ[1]),
            "circle_center": None if circ is None else [float(circ[3][0]), float(circ[3][1])],
            "rider_lat_lean_deg": self._mean("lat_lean", POSTURE_S),
            "rider_collapse_deg": _abs(self._mean("collapse", POSTURE_S)),
            "rider_shoulder_rot_deg": self._mean("sh_rot", POSTURE_S),
            "hand_height_m": self._mean("hand_h", POSTURE_S),
            "hands_gap_m": self._mean("hands_gap", POSTURE_S),
            "hands_level_m": self._mean("hands_lvl", POSTURE_S),
            "rhand_lhand_m": self._mean("two_hands", TWO_HANDS_S),
            "elbow_out_m": self._mean("elbow_out", POSTURE_S),
            # solo el codo izquierdo (el de las riendas a una mano: la derecha puede ir suelta o en el muslo)
            "elbow_out_left_m": self._mean("elbow_out_l", POSTURE_S),
            "leg_jitter_cm": None if lj is None else 100 * lj,
            "poll_height_m": self._mean("poll_h", POSTURE_S),
            "head_bend_deg": self._mean("head_bend", POSTURE_S),
            "body_dev_deg": self._mean("body_dev", POSTURE_S),
            "rider_lat_off_m": self._mean("rider_off", POSTURE_S),
            "rider_lat_off_sd_m": self._mean("rider_off_sd", POSTURE_S),
            "hoof_edge_m": self._mean("hoof_edge", EDGE_S),
            "irregularity_pct": irr,
            "turn_rate_dps": self._turn_rate(),
            "rider_drop_m": self._mean("drop", 1.0),
            "rider_horiz_m": self._mean("horiz", 1.0),
            "track_dist_m": track_distance(s["xy"]) if np.isfinite(s["xy"]).all() else None,
            "heading": s["heading"] if np.isfinite(s["heading"]) else None,
            "xy": s["xy"] if np.isfinite(s["xy"]).all() else None,
            "movement": None, "movement_s": None, "next_letter": None, "next_letter_dist_m": None,
        }
        if self.tracker is not None:
            self.tracker.update(s["t"], s["xy"] if s["xy_ok"] else None)
            mv = self.tracker.movement
            if mv is not None:
                out["movement"] = mv.n
                out["movement_s"] = self.tracker.elapsed(s["t"])
                name, p = self.tracker.next_letter()
                if name is not None:
                    out["next_letter"] = name
                    out["next_letter_dist_m"] = (float(np.hypot(*(s["xy"] - p))) if out["xy"] is not None
                                                 else None)
        self.last = out
        return out
