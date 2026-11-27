"""Motor de avisos del modo en vivo: decide qué corrección decir al jinete, cuándo y con qué prioridad
(ESPEC §4.4). Un aviso equivocado frustra y uno a destiempo puede ser peligroso: ante la duda, callar.

Cada regla mira una métrica de `LiveMetrics` y tiene umbral de entrada y de salida (histéresis):
  * se activa al pasar el umbral de entrada y se desactiva al volver por debajo del de salida;
  * solo es candidata si lleva activa `persist_s` seguidos y ahora mismo pasa el umbral de entrada;
  * con la métrica en None (dato no fiable) la regla se apaga: nunca se avisa con None.
Entre los candidatos listos:
  * seguridad > aire > figura > postura (PRIORITY_*); a igual prioridad, el que más se pasa del umbral;
  * como mucho un aviso cada `min_gap_s`, salvo seguridad y aire, que solo esperan GAIT_GAP_S (1,5 s) desde el
    anterior; nunca antes de que acabe de sonar la frase anterior (speech_s);
  * cada frase respeta su `cooldown_s` del catálogo;
  * una regla más prioritaria a punto de cumplir su persistencia hace esperar a las menos prioritarias;
  * silencio, salvo seguridad: en paradas, en los 3 primeros segundos con datos (6 s para mano y asiento, que
    usan una ventana de 3 s) y durante una transición de aire y los 2 s siguientes. Las rupturas de aire no se
    callan tras la transición: la transición es justamente el error del que avisan;
  * si una frase se repite, su cooldown se dobla (×2, ×4) mientras se repita en los últimos 2 min.
Umbrales por defecto: los de `roca/offline/scoring.py` donde existen (tronco 8°, pierna 12 cm, círculo, galope largo); ver
THRESHOLDS para los que se separan y por qué. `thresholds={"clave": (entrada, salida)}` los cambia; un número solo
cambia la entrada con la misma histéresis; None desactiva la regla.

`Coach.log` guarda cada candidato evaluado: cuándo empieza, si se emitió y, si no, por qué se descartó
("persistencia", "cooldown", "separacion", "prioridad", "silencio_transicion", "silencio_parada",
"dato_no_fiable", "fuera_de_contexto", "silencio_arranque"). Para no llenar el registro se anota cada cambio de
motivo, no cada paso.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from ..offline.protocol import MOVEMENTS, TP
from .catalog import CATALOG
from .contracts import PRIORITY_GAIT, PRIORITY_SAFETY, Cue, LiveState
from .metrics import HALT_SPEED, LiveMetrics

# (entrada, salida). "below" = el error es quedar por debajo.
THRESHOLDS: dict[str, tuple[float, float] | None] = {
    "lean_fwd_deg": (8.0, 6.0),         # scoring: nota D, tronco > 8° adelante
    "lean_back_deg": (-8.0, -6.0),      # simétrico (scoring no lo mira; el tronco atrás es igual de incorrecto)
    "head_drop_deg": (25.0, 18.0),
    # scoring descuenta con el talón POR ENCIMA de la punta (< 0°) de media en la sesión. En vivo se avisa antes,
    # con el talón casi plano (< 3°): el aviso sirve para corregir, no para puntuar. El ideal va a 12° ± 3°.
    "heel_down_deg": (3.0, 5.0),
    "leg_fwd_m": (0.12, 0.09),          # scoring: |pierna| > 12 cm
    "leg_back_m": (-0.12, -0.09),
    # scoring: mano > 4,5 cm, pero como MEDIA de toda la sesión. La ventana de 3 s varía más: en el ideal (mano a
    # 1,9 cm de media) llega a 4,9 cm con estados verdad+2 cm y a 5,7 cm con la fusión real; en el demo (2,7 cm de
    # media, que el informe no descuenta) a 6,7 cm. Con 7 cm avisa a una mano de ≈ 5,6 cm de media (sintético con
    # hand_jitter = 0,045) en sus peores tramos.
    "hand_jitter_cm": (7.0, 5.5),
    "seat_bounce_cm": (1.2, 0.8),       # cota inferior de la amplitud al ritmo del trote (metrics._lockin_amp)
    # scoring descuenta con la media del ejercicio < 0°. En una ventana de 0,6 s el ideal baja a 0,0°: se pide -2°.
    "hnp_deg": (-2.0, 0.0),
    "circle_err_pct": (10.0, 7.0),      # scoring descuenta desde ±5 % (0,5 pt) y más a partir de 10 %
    "line_dev_m": (0.75, 0.5),          # scoring: rms > 0,25 m; aquí desviación puntual sostenida
    "ext_ratio": (1.15, 1.2),           # scoring: galope largo < ×1,2 la velocidad de trabajo
    "overspeed_ms": (6.5, 6.0),
    "rider_off": (1.0, 0.8),            # max(caída/0,35 m, distancia/1 m), events.detect_fall
    "trot_speed_ms": None,              # p. ej. (2.5, 2.8): desactivado (depende del caballo)
    "anticipate_m": None,               # p. ej. (6.0, 9.0): avisos anticipados de transición/parada, desactivado
}
GAIT_PERSIST_S = 1.0       # ruptura de aire: tiempo con el aire equivocado (además del retardo del estimador)
GAIT_MARGIN_S = 2.5        # no se juzga el aire en los primeros 2,5 s de un ejercicio (transición de entrada)
SILENCE_AFTER_TRANSITION_S = 2.0
TRANSITION_DEBOUNCE_S = 0.4
ESCALATE_WINDOW_S = 120.0
# Avisos de aire (decisión del usuario, 26-11, ESPEC §3): no esperan a min_gap_s, solo a que termine de sonar la
# frase anterior. Romper el aire es lo que más penaliza y dura pocos segundos.
GAIT_GAP_S = 1.5
# Duración estimada de una frase (verificación F8): arranque de `say` (0,42 s medido por roca-voz) + palabras a
# 2,8/s (la estimación de WebSpeaker) + margen. Ningún aviso sale antes de que acabe de sonar el anterior.
SPEECH_START_S = 0.45
SPEECH_WPS = 2.8
SPEECH_MARGIN_S = 0.3
GAIT_STALE_S = 1.0         # sin aire medido durante 1 s, el aire confirmado se olvida
WARMUP_S = 3.0             # al empezar, el filtro de la fusión aún converge y las ventanas están a medio llenar
_LONG_WINDOW_RULES = {"manos_quietas", "acompana_cadera"}   # ventana de 1,5·window_s: esperan además esa ventana
_ORDER = {"walk": 0, "trot": 1, "canter": 2}
_GAIT_BREAK = ("mantener_galope", "mantener_trote", "vuelve_trote", "vuelve_paso")
# reglas que solo existen en un tramo de la reprise (círculo, línea, galope largo...): su None es "fuera de
# contexto", no "dato no fiable"
_CONTEXT_RULES = set(_GAIT_BREAK) | {"circulo_grande", "circulo_pequeno", "linea_recta", "alarga_galope",
                                     "mas_impulsion", "prepara_transicion", "prepara_parada", "acompana_cadera",
                                     "jinete_fuera"}


def speech_s(text: str) -> float:
    """Segundos estimados desde que se manda la frase hasta que termina de sonar."""
    return SPEECH_START_S + len(text.split()) / SPEECH_WPS + SPEECH_MARGIN_S


def _fam(g: str) -> str:
    return "canter" if g.startswith("canter") else g


@dataclass
class _RuleState:
    active: bool = False
    t_on: float = 0.0
    emitted: bool = False      # se emitió en este episodio
    last_reason: str | None = None
    value: float | None = None


class Coach:
    """Cumple CoachProto. `update(state)` devuelve 0 o 1 avisos."""

    def __init__(self, fps: float, catalog: dict | None = None, min_gap_s: float = 4.5, persist_s: float = 1.0,
                 thresholds: dict | None = None, window_s: float = 2.0, reprise: bool = True):
        self.fps = float(fps)
        self.catalog = CATALOG if catalog is None else catalog
        self.min_gap_s = float(min_gap_s)
        self.persist_s = float(persist_s)
        self.th = dict(THRESHOLDS)
        for k, v in (thresholds or {}).items():
            if v is not None and np.isscalar(v):     # un número: umbral de entrada con la histéresis por defecto
                base = THRESHOLDS.get(k)
                d = (base[1] - base[0]) if base else 0.0
                v = (float(v), float(v) + d)
            self.th[k] = v
        self.metrics = LiveMetrics(fps, window_s=window_s, reprise=reprise)
        self.log: list[dict] = []
        self.cues: list[Cue] = []
        self.state: dict[str, _RuleState] = {}
        self.last_emit: dict[str, float] = {}
        self.emit_times: dict[str, list[float]] = {}
        self.last_any = -np.inf
        self.last_speech_s = 0.0          # duración estimada de la última frase (para no pisarla)
        self._t_gait_seen = -np.inf
        self.gait: str | None = None          # aire actual (con antirrebote)
        self._gait_cand: tuple[str, float] | None = None
        self.t_transition = -np.inf
        self.ever_mounted_s = 0.0
        self._t_prev: float | None = None
        self._dt = 0.0
        self.t_first: float | None = None      # primer estado con caballo a la vista
        self._canter_speeds: list[float] = []  # velocidades de galope de trabajo (referencia del galope largo)
        self.m: dict = {}

    # ------------------------------------------------------------------ contexto
    def _track_gait(self, t: float, g: str | None) -> None:
        if g is not None:
            self._t_gait_seen = t
        elif self.gait is not None and t - self._t_gait_seen > GAIT_STALE_S:
            # el aire caduca si la ventana deja de sostenerlo (verificación F1): no se juzga con un aire viejo
            self.gait = None
            self.t_transition = t
        if g is None or g == self.gait:
            self._gait_cand = None
            return
        if self._gait_cand is None or self._gait_cand[0] != g:
            self._gait_cand = (g, t)
        elif t - self._gait_cand[1] >= TRANSITION_DEBOUNCE_S:
            if self.gait is not None:
                self.t_transition = self._gait_cand[1]
            else:
                self.t_transition = t          # arranque: también hay que esperar a que se asiente
            self.gait = g
            self._gait_cand = None

    # ------------------------------------------------------------------ reglas
    def _values(self, m: dict, t: float) -> dict[str, tuple[float | None, tuple | None, str]]:
        """key -> (valor o None, (entrada, salida), sentido "above"/"below")."""
        th = self.th
        out: dict = {}
        moving = self.gait in ("walk", "trot", "canter")

        def put(key, val, thr_key, sense):
            thr = thr_key if isinstance(thr_key, tuple) else th.get(thr_key)
            if key in self.catalog and thr is not None:
                out[key] = (val, thr, sense)

        # seguridad
        ro = None
        if m["rider_drop_m"] is not None and m["rider_horiz_m"] is not None:
            ro = max(m["rider_drop_m"] / 0.35, m["rider_horiz_m"] / 1.0)
            if ro < 1.0:
                self.ever_mounted_s += self._dt   # solo vigila caídas si antes ha ido montado ≥ 1 s
        put("jinete_fuera", ro if self.ever_mounted_s >= 1.0 else None, "rider_off", "above")
        # la velocidad del filtro y la de la trayectoria fiable tienen que coincidir en que va rápido (en la pista, un
        # salto de la cruz mal triangulada da 10 m/s de velocidad falsa)
        fast = (min(m["speed_ms"], m["track_speed_ms"]) if m["speed_ms"] is not None
                and m["track_speed_ms"] is not None else None)
        put("caballo_rapido", fast, "overspeed_ms", "above")

        # postura (solo en movimiento)
        lean = m["rider_lean_deg"] if moving else None
        put("tronco_adelante", lean, "lean_fwd_deg", "above")
        put("tronco_atras", lean, "lean_back_deg", "below")
        put("mira_adelante", m["rider_head_drop_deg"] if moving else None, "head_drop_deg", "above")
        put("talon_abajo", m["heel_down_deg"] if moving else None, "heel_down_deg", "below")
        leg = m["leg_offset_m"] if moving else None
        put("pierna_atras", leg, "leg_fwd_m", "above")
        put("pierna_cincha", leg, "leg_back_m", "below")
        put("manos_quietas", m["hand_jitter_cm"] if moving else None, "hand_jitter_cm", "above")
        put("acompana_cadera", m["seat_bounce_cm"] if self.gait == "trot" else None, "seat_bounce_cm", "above")
        put("nariz_adelante", m["hnp_deg"] if moving else None, "hnp_deg", "below")

        # reprise: aire, figura
        mv = MOVEMENTS[m["movement"] - 1] if m["movement"] is not None else None
        self._gait_rules(m, mv, put)
        self._figure_rules(m, mv, put)
        self._speed_rules(m, mv, put)
        return out

    def _gait_rules(self, m, mv, put):
        keys = ("mantener_galope", "mantener_trote", "vuelve_trote", "vuelve_paso")
        vals = {k: None for k in keys}
        g = self.gait
        # el aire de la ventana actual tiene que existir y coincidir con el confirmado, con velocidad y frecuencia
        # medidas: nunca se avisa de aire con datos None o caducados (ESPEC §4.4, verificación F1)
        measured = (m["gait"] is not None and m["gait"] == g and m["speed_ms"] is not None
                    and m["gait_freq_hz"] is not None)
        if (measured and mv is not None and mv.gaits and g in _ORDER and m["movement_s"] is not None
                and m["movement_s"] >= GAIT_MARGIN_S):
            allowed = {_fam(x) for x in mv.gaits if x != "halt"}
            if "halt" in mv.gaits:
                # ejercicio con parada: el paso es el camino a la parada y la salida de ella, no una ruptura
                allowed.add("walk")
            for k in keys:
                vals[k] = 0.0
            if allowed and g not in allowed:
                # el aire permitido más cercano al que lleva
                exp = min(allowed, key=lambda a: abs(_ORDER[a] - _ORDER[g]))
                if _ORDER[exp] > _ORDER[g]:
                    k = "mantener_galope" if exp == "canter" else "mantener_trote"
                else:
                    k = "vuelve_trote" if exp == "trot" else "vuelve_paso"
                vals[k] = 1.0
        for k in keys:
            put(k, vals[k], (0.5, 0.5), "above")     # 1 = aire equivocado, 0 = correcto

    def _figure_rules(self, m, mv, put):
        circ_big = circ_small = line = None
        prep_t = prep_h = None
        xy = m["xy"]
        if mv is not None and xy is not None:
            for ck in mv.checks:
                if ck["type"] == "circle" and m["circle_diam_m"] is not None:
                    c = np.asarray(m["circle_center"])
                    same_dir = (m["circle_turn_deg"] > 0) == (ck["dir"] == "L")
                    if same_dir and np.hypot(*(c - np.asarray(ck["center"]))) < 3.0:
                        err = 100 * (m["circle_diam_m"] - ck["diameter"]) / ck["diameter"]
                        circ_big = circ_small = err
                elif ck["type"] == "line" and m["heading"] is not None:
                    a, b = np.asarray(TP[ck["from"]], float), np.asarray(TP[ck["to"]], float)
                    u = (b - a) / np.linalg.norm(b - a)
                    s = float((xy - a) @ u) / np.linalg.norm(b - a)
                    lat = float((xy - a) @ np.array([-u[1], u[0]]))
                    hd = np.array([np.cos(m["heading"]), np.sin(m["heading"])])
                    if 0.15 <= s <= 0.85 and hd @ u > np.cos(np.radians(25)) and abs(lat) < 3.0:
                        line = abs(lat)
            if m["next_letter"] is not None and m["next_letter_dist_m"] is not None:
                kinds = {ck["type"] for ck in mv.checks if ck.get("at") == m["next_letter"]}
                if "transition" in kinds:
                    prep_t = m["next_letter_dist_m"]
                elif "halt" in kinds:
                    prep_h = m["next_letter_dist_m"]
        put("circulo_grande", circ_big, "circle_err_pct", "above")
        th = self.th.get("circle_err_pct")
        if th is not None:
            put("circulo_pequeno", circ_small, (-th[0], -th[1]), "below")
        put("linea_recta", line, "line_dev_m", "above")
        put("prepara_transicion", prep_t, "anticipate_m", "below")
        put("prepara_parada", prep_h, "anticipate_m", "below")

    def _speed_rules(self, m, mv, put):
        sp = m["speed_ms"]
        # referencia del galope largo: galope de trabajo de los ejercicios anteriores
        ext = None
        if sp is not None and self.gait == "canter":
            if mv is not None and mv.n == 12 and m["xy"] is not None:
                a, b = np.asarray(TP["K"], float), np.asarray(TP["H"], float)
                u = (b - a) / np.linalg.norm(b - a)
                s = float((m["xy"] - a) @ u) / float(np.linalg.norm(b - a))
                lat = abs(float((m["xy"] - a) @ np.array([-u[1], u[0]])))
                if 0.3 <= s <= 0.95 and lat < 2.0 and len(self._canter_speeds) >= int(3 * self.fps):
                    ext = sp / float(np.median(self._canter_speeds[-int(60 * self.fps):]))
            elif mv is None or mv.n != 12:
                self._canter_speeds.append(sp)
        put("alarga_galope", ext, "ext_ratio", "below")
        trot = None
        if sp is not None and self.gait == "trot" and m["heading"] is not None:
            win = self.metrics._since(2.0)
            hd = np.unwrap([s["heading"] for s in win if np.isfinite(s["heading"])])
            sps = [s["speed"] for s in win if np.isfinite(s["speed"])]
            if (len(hd) > 10 and abs(np.degrees(hd[-1] - hd[0])) < 15 and len(sps) > 10
                    and sps[-1] - sps[0] > -0.6 and self.metrics.last.get("t", 0) - self.t_transition > 3.0):
                trot = sp
        put("mas_impulsion", trot, "trot_speed_ms", "below")

    # ------------------------------------------------------------------ API
    def update(self, st: LiveState) -> list[Cue]:
        t = float(st.t)
        if self._t_prev is not None and t <= self._t_prev:
            return []
        self._dt = 0.0 if self._t_prev is None else min(t - self._t_prev, 0.5)
        self._t_prev = t
        m = self.metrics.update(st)
        self.m = m
        self._track_gait(t, m["gait"])
        vals = self._values(m, t)

        halted = (m["speed_ms"] is not None and m["speed_ms"] < HALT_SPEED) or self.gait == "halt"
        if self.t_first is None and m["speed_ms"] is not None:
            self.t_first = t
        since_first = -np.inf if self.t_first is None else t - self.t_first
        # transición reciente, o en curso: el estimador duda (aire None) o ya ve otro aire que aún no ha confirmado
        in_transition = (t - self.t_transition < SILENCE_AFTER_TRANSITION_S or self._gait_cand is not None
                         or (m["gait"] is None and self.gait is not None))
        ready = []
        for key in self.catalog:
            rs = self.state.setdefault(key, _RuleState())
            val, thr, sense = vals.get(key, (None, None, "above"))
            if val is None or thr is None:
                if rs.active:
                    why = "no_aplica" if thr is None else "fuera_de_contexto" if key in _CONTEXT_RULES \
                        else "dato_no_fiable"
                    self._log(t, key, rs.value, thr, why, rs)
                    self._close(rs)
                continue
            rs.value = float(val)
            enter, leave = thr
            beyond_in = val > enter if sense == "above" else val < enter
            beyond_out = val > leave if sense == "above" else val < leave
            if not rs.active:
                if beyond_in:
                    rs.active, rs.t_on, rs.emitted, rs.last_reason = True, t, False, None
                    self._log(t, key, val, thr, "persistencia", rs)
                continue
            if not beyond_out:
                if not rs.emitted:
                    self._log(t, key, val, thr, "persistencia", rs, extra={"fin": True, "dur_s": round(t - rs.t_on, 2)})
                self._close(rs)
                continue
            persist = GAIT_PERSIST_S if key in _GAIT_BREAK else self.persist_s
            if t - rs.t_on + 1e-9 < persist:
                continue
            if not beyond_in:
                # en la banda de histéresis la regla sigue viva (no reinicia la persistencia), pero solo se habla
                # cuando el valor está claramente mal en este momento
                continue
            ready.append((key, val, thr, sense, rs))

        # Una regla más prioritaria que está a punto de cumplir su persistencia (activa, sin cooldown) hace esperar a
        # las menos prioritarias: no se gasta la separación en una corrección de postura justo antes de una ruptura
        # de aire. La espera dura como mucho su persistencia (o se cumple o se apaga).
        ready_keys = {r[0] for r in ready}
        pending = [self.catalog[k]["priority"] for k, rs in self.state.items()
                   if rs.active and k not in ready_keys and t - self.last_emit.get(k, -np.inf) >= self._cooldown(k, t)]
        pending_prio = min(pending) if pending else 99
        eligible = []
        for key, val, thr, sense, rs in ready:
            c = self.catalog[key]
            safety = c["priority"] == PRIORITY_SAFETY
            gait_rule = key in _GAIT_BREAK
            gait_prio = c["priority"] == PRIORITY_GAIT
            reason = None
            warm = WARMUP_S + (self.metrics.window_s * 1.5 if key in _LONG_WINDOW_RULES else 0.0)
            if not safety and since_first < warm:
                reason = "silencio_arranque"
            elif not safety and halted:
                reason = "silencio_parada"
            elif not safety and in_transition and not gait_rule:
                reason = "silencio_transicion"
            elif t - self.last_emit.get(key, -np.inf) + 1e-9 < self._cooldown(key, t):
                reason = "cooldown"
            elif t - self.last_any + 1e-9 < (max(GAIT_GAP_S, self.last_speech_s) if (gait_prio or safety)
                                             else max(self.min_gap_s, self.last_speech_s)):
                reason = "separacion"
            elif not safety and pending_prio < c["priority"]:
                reason = "prioridad"
            if reason:
                if rs.last_reason != reason:
                    self._log(t, key, val, thr, reason, rs)
                continue
            enter = thr[0]
            excess = abs(val - enter) / (abs(enter) + 1e-6)
            eligible.append((c["priority"], -excess, key, val, thr, rs))
        if not eligible:
            return []
        eligible.sort(key=lambda e: (e[0], e[1]))
        _, _, key, val, thr, rs = eligible[0]
        for _, _, k2, v2, th2, rs2 in eligible[1:]:
            if rs2.last_reason != "prioridad":
                self._log(t, k2, v2, th2, "prioridad", rs2, extra={"gana": key})
        c = self.catalog[key]
        ev = {"metrica": c.get("metric"), "valor": round(float(val), 3), "umbral": thr[0], "salida": thr[1],
              "activo_s": round(t - rs.t_on, 2), "aire": self.gait, "velocidad_ms": _rnd(m["speed_ms"]),
              "ejercicio": m["movement"]}
        if key in _GAIT_BREAK:
            ev["valor"] = self.gait
            ev["frecuencia_hz"] = _rnd(m["gait_freq_hz"])
        # el contexto que no se conoce (sin reprise, sin velocidad...) no se anota: la evidencia solo lleva medidas
        ev = {k: v for k, v in ev.items() if v is not None}
        cue = Cue(t=t, key=key, text=c["text"], priority=c["priority"], category=c["category"], evidence=ev,
                  t_wall=time.monotonic())
        self.last_emit[key] = t
        self.emit_times.setdefault(key, []).append(t)
        self.last_any = t
        self.last_speech_s = speech_s(c["text"])
        rs.emitted = True
        self._log(t, key, val, thr, None, rs, emitted=True)
        self.cues.append(cue)
        return [cue]

    def _cooldown(self, key: str, t: float) -> float:
        """cooldown_s del catálogo, que se dobla si la frase ya se ha repetido en los últimos 2 min (×2, ×4 como
        mucho): un error que el jinete no corrige se recuerda cada vez menos, en vez de machacar con lo mismo."""
        base = float(self.catalog[key]["cooldown_s"])
        n = sum(1 for x in self.emit_times.get(key, ()) if t - x < ESCALATE_WINDOW_S)
        return base * 2 ** min(max(n - 1, 0), 2)

    # ------------------------------------------------------------------ registro
    @staticmethod
    def _close(rs: _RuleState) -> None:
        rs.active, rs.emitted, rs.last_reason = False, False, None

    def _log(self, t, key, val, thr, reason, rs, emitted=False, extra=None):
        rs.last_reason = reason
        e = {"t": round(t, 3), "key": key, "valor": _rnd(val), "umbral": None if thr is None else thr[0],
             "emitido": emitted, "motivo": reason, "aire": self.gait, "ejercicio": self.m.get("movement")}
        if extra:
            e.update(extra)
        self.log.append(e)


def _rnd(x, n=3):
    if x is None:
        return None
    try:
        x = float(x)
    except (TypeError, ValueError):
        return x
    return round(x, n) if np.isfinite(x) else None
