"""Motor del modo en vivo (ESPEC §4.6, agente roca-integrador): une captura, detectores, fusión, avisos y voz en
tiempo real, registra lo que pasa y mide las latencias de punta a punta.

Hilos:
    alimentador   recoge `source.latest(cam)` de todas las cámaras en un anillo corto por cámara (≈ 0,25 s, solo
                  referencias: las imágenes no se copian ni se tocan, las comparte el Recorder).
    detector c    uno por cámara: toma un frame del anillo, llama a su detector y deja la `Detection2D` en la cola
                  de pendientes de esa cámara (con cerrojo).
    principal     bucle de fusión a `fusion_hz`: arma los instantes completos, llama a `fusion.update`,
                  `coach.update` y `speaker.say`, registra y muestra el estado.

Por qué el anillo y el "líder": si cada detector cogiera siempre el frame más nuevo de su cámara, con detectores más
lentos que la cámara las cámaras acabarían en frames distintos (una en los pares y otra en los impares) y nunca se
podría triangular. Cuando un detector queda libre mira el instante que acaba de empezar a procesar otra cámara (el
líder) y, si su anillo tiene ese mismo instante, lo coge; si no, coge el más nuevo y pasa a ser el líder. Así las
cámaras procesan los mismos instantes sin esperar unas a otras.

Por qué se arman instantes completos: `Fusion.update` triangula las detecciones de la misma `t` y deja las demás
como "viejas". Si se le pasara lo último de cada cámara en cuanto llega, un tic vería la cámara 0 ya en el frame
k+1 y la 1 todavía en el k: un paso con una sola cámara y otro, con la misma t, con las dos (el Coach descarta el
segundo porque no avanza el tiempo). Por eso el bucle espera, como mucho `MAX_WAIT_S`, a que cada cámara activa
entregue ese instante o demuestre que se lo ha saltado (ya va por uno posterior), y solo entonces fusiona.

Nunca se acumula retraso: los anillos son cortos (se pierden frames, no tiempo), la espera está acotada y, si se
juntan muchos instantes en un tic, se fusionan solo los más recientes.

Salidas en `out_dir`: `live_log.jsonl` (un estado resumido cada 0,2 s de recorrido), `cues.json` (avisos dados,
candidatos descartados por el Coach y avisos descartados por la voz) y `latencias.json` (imagen→estado,
imagen→aviso, imagen→voz, Hz por cámara y tiempos internos). Latencias con `t_wall` (time.monotonic() de la captura
o lectura de la imagen); los estados sin detecciones (`meta["n_dets"] == 0`, `t_wall` NaN) no cuentan.
"""
from __future__ import annotations

import json
import math
import signal
import threading
import time
import warnings
from collections import deque
from pathlib import Path

import numpy as np

from ..offline.report import _clean
from .contracts import N_ALL, SRC_SINGLE, SRC_TRIANGULATED, Detection2D, Frame, LiveState

LOG_EVERY_S = 0.2          # registro: un estado cada 0,2 s del reloj de la sesión (5 Hz)
RING_S = 0.25              # anillo de frames por cámara (lo más viejo que se puede seguir al líder)
MAX_WAIT_S = 0.10          # espera máxima por las demás cámaras de un instante
DEAD_CAM_S = 1.0           # una cámara sin detecciones en 1 s no se espera
POLL_S = 0.002             # sondeo del alimentador cuando no hay frames nuevos
JOIN_S = 10.0              # espera por cada hilo al parar (una inferencia de CoreML a medio compilar tarda)
MAX_SETS_PER_TICK = 8      # si se juntan más instantes en un tic, solo los más recientes
SAY_STARTUP_S = 0.57       # `say` de macOS: del lanzamiento al primer sonido (medido por roca-voz, TAREAS.md)
STATUS_WINDOW_S = 2.0
VIEW_EVERY_S = 0.1


def _pct(x, q):
    x = [v for v in x if v is not None and np.isfinite(v)]
    return round(float(np.percentile(x, q)), 4) if x else None


class _Cam:
    """Estado compartido de una cámara (protegido por el cerrojo del motor)."""

    def __init__(self, ring_len: int):
        self.ring: deque[Frame] = deque(maxlen=ring_len)
        self.pending: deque[tuple[Detection2D, float]] = deque(maxlen=64)   # (detección, momento en que acabó)
        self.busy_t: float | None = None      # t del frame que está procesando ahora
        self.last_t = -math.inf               # t del último frame procesado
        self.last_done = -math.inf            # time.monotonic() de la última detección
        self.first_done: float | None = None
        self.n_det = 0
        self.infer_s: list[float] = []
        self.done_times: deque[float] = deque(maxlen=512)
        self.errors: list[str] = []
        self.last_det: Detection2D | None = None
        self.last_frame: Frame | None = None


class LiveEngine:
    """Implementación de `run_live`; ver el docstring del módulo. Un objeto por ejecución."""

    def __init__(self, source, detectors: list, fusion, coach, speaker, out_dir: str, fusion_hz: float = 25.0,
                 on_state=None, max_s: float | None = None, on_status=None, status_every_s: float = 2.0,
                 viewer=None, report_offset_s: float | None = None, stop_event: threading.Event | None = None):
        self.source, self.detectors, self.fusion, self.coach, self.speaker = source, detectors, fusion, coach, speaker
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.fusion_hz = float(fusion_hz)
        self.on_state, self.on_status, self.viewer = on_state, on_status, viewer
        self.max_s = max_s
        self.status_every_s = float(status_every_s)
        self.report_offset_s = report_offset_s
        self.n = len(detectors)
        self.fps = float(getattr(source, "fps", 30.0) or 30.0)
        # misma tolerancia de sincronía que la fusión: lo que ella aceptaría como el mismo instante
        self.tol = float(getattr(fusion, "sync_tol_s", 0.5 / self.fps)) + 1e-6
        self.lossless = getattr(source, "speed", 1.0) is None
        ring_len = max(2, int(math.ceil(RING_S * self.fps)) + 1)
        self.cams = [_Cam(ring_len) for _ in range(self.n)]
        self.cv = threading.Condition()
        self.stop = stop_event or threading.Event()
        self.feeder_done = False
        self.lead_t = -math.inf
        # resultados
        self.lat_state: list[float] = []
        self.fusion_s: list[float] = []
        self.coach_s: list[float] = []
        self.emitted: list[dict] = []
        self.sets_full = 0
        self.sets_partial = 0
        self.sets_skipped = 0
        self.n_states = 0
        self.tri_frac: list[float] = []
        self.last_state: LiveState | None = None
        self.last_cue: dict | None = None
        self.interrupted = False
        self._log_fh = None
        self._next_log_t = -math.inf
        self._cue_img_wall: dict[tuple[str, float], float] = {}

    # ------------------------------------------------------------------ hilos
    def _feeder(self) -> None:
        """Recoge los frames nuevos de la fuente. Con fuentes sin pérdidas (speed=None) respeta el anillo lleno en
        vez de pisar frames: la fuente espera y no se pierde ninguno."""
        src = self.source
        try:
            while not self.stop.is_set():
                fin = src.finished
                got = blocked = False
                for c in range(self.n):
                    st = self.cams[c]
                    if self.lossless and len(st.ring) >= st.ring.maxlen:
                        blocked = True
                        continue
                    f = src.latest(c)
                    if f is None:
                        continue
                    got = True
                    with self.cv:
                        st.ring.append(f)
                        self.cv.notify_all()
                if not got:
                    if fin and not blocked:
                        break
                    time.sleep(POLL_S)
        except Exception as e:  # noqa: BLE001 - un fallo de la fuente termina la sesión, no la cuelga
            warnings.warn(f"Fuente de frames terminada por error: {e!r}", RuntimeWarning)
        finally:
            with self.cv:
                self.feeder_done = True
                self.cv.notify_all()

    def _choose(self, c: int) -> Frame:
        """Frame que procesa la cámara c (con el cerrojo tomado). Ver "líder" en el docstring del módulo."""
        st = self.cams[c]
        ring = st.ring
        if self.lossless:
            return ring.popleft()
        while ring and ring[0].t <= st.last_t:
            ring.popleft()
        if not ring:
            return None
        newest = ring[-1]
        f = newest
        if self.lead_t > st.last_t + self.tol and newest.t > self.lead_t + self.tol:
            cand = min(ring, key=lambda x: abs(x.t - self.lead_t))
            if abs(cand.t - self.lead_t) <= self.tol:
                f = cand
        if f is newest and f.t > self.lead_t:
            self.lead_t = f.t
        while ring and ring[0].t <= f.t:
            ring.popleft()
        return f

    def _detector(self, c: int) -> None:
        det_fn, st = self.detectors[c], self.cams[c]
        while True:
            with self.cv:
                while not st.ring and not self.feeder_done and not self.stop.is_set():
                    self.cv.wait(0.05)
                if self.stop.is_set():
                    return
                frame = self._choose(c) if st.ring else None
                if frame is None:
                    if self.feeder_done and not st.ring:
                        return
                    continue
                st.busy_t = frame.t
            det = None
            try:
                det = det_fn(frame)
            except Exception as e:  # noqa: BLE001 - un frame que falla no para la cámara
                if len(st.errors) < 20:
                    st.errors.append(repr(e))
                if len(st.errors) == 1:
                    warnings.warn(f"Detector de la cámara {c}: {e!r}", RuntimeWarning)
            now = time.monotonic()
            with self.cv:
                st.busy_t = None
                st.last_t = max(st.last_t, frame.t)
                if det is not None:
                    st.pending.append((det, now))
                    st.last_det, st.last_frame = det, frame
                    st.n_det += 1
                    st.first_done = now if st.first_done is None else st.first_done
                    st.last_done = now
                    st.done_times.append(now)
                    st.infer_s.append(float(det.infer_s) if det.infer_s else float("nan"))
                self.cv.notify_all()

    # ------------------------------------------------------------------ armado de instantes
    def _ready_sets(self, now: float, final: bool = False) -> list[list[Detection2D]]:
        """Instantes listos para fusionar, en orden (con el cerrojo tomado). Un instante está listo cuando cada
        cámara activa lo ha entregado, se lo ha saltado o ha pasado `MAX_WAIT_S` desde la primera detección."""
        sets = []
        tol = self.tol
        while True:
            heads = [(st.pending[0][0].t, c) for c, st in enumerate(self.cams) if st.pending]
            if not heads:
                break
            t0 = min(heads)[0]
            members: dict[int, Detection2D] = {}
            first_done = math.inf
            for c, st in enumerate(self.cams):
                best = None
                for d, td in st.pending:
                    if abs(d.t - t0) <= tol and (best is None or abs(d.t - t0) < abs(best[0].t - t0)):
                        best = (d, td)
                    if d.t > t0 + tol:
                        break
                if best is not None:
                    members[c] = best[0]
                    first_done = min(first_done, best[1])
            decided = True
            for c, st in enumerate(self.cams):
                if c in members:
                    continue
                active = st.busy_t is not None or now - st.last_done <= DEAD_CAM_S
                if not active:
                    continue
                if st.busy_t is not None and st.busy_t > t0 + tol:
                    continue                    # va por un instante posterior: este se lo ha saltado
                if st.last_t > t0 + tol or any(d.t > t0 + tol for d, _ in st.pending):
                    continue
                decided = False
            if not decided and not final and now - first_done < MAX_WAIT_S:
                break
            for st in self.cams:
                while st.pending and st.pending[0][0].t <= t0 + tol:
                    st.pending.popleft()
            n_active = sum(1 for st in self.cams if now - st.last_done <= DEAD_CAM_S or st.busy_t is not None)
            if len(members) >= max(n_active, 1):
                self.sets_full += 1
            else:
                self.sets_partial += 1
            sets.append([members[c] for c in sorted(members)])
        if len(sets) > MAX_SETS_PER_TICK:
            self.sets_skipped += len(sets) - MAX_SETS_PER_TICK
            sets = sets[-MAX_SETS_PER_TICK:]
        return sets

    # ------------------------------------------------------------------ fusión, avisos, registro
    def _process(self, dets: list[Detection2D]) -> None:
        f0 = time.perf_counter()
        st = self.fusion.update(dets)
        now = time.monotonic()
        self.fusion_s.append(time.perf_counter() - f0)
        if st is self.last_state:
            return
        self.last_state = st
        self.n_states += 1
        has_dets = st.meta.get("n_dets", 1) > 0 and np.isfinite(st.t_wall)
        lat = (now - st.t_wall) if has_dets else None
        if lat is not None:
            self.lat_state.append(lat)
        src = np.asarray(st.source)
        self.tri_frac.append(float((src == SRC_TRIANGULATED).mean()))
        c0 = time.perf_counter()
        cues = self.coach.update(st) or []
        self.coach_s.append(time.perf_counter() - c0)
        for cue in cues:
            lat_cue = (cue.t_wall - st.t_wall) if has_dets and cue.t_wall else None
            # tipo: "aviso" o "refuerzo" («Bien» cuando la corrección ha funcionado, ESPEC_AMATEUR §3.4)
            rec = {"t": float(cue.t), "key": cue.key, "text": cue.text, "priority": int(cue.priority),
                   "category": cue.category, "tipo": (cue.evidence or {}).get("tipo", "aviso"),
                   "evidence": cue.evidence, "latencia_s": lat_cue,
                   "t_wall_s": cue.t_wall - self.t_start if cue.t_wall else None}
            if self.report_offset_s is not None:
                rec["t_informe"] = float(cue.t) - self.report_offset_s
            self.emitted.append(rec)
            self.last_cue = rec
            if has_dets:
                self._cue_img_wall[(cue.key, round(float(cue.t), 4))] = float(st.t_wall)
            try:
                self.speaker.say(cue)
            except Exception as e:  # noqa: BLE001 - la voz no puede tumbar el bucle
                rec["voz"] = {"error": repr(e)}
        if st.t >= self._next_log_t:
            self._next_log_t = st.t + LOG_EVERY_S - 1e-6
            self._write_log(st, lat)
        if self.on_state is not None:
            self.on_state(st, cues)

    def _write_log(self, st: LiveState, lat: float | None) -> None:
        src = np.asarray(st.source)
        m = getattr(self.coach, "m", None) or {}
        keys = ("rider_lean_deg", "heel_down_deg", "leg_offset_m", "hand_jitter_cm", "hnp_deg", "speed_ms",
                "gait_freq_hz", "circle_diam_m", "track_dist_m")
        rec = {
            "t": round(float(st.t), 3),
            "t_wall_s": round(time.monotonic() - self.t_start, 3),
            "horse_xy": st.horse_xy, "velocidad_ms": st.horse_speed,
            "rumbo_deg": math.degrees(st.heading) if np.isfinite(st.heading) else None,
            "aire": getattr(self.coach, "gait", None), "aire_ventana": m.get("gait"),
            "ejercicio": m.get("movement"),
            "camaras": list(st.cams), "viejas": list(st.meta.get("stale_cams", ())),
            "cobertura": round(float(((src == SRC_SINGLE) | (src == SRC_TRIANGULATED)).mean()), 3),
            "triangulados": round(float((src == SRC_TRIANGULATED).mean()), 3),
            "con_dato": round(float(np.isfinite(st.X[:, 0]).mean()), 3),
            "latencia_s": lat,
            # posición del caballo según la fusión: incertidumbre, de dónde sale y saltos imposibles descartados
            **{k: st.meta.get(k) for k in ("horse_xy_std_m", "horse_xy_src", "horse_xy_jump_rejected",
                                           "horse_xy_step_m")},
            "metricas": {k: m.get(k) for k in keys},
        }
        self._log_fh.write(json.dumps(_clean(rec), ensure_ascii=False) + "\n")

    # ------------------------------------------------------------------ estado en pantalla
    def snapshot(self) -> dict:
        now = time.monotonic()
        with self.cv:
            hz = []
            for st in self.cams:
                k = sum(1 for x in st.done_times if now - x <= STATUS_WINDOW_S)
                hz.append(k / STATUS_WINDOW_S)
            frames = [st.last_frame for st in self.cams]
            dets = [st.last_det for st in self.cams]
        st = self.last_state
        recent = self.lat_state[-50:]
        cov = None
        if st is not None:
            src = np.asarray(st.source)
            cov = float(((src == SRC_SINGLE) | (src == SRC_TRIANGULATED)).mean())
        return {"t_wall_s": now - self.t_start, "t": None if st is None else st.t, "hz": hz, "cobertura": cov,
                "triangulados": None if st is None else float((np.asarray(st.source) == SRC_TRIANGULATED).mean()),
                "aire": getattr(self.coach, "gait", None), "ultimo_aviso": self.last_cue,
                "latencia_p50_s": _pct(recent, 50), "n_avisos": len(self.emitted), "frames": frames,
                "dets": dets, "state": st}

    # ------------------------------------------------------------------ bucle principal
    def _install_signals(self):
        if threading.current_thread() is not threading.main_thread():
            return {}
        old = {}

        def handler(signum, frame):
            if self.stop.is_set():          # segundo Ctrl+C: salir ya
                signal.signal(signum, old.get(signum, signal.SIG_DFL))
                raise KeyboardInterrupt
            self.interrupted = True
            self.stop.set()
            with self.cv:
                self.cv.notify_all()

        for s in (signal.SIGINT, signal.SIGTERM):
            try:
                old[s] = signal.signal(s, handler)
            except (ValueError, OSError):
                pass
        return old

    def run(self) -> dict:
        self.t_start = time.monotonic()
        old_sig = self._install_signals()
        self._log_fh = open(self.out_dir / "live_log.jsonl", "w", encoding="utf-8")
        threads = []
        try:
            self.source.start()
            self.t_start = time.monotonic()
            feeder = threading.Thread(target=self._feeder, name="roca-live-alimentador", daemon=True)
            threads.append(feeder)
            for c in range(self.n):
                threads.append(threading.Thread(target=self._detector, args=(c,), name=f"roca-live-det{c}",
                                                daemon=True))
            for th in threads:
                th.start()
            period = 1.0 / self.fusion_hz
            next_tick = time.monotonic()
            next_status = self.t_start + self.status_every_s
            next_view = self.t_start
            while True:
                now = time.monotonic()
                if self.max_s is not None and now - self.t_start >= self.max_s:
                    self.stop.set()
                if self.stop.is_set():
                    break
                done = not any(th.is_alive() for th in threads)
                with self.cv:
                    sets = self._ready_sets(now, final=done)
                for s in sets:
                    self._process(s)
                if done:
                    break
                if self.on_status is not None and now >= next_status:
                    next_status = now + self.status_every_s
                    self.on_status(self.snapshot())
                if self.viewer is not None and now >= next_view:
                    next_view = now + VIEW_EVERY_S
                    if self.viewer(self.snapshot()) is False:
                        self.stop.set()
                next_tick += period
                wait = next_tick - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
                else:
                    next_tick = time.monotonic()      # vamos tarde: no se recupera el retraso, se descarta
        except KeyboardInterrupt:
            self.interrupted = True
        finally:
            self.stop.set()
            with self.cv:
                self.cv.notify_all()
            try:
                self.source.stop()
            except Exception as e:  # noqa: BLE001
                warnings.warn(f"Error al parar la fuente: {e!r}", RuntimeWarning)
            hung = []
            for th in threads:
                th.join(timeout=JOIN_S)
                if th.is_alive():
                    hung.append(th.name)
            if hung:
                warnings.warn(f"Hilos que no han parado a tiempo: {hung}", RuntimeWarning)
            with self.cv:
                rest = self._ready_sets(time.monotonic(), final=True)
            for s in rest:
                self._process(s)
            try:
                self.speaker.close()
            except Exception as e:  # noqa: BLE001
                warnings.warn(f"Error al cerrar la voz: {e!r}", RuntimeWarning)
            self._log_fh.close()
            for s, h in old_sig.items():
                signal.signal(s, h)
        self.hung = hung
        return self._finish()

    # ------------------------------------------------------------------ resultados
    def _speakers(self):
        sp = self.speaker
        return list(getattr(sp, "speakers", None) or [sp])

    def _finish(self) -> dict:
        t_end = time.monotonic()
        # voz: qué se dijo de verdad y cuándo empezó
        voice_lat: dict[str, list[float]] = {}
        said_at: dict[tuple[str, float], dict] = {}
        dropped_all = []
        for s in self._speakers():
            name = type(s).__name__
            for h in getattr(s, "history", None) or []:
                k = (h["key"], round(float(h["t"]), 4))
                img = self._cue_img_wall.get(k)
                if img is not None and h.get("t_start") is not None:
                    voice_lat.setdefault(name, []).append(h["t_start"] - img)
                said_at.setdefault(k, {})[name] = {"t_inicio_s": h["t_start"] - self.t_start,
                                                   "imagen_a_voz_s": None if img is None else h["t_start"] - img}
            for d in getattr(s, "dropped", None) or []:
                dropped_all.append({**d, "salida": name})
                k = (d["key"], round(float(d["t"]), 4))
                said_at.setdefault(k, {})[name] = {"descartado": d.get("motivo")}
        for rec in self.emitted:
            k = (rec["key"], round(rec["t"], 4))
            if "voz" not in rec:
                rec["voz"] = said_at.get(k) or {}
        coach_log = getattr(self.coach, "log", None) or []
        n_ref = sum(1 for r in self.emitted if r.get("tipo") == "refuerzo")
        cues = {"emitidos": self.emitted, "n_avisos": len(self.emitted) - n_ref, "n_refuerzos": n_ref,
                "descartados": [e for e in coach_log if not e.get("emitido")],
                "voz_descartados": dropped_all,
                "reloj": {"fps": self.fps, "report_offset_s": self.report_offset_s,
                          "nota": "t: reloj de la sesión; t_informe: segundos desde el inicio del informe 3D"}}
        (self.out_dir / "cues.json").write_text(json.dumps(_clean(cues), ensure_ascii=False, indent=1),
                                                encoding="utf-8")

        hz, infer50, infer95 = [], [], []
        for st in self.cams:
            if st.n_det >= 2 and st.last_done > st.first_done:
                hz.append(round((st.n_det - 1) / (st.last_done - st.first_done), 2))
            else:
                hz.append(0.0)
            infer50.append(None if _pct(st.infer_s, 50) is None else round(_pct(st.infer_s, 50) * 1000, 1))
            infer95.append(None if _pct(st.infer_s, 95) is None else round(_pct(st.infer_s, 95) * 1000, 1))
        lat_cue = [r["latencia_s"] for r in self.emitted if r["latencia_s"] is not None]
        # imagen→voz: la salida "principal" es la del altavoz del PC si la hay, si no la web; con NullSpeaker la voz
        # es inmediata y coincide con el aviso
        main = next((n for n in ("MacSaySpeaker", "WebSpeaker") if n in voice_lat), None)
        lv = voice_lat.get(main, lat_cue if main is None else [])
        lat = {
            "imagen_a_estado_p50_s": _pct(self.lat_state, 50), "imagen_a_estado_p95_s": _pct(self.lat_state, 95),
            "imagen_a_estado_max_s": _pct(self.lat_state, 100), "n_estados": len(self.lat_state),
            "imagen_a_aviso_p50_s": _pct(lat_cue, 50), "imagen_a_aviso_p95_s": _pct(lat_cue, 95),
            "n_avisos": len(self.emitted),
            "imagen_a_voz_p50_s": _pct(lv, 50), "imagen_a_voz_p95_s": _pct(lv, 95), "n_voz": len(lv),
            "voz_salida": main or type(self.speaker).__name__,
            "voz_por_salida": {k: {"p50_s": _pct(v, 50), "p95_s": _pct(v, 95), "n": len(v)}
                               for k, v in voice_lat.items()},
            "hz_por_camara": hz,
            "camaras": list(getattr(self.source, "names", [])) or [str(c) for c in range(self.n)],
            "frames_detectados": [st.n_det for st in self.cams],
            "inferencia_ms_p50": infer50, "inferencia_ms_p95": infer95,
            "fusion_ms_p50": None if not self.fusion_s else round(_pct(self.fusion_s, 50) * 1000, 2),
            "fusion_ms_p95": None if not self.fusion_s else round(_pct(self.fusion_s, 95) * 1000, 2),
            "coach_ms_p50": None if not self.coach_s else round(_pct(self.coach_s, 50) * 1000, 2),
            "coach_ms_p95": None if not self.coach_s else round(_pct(self.coach_s, 95) * 1000, 2),
            "instantes": {"completos": self.sets_full, "parciales": self.sets_partial,
                          "saltados": self.sets_skipped},
            "triangulado_medio": None if not self.tri_frac else round(float(np.mean(self.tri_frac)), 3),
            "duracion_s": round(t_end - self.t_start, 2),
            "interrumpido": self.interrupted,
            "errores_detector": [st.errors[:5] for st in self.cams],
            "hilos_colgados": self.hung,
        }
        if main == "MacSaySpeaker":
            # `say` tarda ≈ 0,57 s desde que se lanza hasta que suena: estimación del inicio real del sonido
            lat["imagen_a_sonido_estimado_p95_s"] = (None if lat["imagen_a_voz_p95_s"] is None
                                                     else round(lat["imagen_a_voz_p95_s"] + SAY_STARTUP_S, 3))
        (self.out_dir / "latencias.json").write_text(json.dumps(_clean(lat), ensure_ascii=False, indent=1),
                                                     encoding="utf-8")
        return {"out_dir": str(self.out_dir), "latencias": lat, "n_avisos": len(self.emitted),
                "n_estados": self.n_states, "interrumpido": self.interrupted,
                "ficheros": {k: str(self.out_dir / k) for k in ("live_log.jsonl", "cues.json", "latencias.json")}}


def run_live(source, detectors: list, fusion, coach, speaker, out_dir: str, fusion_hz: float = 25.0,
             on_state=None, max_s: float | None = None, **kw) -> dict:
    """Ejecuta el modo en vivo hasta el fin de la fuente, Ctrl+C (SIGINT/SIGTERM) o `max_s` segundos de reloj de
    pared. Arranca la fuente (`source.start()`), la para al final y cierra el `speaker`; el Recorder de la fuente,
    si lo hay, lo cierra quien lo creó.

    on_state(state, cues): se llama en el hilo principal con cada estado nuevo y los avisos que ha dado.
    Opcionales (`kw`): on_status(dict) cada `status_every_s` (2 s) con Hz por cámara, cobertura, último aviso y
    latencia; viewer(dict) -> False para parar (ventana `--ver`, siempre en el hilo principal, como pide macOS);
    report_offset_s: se resta a `t` para dar `t_informe` en cues.json (segundos desde el inicio del informe 3D);
    stop_event: threading.Event para pararlo desde fuera.
    Devuelve un resumen con las latencias y las rutas de los ficheros.
    """
    return LiveEngine(source, detectors, fusion, coach, speaker, out_dir, fusion_hz=fusion_hz, on_state=on_state,
                      max_s=max_s, **kw).run()


# ----------------------------------------------------------------------------- ventana --ver

class LiveViewer:
    """Ventana de OpenCV con las cámaras, los puntos detectados y el último aviso. Se llama desde el hilo
    principal (macOS no deja abrir ventanas desde otros hilos). `q` o Esc la cierran y paran la sesión."""

    def __init__(self, names: list[str], width_px: int = 640, title: str = "ROCA en vivo"):
        import cv2
        self.cv2 = cv2
        self.names, self.w, self.title = list(names), int(width_px), title
        self._last_idx: list = [None] * len(names)
        self._tiles: list = [None] * len(names)

    def _tile(self, c, frame, det):
        cv2 = self.cv2
        img = frame.image
        h, w = img.shape[:2]
        s = self.w / w
        out = cv2.resize(img, (self.w, int(round(h * s))), interpolation=cv2.INTER_AREA)   # copia: no se toca el original
        if det is not None:
            for kp, conf, col in ((det.horse_kp, det.horse_conf, (0, 200, 255)), (det.rider_kp, det.rider_conf,
                                                                                   (80, 255, 80))):
                for (u, v), p in zip(kp, conf):
                    if np.isfinite(u) and p >= 0.3:
                        cv2.circle(out, (int(u * s), int(v * s)), 3, col, -1, cv2.LINE_AA)
        cv2.putText(out, self.names[c], (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        return out

    def __call__(self, snap: dict) -> bool:
        cv2 = self.cv2
        for c, (f, d) in enumerate(zip(snap["frames"], snap["dets"])):
            if f is not None and (f.cam, f.index) != self._last_idx[c]:
                self._last_idx[c] = (f.cam, f.index)
                self._tiles[c] = self._tile(c, f, d)
        tiles = [t for t in self._tiles if t is not None]
        if not tiles:
            return cv2.waitKey(1) & 0xFF not in (ord("q"), 27)
        hmax = max(t.shape[0] for t in tiles)
        row = np.concatenate([np.pad(t, ((0, hmax - t.shape[0]), (0, 0), (0, 0))) for t in tiles], axis=1)
        bar = np.zeros((54, row.shape[1], 3), np.uint8)
        hz = " / ".join(f"{x:.0f}" for x in snap["hz"])
        cov = snap["cobertura"]
        txt = f"t {snap['t'] or 0:7.1f} s   {hz} Hz   cobertura {0 if cov is None else cov * 100:3.0f} %"
        cv2.putText(bar, txt, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1, cv2.LINE_AA)
        cue = snap["ultimo_aviso"]
        if cue is not None:
            cv2.putText(bar, f"{cue['t']:.1f} s  {cue['text']}", (8, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                        (0, 215, 255), 2, cv2.LINE_AA)
        cv2.imshow(self.title, np.concatenate([row, bar], axis=0))
        return cv2.waitKey(1) & 0xFF not in (ord("q"), 27)

    def close(self) -> None:
        try:
            self.cv2.destroyWindow(self.title)
            self.cv2.waitKey(1)
        except Exception:  # noqa: BLE001
            pass
