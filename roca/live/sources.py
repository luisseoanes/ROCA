"""Captura del modo en vivo: N cámaras (o vídeos reproducidos como si fueran directo) con reloj común, y
grabación a disco de todo lo capturado para el 3D de después (docs/fabrica/ESPEC_TIEMPO_REAL.md §4.1).

Piezas:
    FileSource          reproduce vídeos ya grabados. `speed=1.0` al ritmo del reloj de pared (descarta frames
                        si el consumidor va lento); `speed=None` sin pausas y sin pérdidas (tests, medidas).
    CameraSource        cámaras reales con `cv2.VideoCapture` (índice USB/Continuity Camera o URL RTSP/HTTP).
    Recorder            un mp4 y un csv `frame,t,t_wall,descartado` por cámara, escritos en hilos propios.
    open_session_source FileSource a partir de un session.json (rutas, offset_frames, start_frame).

Por qué un hilo lector por cámara: decodificar 1080p cuesta varios ms por frame y OpenCV suelta el GIL mientras
decodifica, así que N hilos leen en paralelo y el consumidor (detectores, fusión) nunca espera a la lectura.
Por qué `latest()` descarta: en directo lo que importa es lo que pasa AHORA; acumular frames atrasados haría que
los avisos llegaran tarde. El Recorder, en cambio, guarda todo lo leído para el pipeline completo de después.

Reloj: el frame `i` de la cámara `c` está en `t = (i - offsets[c]) / fps` (misma convención que
`offset_frames` de session.json). En cámaras reales, `t = time.monotonic() - arranque`, común a todas.

Las imágenes que entrega la fuente se comparten con el Recorder (no se copian, por coste): quien las reciba no
debe modificarlas en el sitio.
"""
from __future__ import annotations

import csv
import os
import queue
import threading
import time
import warnings
from pathlib import Path

import numpy as np

from ..offline.session import load_session, resolve_offsets
from ..core.video import _cv2, probe
from .contracts import Frame

JOIN_TIMEOUT_S = 2.0       # espera máxima por hilo al parar
RECONNECT_S = 2.0          # reintento de cámaras IP caídas
FPS_TOL = 0.10             # aviso si los fps reales se alejan más de un 10 %
FPS_CHECK_S = 3.0          # ventana para medir los fps reales de una cámara
LOSSLESS_QUEUE = 8         # tamaño de la cola sin pérdidas de speed=None (frames)


class _Slot:
    """Buzón de un frame: el lector deja el más reciente (pisando el anterior) y el consumidor lo recoge."""

    def __init__(self):
        self._lock = threading.Lock()
        self._frame: Frame | None = None

    def put(self, frame: Frame) -> None:
        with self._lock:
            self._frame = frame

    def take(self) -> Frame | None:
        with self._lock:
            f, self._frame = self._frame, None
            return f


# ----------------------------------------------------------------------------- grabación

class Recorder:
    """Graba cada cámara en `out_dir/<nombre>.mp4` + `out_dir/<nombre>.csv` (frame, t, t_wall, descartado).

    `write()` solo encola: la escritura (codificar mp4) va en un hilo por cámara para no frenar nunca la captura.
    Si la cola de una cámara supera 2 s de vídeo, el frame se descarta, se avisa una vez y se anota en el csv con
    `descartado=1`. Así el frame k del mp4 es la k-ésima fila con `descartado=0`, y `t` permite sincronizar las
    cámaras después aunque falten frames.

    Fps reales (F5 de VERIFICACION.md). El mp4 se crea con los fps PEDIDOS porque hay que fijarlos al abrirlo, antes
    de saber los reales. Si una cámara da otros fps o se descartan frames, el frame k del mp4 deja de estar en
    k/fps y el 3D de después, que empareja cámaras por número de frame, deriva sin límite. Por eso `close()`
    mide de las marcas `t` los fps reales, los descartes y la deriva de cada cámara, y dice si hace falta
    remuestrear (`needs_resample`). Con `close(resample=True)` (o `None` = solo si alguna lo necesita) escribe
    además `<nombre>_cfr.mp4` con `resample_to_constant_fps`, todos en la MISMA rejilla `t = t0_cfr + k/fps`:
    el frame k de una cámara es el frame k de las demás (`offset_frames = 0`), igual que se hizo a mano con la
    sesión del 12-11. No se hace por defecto porque recodificar 1080p cuesta tiempo al terminar la clase; el
    integrador decide.
    """

    def __init__(self, out_dir: str, names: list[str], fps: float, size_per_cam: list[tuple[int, int]]):
        cv2 = _cv2()
        if len(names) != len(size_per_cam):
            raise ValueError("Recorder: hace falta un tamaño por cámara")
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.names = list(names)
        self.fps = float(fps)
        self.sizes = [(int(w), int(h)) for w, h in size_per_cam]
        self.videos = [str(self.out_dir / f"{n}.mp4") for n in self.names]
        self.timestamps = [str(self.out_dir / f"{n}.csv") for n in self.names]
        self.dropped = [0] * len(names)
        self.written = [0] * len(names)
        self._t_written: list[list[float]] = [[] for _ in names]   # t de cada frame del mp4, en orden
        maxq = max(2, int(round(2.0 * self.fps)))
        self._queues = [queue.Queue(maxsize=maxq) for _ in names]
        self._drop_lock = threading.Lock()
        self._pending_drops: list[list[tuple[int, float, float]]] = [[] for _ in names]
        self._warned = [False] * len(names)
        self._closed = False
        self._writers = []
        self._threads = []
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        for c, (vid, size) in enumerate(zip(self.videos, self.sizes)):
            vw = cv2.VideoWriter(vid, fourcc, self.fps, size)
            if not vw.isOpened():
                raise RuntimeError(f"Recorder: no se puede crear {vid}")
            self._writers.append(vw)
            th = threading.Thread(target=self._run, args=(c,), name=f"roca-rec-{self.names[c]}", daemon=True)
            th.start()
            self._threads.append(th)

    def write(self, frame: Frame) -> None:
        """No bloquea: encola o, si la cola está llena (> 2 s de retraso), descarta y lo anota."""
        if self._closed:
            return
        c = frame.cam
        try:
            self._queues[c].put_nowait(frame)
        except queue.Full:
            with self._drop_lock:
                self._pending_drops[c].append((frame.index, frame.t, frame.t_wall))
            self.dropped[c] += 1
            if not self._warned[c]:
                self._warned[c] = True
                warnings.warn(f"Recorder: la grabación de {self.names[c]} va más de 2 s atrasada; se descartan "
                              "frames (anotados en el csv con descartado=1)", RuntimeWarning, stacklevel=2)

    def _run(self, c: int) -> None:
        cv2 = _cv2()
        q, vw, (w, h) = self._queues[c], self._writers[c], self.sizes[c]
        with open(self.timestamps[c], "w", newline="", encoding="utf-8") as fh:
            out = csv.writer(fh)
            out.writerow(["frame", "t", "t_wall", "descartado"])

            def flush_drops():
                with self._drop_lock:
                    drops, self._pending_drops[c] = self._pending_drops[c], []
                for i, t, tw in drops:
                    out.writerow([i, f"{t:.6f}", f"{tw:.6f}", 1])

            while True:
                f = q.get()
                flush_drops()
                if f is None:
                    break
                img = f.image
                if img.shape[1] != w or img.shape[0] != h:
                    img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
                vw.write(img)
                self.written[c] += 1
                self._t_written[c].append(float(f.t))
                out.writerow([f.index, f"{f.t:.6f}", f"{f.t_wall:.6f}", 0])
            flush_drops()
        vw.release()

    def stats(self) -> list[dict]:
        """Por cámara: fps reales, descartes, primer y último t, deriva y si hace falta remuestrear.

        `drift_s` = (duración real según `t`) − (duración que supone el mp4 a fps nominales): lo que se habría
        desplazado el último frame si se emparejara por número de frame. Se pide remuestrear si hubo descartes o
        si la deriva pasa de medio frame (el error a partir del cual el emparejamiento por índice ya falla).
        """
        out = []
        for c, ts in enumerate(self._t_written):
            n = len(ts)
            t0 = ts[0] if n else float("nan")
            t1 = ts[-1] if n else float("nan")
            span = t1 - t0 if n > 1 else 0.0
            real = (n - 1) / span if n > 1 and span > 0 else float("nan")
            drift = span - (n - 1) / self.fps if n > 1 else 0.0
            gaps = np.diff(ts) if n > 1 else np.zeros(0)
            out.append({"name": self.names[c], "written": n, "dropped": self.dropped[c], "fps_nominal": self.fps,
                        "fps_measured": real, "t_first": t0, "t_last": t1, "drift_s": drift,
                        "max_gap_s": float(gaps.max()) if len(gaps) else 0.0,
                        "needs_resample": bool(self.dropped[c] > 0 or abs(drift) > 0.5 / self.fps)})
        return out

    def close(self, resample: bool | None = False) -> dict:
        """Vacía las colas, cierra los ficheros y devuelve rutas y medidas. Idempotente.

        Claves: `videos`, `timestamps`, `written`, `dropped`, `fps_measured`, `drift_s`, `needs_resample`,
        `stats` (lista completa por cámara). resample: False = no remuestrea; True = siempre; None = solo si alguna
        cámara lo necesita. Si remuestrea, añade `videos_cfr`, `timestamps_cfr`, `t0_cfr` (t del frame 0 de la
        rejilla común) y `resample` (informe de cada cámara).
        """
        if not self._closed:
            self._closed = True
            for q in self._queues:
                q.put(None)            # bloqueante a propósito: el escritor está vaciando la cola
            for th in self._threads:
                th.join()              # sin timeout: hay que terminar de escribir el mp4 para que sea válido
        st = self.stats()
        res = {"videos": list(self.videos), "timestamps": list(self.timestamps),
               "written": list(self.written), "dropped": list(self.dropped),
               "fps_measured": [s_["fps_measured"] for s_ in st], "drift_s": [s_["drift_s"] for s_ in st],
               "needs_resample": [s_["needs_resample"] for s_ in st], "stats": st}
        if resample is None:
            resample = any(res["needs_resample"])
        if resample and all(s_["written"] > 0 for s_ in st):
            if getattr(self, "_cfr", None) is None:
                # rejilla común: desde que TODAS tienen imagen hasta que la primera se acaba (sin rellenar bordes)
                t0 = max(s_["t_first"] for s_ in st)
                t1 = min(s_["t_last"] for s_ in st)
                n_out = max(1, int(np.floor((t1 - t0) * self.fps + 1e-6)) + 1)
                vids, tss, reps = [], [], []
                for c in range(len(self.names)):
                    vo = str(self.out_dir / f"{self.names[c]}_cfr.mp4")
                    reps.append(resample_to_constant_fps(self.videos[c], self.timestamps[c], vo, self.fps,
                                                         t0=t0, n_frames=n_out))
                    vids.append(vo)
                    tss.append(reps[-1]["timestamps"])
                self._cfr = {"videos_cfr": vids, "timestamps_cfr": tss, "t0_cfr": t0, "resample": reps}
            res.update(self._cfr)
        return res


def _read_timestamps(csv_path: str) -> tuple[np.ndarray, np.ndarray]:
    """(frame de la fuente, t) de las filas con `descartado=0` de un csv del Recorder, en orden del mp4."""
    idx, ts = [], []
    with open(csv_path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if int(row.get("descartado", 0) or 0):
                continue
            idx.append(int(row["frame"]))
            ts.append(float(row["t"]))
    return np.asarray(idx, int), np.asarray(ts, float)


def resample_to_constant_fps(video: str, csv_path: str, out: str, fps: float, t0: float | None = None,
                             n_frames: int | None = None) -> dict:
    """Reescribe `video` a fps constantes por marca de tiempo: el frame k de `out` es el frame grabado más
    cercano a `t0 + k/fps` (vecino más próximo; se repiten frames donde faltan y se saltan donde sobran).

    Es lo que necesita el 3D de después, que empareja cámaras por número de frame: si todas se remuestrean con el
    mismo `t0` y `fps`, el frame k es el mismo instante en todas (`offset_frames = 0`). El error de tiempo de cada
    frame queda en `<out>.csv` (`frame,t,src_frame,src_t,err_s`) y su máximo en el informe; con un frame perdido
    suelto el error es de medio periodo (~17 ms a 30 fps), lo mismo que la sincronización por audio del 12-11.

    t0: t del frame 0 (por defecto, el del primer frame grabado). n_frames: longitud de la salida (por defecto,
    hasta el último frame grabado). Devuelve {"video", "timestamps", "n_out", "repeated", "skipped",
    "max_err_s"}.
    """
    cv2 = _cv2()
    src_idx, ts = _read_timestamps(csv_path)
    if len(ts) == 0:
        raise ValueError(f"resample_to_constant_fps: {csv_path} no tiene frames grabados")
    if np.any(np.diff(ts) < 0):
        order = np.argsort(ts, kind="stable")      # no debería pasar; si pasa, el vecino más próximo sigue valiendo
    else:
        order = None
    t0 = float(ts[0]) if t0 is None else float(t0)
    if n_frames is None:
        n_frames = max(1, int(np.floor((ts[-1] - t0) * fps + 1e-6)) + 1)
    grid = t0 + np.arange(n_frames) / fps
    tsort = ts if order is None else ts[order]
    j = np.clip(np.searchsorted(tsort, grid), 1, len(tsort) - 1) if len(tsort) > 1 else np.zeros(n_frames, int)
    if len(tsort) > 1:
        j = np.where(np.abs(grid - tsort[j - 1]) <= np.abs(tsort[j] - grid), j - 1, j)
    pick = j if order is None else order[j]       # fila del mp4 (orden de escritura) que va en cada frame de salida
    err = ts[pick] - grid
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f"No se puede abrir el vídeo: {video}")
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))
    if not vw.isOpened():
        cap.release()
        raise RuntimeError(f"resample_to_constant_fps: no se puede crear {out}")
    out_csv = str(Path(out).with_suffix(".csv"))
    pos, img = -1, None              # fila del mp4 decodificada ahora
    seq = order is None              # si el orden es monótono basta con leer hacia delante
    try:
        with open(out_csv, "w", newline="", encoding="utf-8") as fh:
            wr = csv.writer(fh)
            wr.writerow(["frame", "t", "src_frame", "src_t", "err_s"])
            for k, r in enumerate(pick):
                r = int(r)
                if not seq and r < pos:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, r)
                    pos = r - 1
                while pos < r - 1:                 # frames que sobran: se saltan sin convertirlos
                    if not cap.grab():
                        raise RuntimeError(f"{video} tiene menos frames que filas su csv")
                    pos += 1
                if pos == r - 1:                   # si pos == r, se repite la imagen anterior
                    ok, img = cap.read()
                    if not ok:
                        raise RuntimeError(f"{video} tiene menos frames que filas su csv")
                    pos += 1
                vw.write(img)
                wr.writerow([k, f"{grid[k]:.6f}", int(src_idx[r]), f"{ts[r]:.6f}", f"{err[k]:.6f}"])
    finally:
        cap.release()
        vw.release()
    used = np.unique(pick)
    return {"video": str(out), "timestamps": out_csv, "n_out": int(n_frames),
            "repeated": int(n_frames - len(used)), "skipped": int(len(ts) - len(used)),
            "max_err_s": float(np.max(np.abs(err)))}


# ----------------------------------------------------------------------------- base común

class _BaseSource:
    """Lo común a FileSource y CameraSource: buzones/colas por cámara, `latest`, `finished` y `stop`."""

    names: list[str]
    fps: float
    sizes: list[tuple[int, int]]

    def __init__(self, n: int, lossless: bool, recorder: Recorder | None):
        self._n = n
        self._lossless = lossless
        self._recorder = recorder
        self._slots = [_Slot() for _ in range(n)]
        self._queues = [queue.Queue(maxsize=LOSSLESS_QUEUE) for _ in range(n)] if lossless else None
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._started = False
        self.t0_wall: float | None = None      # time.monotonic() del arranque (reloj común)
        self.errors: list[str] = []

    # --- lado del lector
    def _deliver(self, frame: Frame) -> bool:
        """Entrega un frame al consumidor (y al Recorder). False si hay que parar."""
        if self._recorder is not None:
            self._recorder.write(frame)
        if not self._lossless:
            self._slots[frame.cam].put(frame)
            return True
        q = self._queues[frame.cam]
        while not self._stop.is_set():        # cola acotada: el lector espera si el consumidor va lento
            try:
                q.put(frame, timeout=0.05)
                return True
            except queue.Full:
                continue
        return False

    def set_recorder(self, recorder: Recorder | None) -> None:
        """Engancha (o quita, con None) el Recorder. Solo antes de start(): así no se pierde ni se parte ningún
        frame. Existe porque CameraSource tiene que abrir las cámaras para saber su tamaño, y el Recorder lo
        necesita para crear los mp4."""
        if self._started:
            raise RuntimeError("set_recorder() solo antes de start()")
        self._recorder = recorder

    @property
    def recorder(self) -> Recorder | None:
        return self._recorder

    # --- interfaz FrameSource
    def start(self) -> None:
        if self._started:
            return
        self._started = True
        self.t0_wall = time.monotonic()
        for c in range(self._n):
            th = threading.Thread(target=self._reader_main, args=(c,), name=f"roca-src-{self.names[c]}",
                                  daemon=True)
            self._threads.append(th)
        for th in self._threads:
            th.start()

    def _reader_main(self, c: int) -> None:
        try:
            self._reader(c)
        except Exception as e:          # un fallo en una cámara no debe colgar a las demás ni al consumidor
            self.errors.append(f"{self.names[c]}: {e!r}")
            warnings.warn(f"Lector de {self.names[c]} terminado por error: {e!r}", RuntimeWarning)
            self._on_reader_error(c)

    def _on_reader_error(self, c: int) -> None:
        pass

    def _reader(self, c: int) -> None:   # pragma: no cover - lo implementan las subclases
        raise NotImplementedError

    def latest(self, cam: int) -> Frame | None:
        if self._lossless:
            try:
                return self._queues[cam].get_nowait()
            except queue.Empty:
                return None
        return self._slots[cam].take()

    @property
    def finished(self) -> bool:
        """True tras stop() o cuando todos los lectores han terminado.

        Puede quedar algún frame sin recoger (el último de cada buzón, o lo que quede en la cola sin pérdidas):
        `latest()` lo sigue dando hasta devolver None. No se exige que estén vacíos porque un consumidor que solo
        mira algunas cámaras no debe impedir que la fuente termine.
        """
        if self._stop.is_set():
            return True
        if not self._started:
            return False
        return not any(th.is_alive() for th in self._threads)

    def stop(self) -> None:
        """Idempotente. Para los lectores y espera a que terminen (con timeout). No cierra el Recorder."""
        self._stop.set()
        for th in self._threads:
            if th is not threading.current_thread():
                th.join(timeout=JOIN_TIMEOUT_S)
        alive = [th.name for th in self._threads if th.is_alive()]
        if alive:
            warnings.warn(f"Hilos de captura que no han parado a tiempo: {alive}", RuntimeWarning)

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.stop()


# ----------------------------------------------------------------------------- vídeos como directo

class FileSource(_BaseSource):
    """Reproduce vídeos ya grabados como si fueran cámaras en directo (cumple `FrameSource`).

    offsets: desfase de cada vídeo en frames (`offset_frames` de session.json); el frame `i` de la cámara `c` es el
        instante `t = (i - offsets[c]) / fps`. Los frames con `t < 0` no se entregan.
    start_frame, stop_frame: recorte en frames de la cámara 0 (`stop_frame` excluido). No cambian `t`.
    speed: 1.0 = ritmo real del reloj de pared desde `start()` (2.0 = doble de rápido). Si leer va más lento que el
        vídeo, se saltan frames con `grab()` (sin convertirlos) en lugar de acumular retraso, y `latest()` da solo el
        más reciente. None = sin pausas y determinista: `latest()` entrega TODOS los frames en orden (cola acotada;
        el lector espera al consumidor).
    Fin: con `speed` numérico, la fuente termina en cuanto se acaba cualquier vídeo (o el tramo). Con `speed=None`
        cada cámara llega hasta su propio final, para que el reparto sea completo y reproducible.
    """

    def __init__(self, paths: list[str], offsets: list[int] | None = None, start_frame: int = 0,
                 stop_frame: int | None = None, speed: float | None = 1.0, names: list[str] | None = None,
                 recorder: Recorder | None = None):
        if not paths:
            raise ValueError("FileSource: hace falta al menos un vídeo")
        if speed is not None and speed <= 0:
            raise ValueError("FileSource: speed debe ser > 0 o None")
        self.paths = [str(p) for p in paths]
        n = len(self.paths)
        self.offsets = [int(o) for o in (offsets or [0] * n)]
        if len(self.offsets) != n:
            raise ValueError("FileSource: un offset por vídeo")
        self.names = list(names) if names else [Path(p).stem for p in self.paths]
        infos = [probe(p) for p in self.paths]
        self.infos = infos
        self.fps = float(infos[0].fps) or 30.0
        for inf in infos[1:]:
            if abs(inf.fps - self.fps) > 0.01 * self.fps:
                warnings.warn(f"FileSource: {inf.path} va a {inf.fps:.3f} fps y la cámara 0 a {self.fps:.3f}; "
                              "se usa el de la cámara 0 para el reloj común", RuntimeWarning)
        self.sizes = [(inf.width, inf.height) for inf in infos]
        self.speed = speed
        self.start_frame = int(start_frame)
        self.stop_frame = None if stop_frame is None else int(stop_frame)
        # tramo de cada cámara en sus propios frames: [first, end)
        o0 = self.offsets[0]
        self._ranges = []
        for c, inf in enumerate(infos):
            oc = self.offsets[c]
            first = max(0, oc, self.start_frame - o0 + oc)           # t >= 0 y recorte de inicio
            end = inf.n_frames if inf.n_frames > 0 else None
            if self.stop_frame is not None:
                e = self.stop_frame - o0 + oc
                end = e if end is None else min(end, e)
            self._ranges.append((first, end))
        self._eof = threading.Event()        # algún vídeo se ha acabado (con speed numérico, paran todos)
        # instante del reloj común en el que arranca la reproducción: el primer t entregable de todas las cámaras
        self._t_start = min((f - self.offsets[c]) / self.fps for c, (f, _) in enumerate(self._ranges))
        self.read_s = [0.0] * n              # tiempo total de lectura por cámara (diagnóstico)
        self.skipped = [0] * n               # frames saltados con grab() por ir tarde
        super().__init__(n, lossless=speed is None, recorder=recorder)

    def _t(self, c: int, i: int) -> float:
        return (i - self.offsets[c]) / self.fps

    def start(self) -> None:
        """Abre los vídeos y se coloca en el primer frame ANTES de poner el reloj en marcha: saltar a mitad de un
        vídeo largo cuesta decenas de ms, y si se hiciera después el primer frame ya saldría con retraso."""
        if self._started:
            return
        cv2 = _cv2()
        self._caps = []
        for c, p in enumerate(self.paths):
            cap = cv2.VideoCapture(p)
            if not cap.isOpened():
                for k in self._caps:
                    k.release()
                raise FileNotFoundError(f"No se puede abrir el vídeo: {p}")
            if self._ranges[c][0] > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, self._ranges[c][0])
            self._caps.append(cap)
        super().start()

    def _reader(self, c: int) -> None:
        first, end = self._ranges[c]
        cap = self._caps[c]
        try:
            i = first
            while not self._stop.is_set():
                if end is not None and i >= end:
                    break
                if self.speed is not None and self._eof.is_set():
                    break
                if self.speed is not None:
                    # frame que toca según el reloj de pared; los anteriores se saltan sin convertirlos
                    due_t = self._t_start + (time.monotonic() - self.t0_wall) * self.speed
                    target = int(np.floor(due_t * self.fps + 1e-6)) + self.offsets[c]
                    if end is not None:
                        target = min(target, end - 1)
                    ok = True
                    while i < target and ok:
                        ok = cap.grab()
                        i += 1
                        self.skipped[c] += 1
                    if not ok:
                        break
                    # si aún no es su momento, esperar (en trozos cortos para poder parar)
                    wait = self.t0_wall + (self._t(c, i) - self._t_start) / self.speed - time.monotonic()
                    while wait > 0 and not self._stop.is_set():
                        time.sleep(min(wait, 0.02))
                        wait = self.t0_wall + (self._t(c, i) - self._t_start) / self.speed - time.monotonic()
                    if self._stop.is_set():
                        break
                r0 = time.monotonic()
                ok, img = cap.read()
                tw = time.monotonic()
                self.read_s[c] += tw - r0
                if not ok:
                    break
                if not self._deliver(Frame(cam=c, index=i, t=self._t(c, i), image=img, t_wall=tw)):
                    break
                i += 1
        finally:
            cap.release()
            self._eof.set()


# ----------------------------------------------------------------------------- cámaras reales

def _is_local_file(spec) -> bool:
    return isinstance(spec, str) and "://" not in spec and os.path.isfile(spec)


class CameraSource(_BaseSource):
    """Cámaras reales (cumple `FrameSource`): índice de OpenCV (USB, Continuity Camera) o URL RTSP/HTTP.

    Un hilo por cámara con `cv2.VideoCapture(spec)` y `CAP_PROP_BUFFERSIZE=1` (para que OpenCV no guarde frames
    viejos). `t = time.monotonic() - arranque`, el mismo reloj para todas. `latest()` da el más reciente.
    Si una cámara de red se cae, se reintenta cada 2 s sin parar las demás. Si los fps reales se alejan más de un
    10 % de los pedidos, se avisa (una vez por cámara); los medidos quedan en `measured_fps`.
    Una ruta a un fichero local también vale (útil para probar sin cámara): se lee a `fps` y termina al acabarse.
    """

    def __init__(self, specs: list[int | str], fps: float = 30.0, size: tuple[int, int] | None = None,
                 names: list[str] | None = None, recorder: Recorder | None = None):
        if not specs:
            raise ValueError("CameraSource: hace falta al menos una cámara")
        self.specs = list(specs)
        n = len(self.specs)
        self.fps = float(fps)
        self.size = size
        self.names = list(names) if names else [f"CAM{k}" for k in range(n)]
        self.measured_fps: list[float | None] = [None] * n
        self.reconnects = [0] * n
        self._caps: list = [None] * n
        self.sizes = []
        for c, spec in enumerate(self.specs):
            cap = self._open(spec)
            if cap is None:
                if isinstance(spec, int) or _is_local_file(spec):
                    raise RuntimeError(f"CameraSource: no se puede abrir la cámara {self.names[c]} ({spec!r})")
                warnings.warn(f"CameraSource: {self.names[c]} ({spec}) no responde; se reintentará cada "
                              f"{RECONNECT_S:.0f} s", RuntimeWarning)
                self.sizes.append(tuple(size) if size else (0, 0))
            else:
                self._caps[c] = cap
                self.sizes.append(self._cap_size(cap, size))
        super().__init__(n, lossless=False, recorder=recorder)

    def _open(self, spec):
        cv2 = _cv2()
        cap = cv2.VideoCapture(spec)
        if not cap.isOpened():
            cap.release()
            return None
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not _is_local_file(spec):
            if self.size:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(self.size[0]))
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(self.size[1]))
            cap.set(cv2.CAP_PROP_FPS, self.fps)
        return cap

    @staticmethod
    def _cap_size(cap, fallback) -> tuple[int, int]:
        cv2 = _cv2()
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if w <= 0 or h <= 0:
            return tuple(fallback) if fallback else (0, 0)
        return (w, h)

    def _reader(self, c: int) -> None:
        spec = self.specs[c]
        local = _is_local_file(spec)
        cap = self._caps[c]
        idx = 0
        n_check, t_check = 0, None
        warned = False
        period = 1.0 / self.fps
        next_due = time.monotonic()
        try:
            while not self._stop.is_set():
                if cap is None:                          # caída: reintento cada RECONNECT_S sin bloquear a nadie
                    if self._stop.wait(RECONNECT_S):
                        break
                    cap = self._open(spec)
                    if cap is not None:
                        self.reconnects[c] += 1
                        warnings.warn(f"CameraSource: {self.names[c]} reconectada", RuntimeWarning)
                        n_check, t_check = 0, None
                    continue
                if local:                                # un fichero no marca ritmo: se le impone el pedido
                    wait = next_due - time.monotonic()
                    if wait > 0 and self._stop.wait(wait):
                        break
                    next_due = max(next_due + period, time.monotonic() - period)
                ok, img = cap.read()
                tw = time.monotonic()
                if not ok:
                    cap.release()
                    cap = None
                    if local or isinstance(spec, int):
                        break                            # fin de fichero o cámara USB desconectada
                    warnings.warn(f"CameraSource: se ha perdido {self.names[c]}; reintento cada "
                                  f"{RECONNECT_S:.0f} s", RuntimeWarning)
                    continue
                if not self._deliver(Frame(cam=c, index=idx, t=tw - self.t0_wall, image=img, t_wall=tw)):
                    break
                idx += 1
                # fps reales medidos en ventanas de FPS_CHECK_S
                if t_check is None:
                    t_check, n_check = tw, 0
                else:
                    n_check += 1
                    if tw - t_check >= FPS_CHECK_S:
                        real = n_check / (tw - t_check)
                        self.measured_fps[c] = real
                        if not warned and abs(real - self.fps) > FPS_TOL * self.fps:
                            warned = True
                            warnings.warn(f"CameraSource: {self.names[c]} da {real:.1f} fps y se pidieron "
                                          f"{self.fps:.1f}", RuntimeWarning)
                        t_check, n_check = tw, 0
        finally:
            if cap is not None:
                cap.release()
            self._caps[c] = None


# ----------------------------------------------------------------------------- desde session.json

def open_session_source(session_json: str, speed: float | None = 1.0, start_s: float = 0.0,
                        duration_s: float | None = None) -> FileSource:
    """FileSource de una sesión grabada: rutas, desfases (`offset_frames` o flash) y tramo de session.json.

    `start_s` es el reloj de la sesión (t = 100 empieza en el frame 100·fps + offset de la cámara 0); con
    `start_s=0` se empieza en el `start_frame` de la sesión. `duration_s` corta el tramo; sin él, hasta el
    `stop_frame` de la sesión (o el final de los vídeos).
    """
    cfg = load_session(session_json)
    cams = cfg["cameras"]
    paths = [c["video"] for c in cams]
    infos = [probe(p) for p in paths]
    offsets = resolve_offsets(cfg, infos, log=lambda *a: None)
    fps = float(infos[0].fps) or 30.0
    if start_s > 0:
        start = int(round(start_s * fps)) + offsets[0]
    else:
        start = int(cfg.get("start_frame") or 0)
    if duration_s is not None:
        stop = start + int(round(duration_s * fps))
    else:
        stop = cfg.get("stop_frame")
        stop = int(stop) if stop is not None and int(stop) > start else None
    return FileSource(paths, offsets=offsets, start_frame=start, stop_frame=stop, speed=speed,
                      names=[c["name"] for c in cams])
