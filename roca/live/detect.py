"""Detector 2D rápido de jinete y caballo para el modo en vivo (ESPEC_TIEMPO_REAL §4.2, agente roca-detector).

Una instancia de `FastDetector` por cámara: guarda el estado de seguimiento de esa cámara. Los modelos se
comparten entre cámaras (`build_detectors`): las sesiones de onnxruntime admiten llamadas desde varios hilos a la
vez y así no se cargan dos copias de RTMW en memoria.

Qué hace en cada frame (y por qué, con lo medido en este Mac, M5, ver docs/fabrica/bench.json):

  * **Jinete en todos los frames**, con el mismo modelo que el pipeline de después (RTMW-x-l 256×192, modo
    `balanced` de rtmlib) para dar los mismos puntos. La caja sale de los puntos del frame anterior
    (`box_from_keypoints`, desplazada con la velocidad de la pelvis); la búsqueda de personas (YOLOX-m) solo al
    principio y cuando se pierde al jinete. Con CoreML (MLProgram, GPU) la pose cuesta ~10 ms y YOLOX ~21 ms,
    frente a ~35 y ~70 ms en CPU, con los mismos puntos (diferencia 0,00 px). El modo `lightweight` apenas ahorra
    (~8 ms de pose) y su YOLOX-tiny a 416 px no encuentra al jinete lejano en 1080p, así que no compensa.
  * **Caballo 1 de cada `horse_every` frames**, buscado en el recorte cuadrado bajo el jinete
    (`roca.detectors.guided.crop_square`). Lo caro de SuperAnimal es su detector de cajas (Faster R-CNN, ~100 ms);
    la pose HRNet son ~20 ms en `mps`. Por eso, si hay un caballo reciente, su caja sale de sus propios puntos
    (desplazados con la pelvis del jinete) y solo corre la pose; el detector de cajas solo al principio, cuando la
    pose no da un caballo creíble bajo el jinete o cuando se pierde.
  * `horse_every = 2` por defecto (la ESPEC proponía 3): con 2 cámaras da ~35 Hz por cámara y ~17 Hz de caballo
    detectado, con un caballo algo más fiel que con 3 (1,7-2,5 px frente a 2,0-2,9 px de mediana) y margen para
    más cámaras; con 1 baja a ~19 Hz.
  * **Entre medias, propagación**: los puntos del último caballo detectado se mueven con el desplazamiento de las
    caderas del jinete, con confianza ×0,6 y `meta["horse_propagated"] = True`.

Modelos del caballo (`horse=`):
  * `"guided"`: SuperAnimal-Quadruped (DeepLabCut). **solo_prototipo**: licencia no comercial, no puede ir al
    producto.
  * `"onnx:<ruta.onnx>"`: un modelo propio top-down de mapas de calor (p. ej. HRNet entrenado con datos propios
    y exportado a ONNX). Entrada (1, 3, H, W) RGB normalizada; salida (1, J, h, w) de mapas de calor. Los nombres
    de los puntos y la normalización van en `<ruta>.json`: {"bodyparts": [...], "mapping": {...}?,
    "mean": [...]?, "std": [...]?}; sin "mapping", los nombres deben ser los de `HORSE_KP`. No tiene detector de
    cajas: la caja sale del caballo anterior o, si no hay, de la zona bajo el jinete.
  * `"none"`: solo jinete.

`device`: `"auto"` (por defecto: CoreML para onnxruntime y `mps` para torch si existen; es lo más rápido
medido), `"cpu"`, o `"coreml"`/`"mps"` (igual que auto). Las firmas de la ESPEC §4.2 se respetan; los valores por
defecto de `rider_mode` y `device` son los elegidos por el benchmark.
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

import numpy as np

from ..detectors.base import apply_mapping
from ..detectors.guided import GOOD_POINTS, SuperAnimalCrops, crop_square
from ..detectors.horse import SA_TO_ROCA
from ..detectors.rider import RTMPoseRider, body_ok, box_from_keypoints, on_horse
from ..core.skeleton import HORSE_KP, RIDER_KP
from .contracts import N_H, N_R, Detection2D, Frame

PROPAGATED_CONF = 0.6      # factor de confianza de los puntos del caballo propagados (ESPEC §4.2)
HIPS = [11, 12]            # caderas en COCO-17 / COCO-WholeBody

_MODELS: dict = {}         # modelos compartidos entre cámaras: clave -> objeto
_MODELS_LOCK = threading.Lock()


# ----------------------------------------------------------------------------- onnxruntime

def _has_coreml() -> bool:
    import onnxruntime as ort
    return "CoreMLExecutionProvider" in ort.get_available_providers()


def _resolve_device(device: str) -> tuple[str, str]:
    """-> (proveedor de onnxruntime "coreml"|"cpu", dispositivo de torch "mps"|"cpu")."""
    if device == "cpu":
        return "cpu", "cpu"
    if device not in ("auto", "coreml", "mps"):
        raise ValueError(f"device desconocido: {device} (auto | cpu | coreml | mps)")
    import torch
    return ("coreml" if _has_coreml() else "cpu"), ("mps" if torch.backends.mps.is_available() else "cpu")


def ort_session(path: str, provider: str = "coreml", threads: int = 0):
    """Sesión de onnxruntime con el proveedor y los hilos pedidos.

    CoreML en formato MLProgram con todas las unidades: es el que da los mismos puntos que la CPU (el formato
    NeuralNetwork, en fp16, se desvía hasta 35-45 px en algunos modelos y no admite el YOLOX de rtmlib).
    `threads` = intra_op_num_threads (0 = lo que decida onnxruntime); solo importa en CPU.
    """
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if threads:
        so.intra_op_num_threads = int(threads)
    if provider == "coreml":
        providers = [("CoreMLExecutionProvider", {"ModelFormat": "MLProgram", "MLComputeUnits": "ALL"}),
                     "CPUExecutionProvider"]
    elif provider == "cpu":
        providers = ["CPUExecutionProvider"]
    else:
        raise ValueError(f"proveedor desconocido: {provider}")
    return ort.InferenceSession(path, sess_options=so, providers=providers)


def _rider_model(mode: str, backend: str, provider: str, threads: int, model: str) -> RTMPoseRider:
    """RTMPoseRider de roca/detectors/rider.py con sus sesiones rehechas con el proveedor e hilos elegidos
    (rtmlib las crea sin opciones)."""
    key = ("rider", mode, backend, provider, threads, model)
    with _MODELS_LOCK:
        if key not in _MODELS:
            r = RTMPoseRider(mode=mode, backend=backend, device="cpu", model=model)
            if backend == "onnxruntime":
                for m in (r.model.det_model, r.model.pose_model):
                    m.session = ort_session(m.onnx_model, provider, threads)
            _MODELS[key] = r
        return _MODELS[key]


def _cpu_detector(rider: RTMPoseRider, threads: int):
    """Copia del YOLOX de `rider` con una sesión de CPU (repliegue si CoreML falla). Una por modelo compartido,
    creada bajo `_MODELS_LOCK`; la sesión original del modelo no se cambia nunca (varios hilos la usan a la vez)."""
    import copy

    key = ("yolox_cpu", id(rider), threads)
    with _MODELS_LOCK:
        if key not in _MODELS:
            m = rider.model.det_model
            cpu = copy.copy(m)
            cpu.session = ort_session(m.onnx_model, "cpu", threads)
            _MODELS[key] = cpu
        return _MODELS[key]


# ----------------------------------------------------------------------------- modelos del caballo

class GuidedHorse:
    """SuperAnimal-Quadruped sobre el recorte bajo el jinete. **solo_prototipo** (licencia no comercial).

    `full`: detector de cajas + pose (lo mismo que `SuperAnimalCrops.__call__`). `pose`: solo la pose con una caja
    dada (la del caballo anterior). Un cerrojo: torch en `mps` no admite bien llamadas desde varios hilos.
    """
    has_detector = True

    def __init__(self, device: str = "cpu", model_name: str = "hrnet_w32",
                 detector_name: str = "fasterrcnn_mobilenet_v3_large_fpn"):
        self.sa = SuperAnimalCrops(model_name=model_name, detector_name=detector_name, device=device)
        self.names = self.sa.names
        self.mapping = SA_TO_ROCA
        self.lock = threading.Lock()

    def full(self, crop_rgb: np.ndarray, fallback_box: tuple) -> np.ndarray | None:
        with self.lock:
            return self.sa([crop_rgb], [fallback_box])[0]

    def pose(self, crop_rgb: np.ndarray, box: tuple) -> np.ndarray | None:
        with self.lock:
            return self.sa._run([crop_rgb], [self.sa._box(*box)])[0]


class OnnxHorse:
    """Modelo propio top-down de mapas de calor en ONNX (camino para el producto, sin SuperAnimal).

    Ver el docstring del módulo para el formato. Decodificación: máximo del mapa de calor con el ajuste de
    un cuarto de píxel hacia el vecino mayor (el habitual de los modelos top-down).
    """
    has_detector = False

    def __init__(self, path: str, provider: str = "coreml", threads: int = 0):
        if not os.path.exists(path):
            raise FileNotFoundError(f"No existe el modelo del caballo: {path}")
        meta_p = Path(path).with_suffix(".json")
        meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
        self.names = list(meta.get("bodyparts", HORSE_KP))
        self.mapping = meta.get("mapping") or {n: n for n in HORSE_KP if n in self.names}
        self.mean = np.asarray(meta.get("mean", [0.485, 0.456, 0.406]), np.float32)
        self.std = np.asarray(meta.get("std", [0.229, 0.224, 0.225]), np.float32)
        self.session = ort_session(path, provider, threads)
        shp = self.session.get_inputs()[0].shape
        self.in_h, self.in_w = (int(shp[2]), int(shp[3])) if isinstance(shp[2], int) else (256, 256)

    def full(self, crop_rgb, fallback_box):
        return self.pose(crop_rgb, fallback_box)

    def pose(self, crop_rgb: np.ndarray, box: tuple) -> np.ndarray | None:
        import cv2

        x, y, w, h = map(float, box)
        # caja con la proporción de la entrada del modelo, centrada en la pedida
        ar = self.in_w / self.in_h
        if w / max(h, 1e-6) > ar:
            h = w / ar
        else:
            w = h * ar
        cx, cy = x + box[2] / 2, y + box[3] / 2
        x0, y0 = cx - w / 2, cy - h / 2
        sx, sy = self.in_w / w, self.in_h / h
        M = np.array([[sx, 0, -x0 * sx], [0, sy, -y0 * sy]], np.float32)
        inp = cv2.warpAffine(crop_rgb, M, (self.in_w, self.in_h), flags=cv2.INTER_LINEAR)
        inp = ((inp.astype(np.float32) / 255.0 - self.mean) / self.std).transpose(2, 0, 1)[None]
        hm = self.session.run(None, {self.session.get_inputs()[0].name: np.ascontiguousarray(inp)})[0][0]
        J, hh, hw = hm.shape
        flat = hm.reshape(J, -1)
        idx = flat.argmax(1)
        py, px = (idx // hw).astype(float), (idx % hw).astype(float)
        conf = flat.max(1)
        for j in range(J):
            ix, iy = int(px[j]), int(py[j])
            if 0 < ix < hw - 1:
                px[j] += 0.25 * np.sign(hm[j, iy, ix + 1] - hm[j, iy, ix - 1])
            if 0 < iy < hh - 1:
                py[j] += 0.25 * np.sign(hm[j, iy + 1, ix] - hm[j, iy - 1, ix])
        u = x0 + (px + 0.5) * (w / hw) - 0.5 * (w / self.in_w)
        v = y0 + (py + 0.5) * (h / hh) - 0.5 * (h / self.in_h)
        return np.stack([u, v, np.clip(conf, 0, 1)], 1)


def _horse_model(horse: str, torch_device: str, provider: str, threads: int):
    if horse in ("none", None, ""):
        return None
    key = ("horse", horse, torch_device, provider, threads)
    with _MODELS_LOCK:
        if key not in _MODELS:
            if horse == "guided":
                _MODELS[key] = GuidedHorse(device=torch_device)
            elif horse.startswith("onnx:"):
                _MODELS[key] = OnnxHorse(horse[5:], provider, threads)
            else:
                raise ValueError(f"horse desconocido: {horse} (guided | onnx:<ruta> | none)")
        return _MODELS[key]


# ----------------------------------------------------------------------------- detector por cámara

def _hips(kp, sc, min_conf):
    """Centro de las caderas (esqueleto del detector) o None si no son fiables."""
    if not (sc[HIPS] >= min_conf).all():
        return None
    return kp[HIPS].mean(axis=0)


class FastDetector:
    """Cumple `LiveDetector`. Ver el docstring del módulo."""

    def __init__(self, cam: int, fps: float, rider_mode: str = "balanced", horse: str = "guided",
                 horse_every: int = 2, device: str = "auto", backend: str = "onnxruntime", min_conf: float = 0.3,
                 threads: int = 0, crop_px: int = 640, max_people: int = 3, track_s: float = 0.5,
                 horse_track_s: float = 0.5, idle_s: float = 0.15, rider_model: str = "wholebody"):
        self.cam, self.fps = cam, float(fps)
        self.min_conf = min_conf
        self.horse_every = max(1, int(horse_every))
        self.crop_px, self.max_people = crop_px, max_people
        self.track_s, self.horse_track_s, self.idle_s = track_s, horse_track_s, idle_s
        provider, torch_dev = _resolve_device(device)
        self.config = {"rider_mode": rider_mode, "rider_model": rider_model, "horse": horse,
                       "horse_every": self.horse_every, "ort_provider": provider, "torch_device": torch_dev,
                       "threads": threads, "crop_px": crop_px, "backend": backend}
        self.rider = _rider_model(rider_mode, backend, provider, threads, rider_model)
        self.horse = _horse_model(horse, torch_dev, provider, threads)
        self.reset()

    def reset(self) -> None:
        """Olvida el seguimiento (p. ej. al cambiar de vídeo)."""
        self.prev = None          # (t, kp_src, sc_src, pelvis) del último jinete
        self.prev2 = None         # el anterior a prev (para la velocidad de la pelvis)
        self.last_horse = None    # (t, hk (26,2), hc (26,), pelvis) del último caballo DETECTADO
        self.since_horse = 10 ** 9   # frames procesados desde el último intento de caballo
        self.idle_until = -np.inf
        self.stats = {"frames": 0, "seguido": 0, "busqueda": 0, "sin_jinete": 0, "omitido": 0,
                      "caballo_pose": 0, "caballo_detector": 0, "caballo_propagado": 0, "caballo_no": 0}

    # ------------------------------------------------------------------ jinete
    def _tracked_box(self, t, W, H):
        if self.prev is None or t - self.prev[0] > self.track_s:
            return None
        shift = (0.0, 0.0)
        p1, p2 = self.prev, self.prev2
        if p2 is not None and p1[3] is not None and p2[3] is not None and 0 < p1[0] - p2[0] <= self.track_s:
            # velocidad constante de la pelvis hasta este frame (en vivo se saltan frames)
            v = (p1[3] - p2[3]) / (p1[0] - p2[0])
            shift = tuple(np.clip(v * (t - p1[0]), -0.25 * H, 0.25 * H))
        return box_from_keypoints(p1[1], p1[2], W, H, self.min_conf, shift=shift)

    def _people_boxes(self, img) -> list:
        """Cajas de personas (YOLOX). Con CoreML, el YOLOX de rtmlib lanza una excepción cuando NO hay ninguna
        caja (el proveedor no admite tensores vacíos tras el filtro de puntuación): eso es "nadie", no un fallo.
        Cualquier otro error se repite con una copia de YOLOX en CPU (`_cpu_detector`). El modelo se comparte entre
        cámaras, así que nunca se toca su `session`: la copia es otro objeto, creado una sola vez bajo cerrojo."""
        try:
            return self.rider._detect_people(img)
        except Exception as e:      # onnxruntime.capi.onnxruntime_pybind11_state.Fail
            if "zero elements" in str(e):
                return []
            boxes = _cpu_detector(self.rider, self.config["threads"])(img)
            return [list(map(float, b[:4])) for b in np.asarray(boxes).reshape(-1, 4)] if len(boxes) else []

    def _search(self, img):
        """Búsqueda completa: personas creíbles, las más cercanas al jinete anterior (o las más seguras) primero."""
        boxes = self._people_boxes(img)
        if not boxes:
            return []
        kps, sc = self.rider._pose(img, boxes)
        cand = [i for i in range(len(kps)) if body_ok(sc[i], self.min_conf)]
        if self.prev is not None and self.prev[3] is not None:
            ref = self.prev[3]
            cand.sort(key=lambda i: np.linalg.norm(kps[i][HIPS].mean(0) - ref))
        else:
            cand.sort(key=lambda i: -float(sc[i, :17].mean()))
        return [(kps[i], sc[i]) for i in cand[: self.max_people]]

    # ------------------------------------------------------------------ caballo
    def _crop(self, img, kp, sc):
        import cv2

        H, W = img.shape[:2]
        g = crop_square(kp, sc, W, H, self.min_conf)
        if g is None:
            return None, None
        x0, y0, s = g
        crop = cv2.cvtColor(img[y0:y0 + s, x0:x0 + s], cv2.COLOR_BGR2RGB)
        return cv2.resize(crop, (self.crop_px, self.crop_px), interpolation=cv2.INTER_CUBIC), g

    def _to_image(self, r, g):
        x0, y0, s = g
        k = r[:, :2] * (s / self.crop_px) + [x0, y0]
        hk, hc = apply_mapping(self.horse.names, k, r[:, 2], self.horse.mapping, HORSE_KP)
        return hk, hc, int((r[:, 2] >= 0.4).sum())

    def _horse_box_in_crop(self, g, pelvis):
        """Caja (x, y, w, h) en el recorte a partir del último caballo detectado, movido con la pelvis."""
        if self.last_horse is None:
            return None
        _, hk, hc, pel0 = self.last_horse
        ok = (hc >= self.min_conf) & np.isfinite(hk[:, 0])
        if ok.sum() < 4:
            return None
        p = hk[ok] + (pelvis - pel0 if pelvis is not None and pel0 is not None else 0.0)
        x0, y0, s = g
        q = (p - [x0, y0]) * (self.crop_px / s)
        (a, b), (c, d) = q.min(0), q.max(0)
        w, h, m = c - a, d - b, 0.15
        a, b = max(0.0, a - m * w), max(0.0, b - m * h)
        c, d = min(float(self.crop_px), c + m * w), min(float(self.crop_px), d + m * h)
        return (a, b, c - a, d - b) if c - a > 16 and d - b > 16 else None

    def _horse_for(self, img, kp, sc, t, use_detector: bool):
        """Caballo bajo una persona: (hk, hc, n_buenos, cómo) o None. Primero solo pose con la caja del
        caballo anterior; si no da un caballo creíble montado, detector de cajas (si el modelo lo tiene)."""
        crop, g = self._crop(img, kp, sc)
        if crop is None:
            return None
        pel = _hips(kp, sc, self.min_conf)
        tries = []
        if self.last_horse is not None and t - self.last_horse[0] <= self.horse_track_s:
            b = self._horse_box_in_crop(g, pel)
            if b is not None:
                tries.append(("pose", b))
        fb = (0, 0.15 * self.crop_px, self.crop_px, 0.85 * self.crop_px)
        if use_detector or not tries:
            tries.append(("detector", fb))
        for how, b in tries:
            r = self.horse.full(crop, b) if how == "detector" else self.horse.pose(crop, b)
            if r is None:
                continue
            hk, hc, n = self._to_image(r, g)
            if n >= GOOD_POINTS and on_horse(kp, sc, hk, hc, self.min_conf):
                return hk, hc, n, how
            if how == "detector" and n >= GOOD_POINTS:
                return hk, hc, n, "sin_montar"
        return None

    def _propagated(self, pelvis):
        if self.last_horse is None:
            return None
        _, hk, hc, pel0 = self.last_horse
        shift = pelvis - pel0 if pelvis is not None and pel0 is not None else 0.0
        return hk + shift, hc * PROPAGATED_CONF

    # ------------------------------------------------------------------ un frame
    def __call__(self, frame: Frame) -> Detection2D:
        t0 = time.perf_counter()
        out = Detection2D.empty(frame.cam, frame.index, frame.t, frame.t_wall)
        st = self.stats
        st["frames"] += 1
        t = frame.t
        if self.prev is not None and t < self.prev[0]:
            self.reset()          # el tiempo va hacia atrás: otro vídeo u otro tramo
            st = self.stats
            st["frames"] += 1
        if t < self.idle_until:
            st["omitido"] += 1
            out.meta = {"rider": "omitido", "horse_propagated": False}
            out.infer_s = time.perf_counter() - t0
            return out
        img = frame.image
        H, W = img.shape[:2]
        meta = {"rider": None, "horse": None, "horse_propagated": False}

        rider = None          # (kp_src, sc_src)
        horse = None          # (hk, hc, n, cómo)
        want_horse = self.horse is not None and self.since_horse + 1 >= self.horse_every
        b = self._tracked_box(t, W, H)
        if b is not None:
            kps, sc = self.rider._pose(img, [b])
            if body_ok(sc[0], self.min_conf):
                rider = (kps[0], sc[0])
                meta["rider"] = "seguido"
                meta["rider_box"] = [round(float(v), 1) for v in b]
        if rider is not None and want_horse:
            # primero solo la pose con la caja del caballo anterior; el detector de cajas si no sale
            horse = self._horse_for(img, *rider, t, use_detector=self.horse.has_detector)
            if horse is not None and horse[3] == "sin_montar":
                rider, horse = None, None     # la caja seguida dio una persona sin caballo debajo: buscar
        if rider is None:
            meta["rider"] = "busqueda"
            people = self._search(img)
            st["busqueda"] += 1
            best = None
            for kp, sc in people:
                if self.horse is None:
                    best = (kp, sc, None)
                    break
                h = self._horse_for(img, kp, sc, t, use_detector=self.horse.has_detector)
                if h is not None and h[3] != "sin_montar" and (best is None or h[2] > best[2][2]):
                    best = (kp, sc, h)
            if best is None and people and self.horse is None:
                best = (*people[0], None)
            if best is not None:
                rider, horse = (best[0], best[1]), best[2]
                if self.horse is not None:
                    want_horse = True
            elif people and self.prev is not None and t - self.prev[0] <= 2.0:
                # posible caída: la persona más cercana a donde estaba el jinete (como rider.py / guided.py)
                rider = people[0]
                meta["rider"] = "fuera_caballo"
        else:
            st["seguido"] += 1

        pelvis = None
        if rider is not None:
            kp, sc = rider
            out.rider_kp, out.rider_conf = self.rider._to_roca(kp, sc)
            pelvis = _hips(kp, sc, self.min_conf)
            self.prev2, self.prev = self.prev, (t, kp, sc, pelvis)
        else:
            st["sin_jinete"] += 1
            if self.prev is None or t - self.prev[0] > 2.0:
                self.idle_until = t + self.idle_s   # nadie a la vista: no buscar en cada frame

        if self.horse is not None:
            if want_horse:
                self.since_horse = 0
            else:
                self.since_horse += 1
            if horse is not None:
                out.horse_kp, out.horse_conf = horse[0], horse[1]
                self.last_horse = (t, horse[0], horse[1], pelvis)
                meta["horse"] = horse[3]
                st["caballo_pose" if horse[3] == "pose" else "caballo_detector"] += 1
            else:
                fresh = self.last_horse is not None and t - self.last_horse[0] <= self.horse_track_s
                prop = self._propagated(pelvis) if fresh and rider is not None else None
                if prop is not None:
                    out.horse_kp, out.horse_conf = prop
                    meta["horse"] = "propagado"
                    meta["horse_propagated"] = True
                    st["caballo_propagado"] += 1
                else:
                    st["caballo_no"] += 1
        out.meta = meta
        out.infer_s = time.perf_counter() - t0
        return out


def build_detectors(n_cams: int, fps: float, cfg: dict | None = None) -> list[FastDetector]:
    """Un FastDetector por cámara con los modelos compartidos. `cfg`: argumentos de FastDetector."""
    cfg = dict(cfg or {})
    return [FastDetector(c, fps, **cfg) for c in range(n_cams)]
