"""Detector del jinete vía rtmlib: RTMW de cuerpo completo (133 puntos, por defecto) o RTMPose (COCO-17).

  * "wholebody" (RTMW, COCO-WholeBody): cuerpo + pies (talón, punta) + manos. Es lo que necesita la doma:
    talón abajo, pie en el estribo y manos (centro de la mano en vez de la muñeca).
  * "body" (RTMPose, COCO-17): sólo cuerpo; talón y punta quedan sin detectar.

Seguimiento (por defecto): búsqueda completa de personas sólo al inicio y cuando se pierde al jinete; el
resto de frames, la caja sale del frame anterior o de la zona del caballo (ver detect_video). Si al inicio
no hay nadie montado, la cámara no procesa el jinete (sesiones sólo de caballo, como PFERD).
`"track": false` vuelve a la búsqueda completa en cada frame.

Un modelo ajustado con datos propios (ONNX exportado desde MMPose) se usa con "pose": "<ruta o url .onnx/.zip>"
y "pose_input_size": [ancho, alto].

rtmlib descarga los modelos ONNX la primera vez. Backends:
  - "onnxruntime" (por defecto): requiere onnxruntime (Python 3.10-3.12, ver requirements-video.txt).
  - "opencv": cv2.dnn. Con OpenCV 5.0 falla en el detector YOLOX (error en la capa 'gather');
    sólo sirve con OpenCV 4.x.
"""
from __future__ import annotations

import numpy as np

from ..core.skeleton import RIDER_KP, hidx
from .base import apply_mapping

COCO17 = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
    "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle",
]
FEET6 = ["left_big_toe", "left_small_toe", "left_heel", "right_big_toe", "right_small_toe", "right_heel"]
HAND21 = ["wrist", "thumb1", "thumb2", "thumb3", "thumb4", "index1", "index2", "index3", "index4",
          "middle1", "middle2", "middle3", "middle4", "ring1", "ring2", "ring3", "ring4",
          "pinky1", "pinky2", "pinky3", "pinky4"]
# COCO-WholeBody (133): cuerpo 17, pies 6, cara 68, mano izquierda 21, mano derecha 21
WHOLEBODY133 = (COCO17 + FEET6 + [f"face_{i}" for i in range(68)]
                + [f"left_hand_{n}" for n in HAND21] + [f"right_hand_{n}" for n in HAND21])
assert len(WHOLEBODY133) == 133

# COCO usa izquierda/derecha del sujeto, igual que ROCA.
COCO_TO_ROCA = {
    "head": {"mean": ["left_ear", "right_ear"]},
    "neck": {"mean": ["left_shoulder", "right_shoulder"]},
    "L_shoulder": "left_shoulder", "R_shoulder": "right_shoulder",
    "L_elbow": "left_elbow", "R_elbow": "right_elbow",
    "L_hand": "left_wrist", "R_hand": "right_wrist",
    "L_hip": "left_hip", "R_hip": "right_hip",
    "L_knee": "left_knee", "R_knee": "right_knee",
    "L_ankle": "left_ankle", "R_ankle": "right_ankle",
    "L_heel": None, "R_heel": None, "L_toe": None, "R_toe": None,
}

# Con cuerpo completo: mano = centro de los nudillos del índice y el meñique (donde van las riendas);
# punta del pie = dedo gordo (en el estribo la bota tapa el resto).
WHOLEBODY_TO_ROCA = {
    **COCO_TO_ROCA,
    "L_hand": {"mean": ["left_hand_index1", "left_hand_pinky1"]},
    "R_hand": {"mean": ["right_hand_index1", "right_hand_pinky1"]},
    "L_heel": "left_heel", "R_heel": "right_heel",
    "L_toe": "left_big_toe", "R_toe": "right_big_toe",
}

MODELS = {"body": (COCO17, COCO_TO_ROCA), "wholebody": (WHOLEBODY133, WHOLEBODY_TO_ROCA)}


def select_rider(people_kp: np.ndarray, people_conf: np.ndarray, horse_kp: np.ndarray | None,
                 horse_conf: np.ndarray | None, min_conf: float = 0.3) -> int | None:
    """Elige a la persona montada entre todas las detectadas en el frame.

    Con caballo: la persona con las caderas más cerca de la cruz (y por encima de ella en la imagen).
    Sin caballo: la de mayor confianza media por tamaño (el jinete suele ser la persona más grande).
    Las caderas son los índices 11 y 12 tanto en COCO-17 como en COCO-WholeBody.
    """
    n = len(people_kp)
    if n == 0:
        return None
    hips = people_kp[:, [11, 12]].mean(axis=1)
    hip_ok = (people_conf[:, [11, 12]] >= min_conf).all(axis=1)
    if horse_kp is not None and horse_conf is not None:
        w = hidx("withers")
        if horse_conf[w] >= min_conf and not np.isnan(horse_kp[w, 0]):
            wx, wy = horse_kp[w]
            d = np.linalg.norm(hips - [wx, wy], axis=1)
            d[~hip_ok] = np.inf
            d[hips[:, 1] > wy + 0.5 * _horse_height(horse_kp, horse_conf, min_conf)] = np.inf  # caderas bajo el caballo
            if np.isfinite(d).any():
                return int(np.argmin(d))
    body = slice(0, 17)  # la confianza media sólo del cuerpo (la cara y las manos suelen ser bajas de lejos)
    span = np.nanmax(people_kp[:, body, 1], axis=1) - np.nanmin(people_kp[:, body, 1], axis=1)
    return int(np.argmax(people_conf[:, body].mean(axis=1) * np.nan_to_num(span)))


def _horse_height(kp, conf, min_conf):
    ok = conf >= min_conf
    if ok.sum() < 2:
        return np.inf
    return float(np.nanmax(kp[ok, 1]) - np.nanmin(kp[ok, 1]))


# ----------------------------------------------------------------------------- caja del jinete a partir del caballo

def horse_visible(horse_kp, horse_conf, min_conf: float = 0.3, min_points: int = 4) -> bool:
    if horse_kp is None or horse_conf is None:
        return False
    return int(((horse_conf >= min_conf) & np.isfinite(horse_kp[:, 0])).sum()) >= min_points


def rider_box_from_horse(horse_kp, horse_conf, width: int, height: int, min_conf: float = 0.3) -> list[float] | None:
    """Zona donde tiene que estar un jinete montado: a lo largo del caballo (con margen para manos y saludo) y
    desde ~0,9 alturas de caballo por encima de la cruz (cabeza, brazos) hasta la tripa (pies en el estribo)."""
    ok = (horse_conf >= min_conf) & np.isfinite(horse_kp[:, 0])
    if ok.sum() < 4:
        return None
    p = horse_kp[ok]
    x0, x1 = p[:, 0].min(), p[:, 0].max()
    y0, y1 = p[:, 1].min(), p[:, 1].max()
    w, h = max(x1 - x0, 1.0), max(y1 - y0, 1.0)
    wi = hidx("withers")
    wy = horse_kp[wi, 1] if ok[wi] else y0 + 0.25 * h
    bx0, bx1 = x0 - 0.15 * w, x1 + 0.15 * w
    by0, by1 = wy - 0.9 * h, wy + 0.6 * h
    bx0, by0 = max(0.0, bx0), max(0.0, by0)
    bx1, by1 = min(float(width), bx1), min(float(height), by1)
    return [bx0, by0, bx1, by1] if bx1 - bx0 > 8 and by1 - by0 > 8 else None


def box_from_keypoints(kp, conf, width: int, height: int, min_conf: float = 0.3, margin: float = 0.25,
                       shift=(0.0, 0.0)) -> list[float] | None:
    """Caja ajustada a los puntos de una persona (frame anterior), ampliada y desplazada con el caballo."""
    body = slice(0, 17)
    ok = (conf[body] >= min_conf) & np.isfinite(kp[body, 0])
    if ok.sum() < 6:
        return None
    p = kp[body][ok] + np.asarray(shift, float)
    x0, y0 = p.min(0)
    x1, y1 = p.max(0)
    mx, my = margin * max(x1 - x0, 10), margin * max(y1 - y0, 10)
    b = [max(0.0, x0 - mx), max(0.0, y0 - my), min(float(width), x1 + mx), min(float(height), y1 + my)]
    return b if b[2] - b[0] > 8 and b[3] - b[1] > 8 else None


def body_ok(conf, min_conf: float = 0.3, min_points: int = 8) -> bool:
    """La pose es creíble: suficientes puntos del cuerpo y las dos caderas."""
    return int((conf[:17] >= min_conf).sum()) >= min_points and bool((conf[[11, 12]] >= min_conf).all())


def on_horse(kp, conf, horse_kp, horse_conf, min_conf: float = 0.3) -> bool:
    """¿Las caderas de esta persona están sobre el caballo (cerca de la cruz y por encima de la tripa)?"""
    if not horse_visible(horse_kp, horse_conf, min_conf) or not (conf[[11, 12]] >= min_conf).all():
        return False
    hips = kp[[11, 12]].mean(axis=0)
    ok = (horse_conf >= min_conf) & np.isfinite(horse_kp[:, 0])
    p = horse_kp[ok]
    h = max(float(p[:, 1].max() - p[:, 1].min()), 1.0)
    x0, x1 = p[:, 0].min(), p[:, 0].max()
    wi = hidx("withers")
    if ok[wi]:
        wx, wy = horse_kp[wi]
        return bool(np.hypot(hips[0] - wx, hips[1] - wy) < 0.8 * h and hips[1] < wy + 0.35 * h)
    return bool(x0 - 0.1 * (x1 - x0) <= hips[0] <= x1 + 0.1 * (x1 - x0) and hips[1] < p[:, 1].min() + 0.5 * h)


class RTMPoseRider:
    names = RIDER_KP

    def __init__(self, mode: str = "balanced", backend: str = "onnxruntime", device: str = "cpu", min_conf: float = 0.3,
                 model: str = "wholebody", pose: str | None = None, pose_input_size: tuple | None = None,
                 track: bool = True, start_frames: int = 25, recheck_s: float = 5.0, lost_full_s: float = 2.0):
        try:
            from rtmlib import Body, Wholebody
        except ImportError as e:  # pragma: no cover
            raise ImportError("Falta rtmlib: pip install rtmlib tqdm") from e
        if model not in MODELS:
            raise ValueError(f"Modelo de jinete desconocido: {model} (wholebody | body)")
        kw = {"mode": mode, "backend": backend, "device": device}
        if pose:
            kw["pose"] = pose
            if pose_input_size:
                kw["pose_input_size"] = tuple(pose_input_size)
        self.model = (Wholebody(to_openpose=False, **kw) if model == "wholebody" else Body(**kw))
        self.src_names, self.mapping = MODELS[model]
        self.kind, self.pose = model, pose
        self.min_conf = min_conf
        self.track, self.start_frames, self.recheck_s, self.lost_full_s = track, start_frames, recheck_s, lost_full_s
        self.stats: dict = {}

    def cache_token(self) -> str:
        return f"{self.kind}:{self.pose or ''}:track={int(self.track)}:{self.start_frames}:{self.recheck_s}:{self.lost_full_s}"

    # ------------------------------------------------------------------ inferencia
    def _detect_people(self, img) -> list[list[float]]:
        boxes = self.model.det_model(img)
        return [list(map(float, b[:4])) for b in np.asarray(boxes).reshape(-1, 4)] if len(boxes) else []

    def _pose(self, img, boxes) -> tuple[np.ndarray, np.ndarray]:
        kps, scores = self.model.pose_model(img, bboxes=boxes)
        return np.asarray(kps, float).reshape(len(boxes), -1, 2), np.asarray(scores, float).reshape(len(boxes), -1)

    def _full(self, img):
        boxes = self._detect_people(img)
        if not boxes:
            return np.zeros((0, len(self.src_names), 2)), np.zeros((0, len(self.src_names)))
        return self._pose(img, boxes)

    def _to_roca(self, kp, sc):
        return apply_mapping(self.src_names, kp, sc, self.mapping, RIDER_KP)

    def detect_frame(self, frame: np.ndarray, horse_kp=None, horse_conf=None) -> tuple[np.ndarray, np.ndarray]:
        kps, scores = self.model(frame)
        kps, scores = np.asarray(kps, float), np.asarray(scores, float)
        empty = np.full((len(RIDER_KP), 2), np.nan), np.zeros(len(RIDER_KP))
        if kps.ndim != 3 or len(kps) == 0:
            return empty
        i = select_rider(kps, scores, horse_kp, horse_conf, self.min_conf)
        if i is None:
            return empty
        return apply_mapping(self.src_names, kps[i], scores[i], self.mapping, RIDER_KP)

    def detect_video(self, path: str, frames: list[int], context: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
        """context opcional: {"horse_kp": (F,26,2), "horse_conf": (F,26)} alineado con `frames`.

        Con caballo y track=True (por defecto):
          1. Inicio: búsqueda completa de personas en los primeros `start_frames` frames con el caballo a la vista.
             Si hay alguien montado en >= 30 % de ellos -> seguimiento; si no, sesión sin jinete en esta cámara:
             no se procesa nada más salvo una comprobación cada `recheck_s` segundos (por si aparece).
          2. Seguimiento: la caja sale de los puntos del jinete en el frame anterior (desplazada con la cruz)
             o, si no, de la zona del caballo. El detector de personas sólo se usa si ninguna de las dos da un
             jinete creíble sobre el caballo.
          3. Si aun así no hay nadie montado: se guarda la persona más cercana a donde estaba el jinete (si la hay,
             durante `lost_full_s` s) para que la reconstrucción 3D pueda ver una caída.
        Sin contexto de caballo o con track=False: búsqueda completa en cada frame (comportamiento clásico).
        """
        import cv2

        K = len(RIDER_KP)
        kp = np.full((len(frames), K, 2), np.nan)
        conf = np.zeros((len(frames), K))
        if not frames:
            return kp, conf
        hk = (context or {}).get("horse_kp")
        hc = (context or {}).get("horse_conf")
        tracking = self.track and hk is not None and hc is not None
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise FileNotFoundError(f"No se puede abrir el vídeo: {path}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        st = {"full": 0, "tracked": 0, "horse_box": 0, "off_horse": 0, "skipped": 0, "mode": "full" if not tracking else "start"}
        want = {int(f): k for k, f in enumerate(frames)}
        f, last = min(want), max(want)
        if f > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        state = "start" if tracking else "full"
        seen = hits = 0
        last_check = -10 ** 9
        prev = None          # (frame, kp_src, sc_src, withers) del último jinete válido
        try:
            while f <= last:
                k = want.get(f)
                if k is None:
                    if not cap.grab():
                        break
                    f += 1
                    continue
                h_k = None if hk is None else hk[k]
                h_c = None if hc is None else hc[k]
                hv = horse_visible(h_k, h_c, self.min_conf) if tracking else True
                need = state in ("full", "track") or (state == "start" and hv) or \
                    (state == "absent" and hv and f - last_check >= self.recheck_s * fps)
                if not need:
                    st["skipped"] += 1
                    if not cap.grab():
                        break
                    f += 1
                    continue
                ok, img = cap.read()
                if not ok:
                    break
                H, W = img.shape[:2]
                res = None
                if state == "full":
                    res = self._classic(img, h_k, h_c)
                    st["full"] += 1
                elif state in ("start", "absent"):
                    last_check = f
                    res = self._find_mounted(img, h_k, h_c)
                    st["full"] += 1
                    if state == "start":
                        seen += 1
                        hits += res is not None
                        if seen >= self.start_frames:
                            state = "track" if hits >= max(2, 0.3 * seen) else "absent"
                            st["mode"] = "seguimiento" if state == "track" else "sin jinete"
                    elif res is not None:
                        state = "track"
                        st["mode"] = "seguimiento (jinete apareció tras el inicio)"
                else:  # track
                    res = self._track(img, h_k, h_c, prev, f, fps, W, H, st)
                if res is not None:
                    kp_s, sc_s, mounted = res
                    kp[k], conf[k] = self._to_roca(kp_s, sc_s)
                    if mounted:
                        w = h_k[hidx("withers")] if h_k is not None else None
                        prev = (f, kp_s, sc_s, None if w is None or not np.isfinite(w).all() else w.copy())
                f += 1
        finally:
            cap.release()
        self.stats = st
        if tracking:
            print(f"    jinete [{st['mode']}]: {st['tracked']} frames seguidos, {st['horse_box']} por zona del caballo, "
                  f"{st['full']} con búsqueda completa, {st['off_horse']} fuera del caballo, {st['skipped']} sin procesar")
        return kp, conf

    def _classic(self, img, h_k, h_c):
        kps, sc = self._full(img)
        if len(kps) == 0:
            return None
        i = select_rider(kps, sc, h_k, h_c, self.min_conf)
        return None if i is None else (kps[i], sc[i], True)

    def _find_mounted(self, img, h_k, h_c):
        kps, sc = self._full(img)
        best, best_s = None, -1.0
        for i in range(len(kps)):
            if body_ok(sc[i], self.min_conf) and on_horse(kps[i], sc[i], h_k, h_c, self.min_conf):
                s = float(sc[i, :17].mean())
                if s > best_s:
                    best, best_s = i, s
        return None if best is None else (kps[best], sc[best], True)

    def _track(self, img, h_k, h_c, prev, f, fps, W, H, st):
        hv = horse_visible(h_k, h_c, self.min_conf)
        boxes = []
        if prev is not None and f - prev[0] <= max(2, int(0.5 * fps)):
            shift = (0.0, 0.0)
            w = h_k[hidx("withers")] if h_k is not None else None
            if prev[3] is not None and w is not None and np.isfinite(w).all() and h_c[hidx("withers")] >= self.min_conf:
                shift = tuple(w - prev[3])
            b = box_from_keypoints(prev[1], prev[2], W, H, self.min_conf, shift=shift)
            if b:
                boxes.append(("tracked", b))
        if hv:
            b = rider_box_from_horse(h_k, h_c, W, H, self.min_conf)
            if b:
                boxes.append(("horse_box", b))
        for name, b in boxes:
            kps, sc = self._pose(img, [b])
            if body_ok(sc[0], self.min_conf) and (not hv or on_horse(kps[0], sc[0], h_k, h_c, self.min_conf)):
                st[name] += 1
                return kps[0], sc[0], True
        # nadie montado en las zonas esperadas: búsqueda completa
        st["full"] += 1
        kps, sc = self._full(img)
        cand = [i for i in range(len(kps)) if body_ok(sc[i], self.min_conf)]
        mounted = [i for i in cand if on_horse(kps[i], sc[i], h_k, h_c, self.min_conf)]
        if mounted:
            i = max(mounted, key=lambda i: sc[i, :17].mean())
            return kps[i], sc[i], True
        # posible caída: la persona más cercana a donde estaba el jinete, sólo poco después de perderlo
        if cand and prev is not None and f - prev[0] <= self.lost_full_s * fps:
            last_hips = prev[1][[11, 12]].mean(axis=0)
            d = [np.linalg.norm(kps[i][[11, 12]].mean(axis=0) - last_hips) for i in cand]
            i = cand[int(np.argmin(d))]
            ref = _horse_height(h_k, h_c, self.min_conf) if hv else H / 4
            if min(d) < 1.5 * min(ref, H / 2):
                st["off_horse"] += 1
                return kps[i], sc[i], False
        return None
