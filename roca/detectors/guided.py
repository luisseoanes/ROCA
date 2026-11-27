"""Caballo y jinete juntos, con el caballo buscado debajo de cada persona ("rider_guided").

Por qué: el detector de cajas de SuperAnimal falla con el caballo lejos, de frente, de espaldas o a contraluz
(en la pista del 12-11-2026 no encontraba nada en ~65 % de los frames). El jinete, en cambio, se detecta casi
siempre, y el caballo está debajo de él. Así que, en cada frame:

  1. Personas: RTMW/RTMPose. Si en el frame anterior había un jinete, primero sólo en su caja (seguimiento);
     búsqueda completa de personas cuando no se le encuentra.
  2. Para cada persona creíble (como mucho `max_people`), un recorte cuadrado de ~3,2 alturas de persona,
     con ella arriba, ampliado a `crop_px` píxeles.
  3. SuperAnimal-Quadruped sobre el recorte: detector de cajas MobileNet (6 veces más rápido que el ResNet50
     y encuentra más caballos en estos recortes) y, si no da caja, la caja deducida de la persona más un ajuste
     con los propios puntos detectados.
  4. Jinete = la persona con un caballo debajo (`on_horse`). Una persona a pie no tiene caballo en su recorte
     y se descarta sola. Si nadie está montado, se conserva el caballo y, durante `lost_full_s`, la persona más
     cercana a donde estaba el jinete (para que la reconstrucción 3D pueda ver una caída, como en rider.py).

Configuración en session.json:
    "detectors": {"horse": {"type": "rider_guided", "detector_name": "fasterrcnn_mobilenet_v3_large_fpn"},
                  "rider": {"type": "rtmpose", "model": "wholebody"}}

Sin jinete ni caballo a la vista (y sin un jinete perdido hace poco), la búsqueda completa se hace sólo cada
`idle_s` segundos: en la pista del 12-11-2026 más de la mitad de los frames de cada cámara no tenían caballo y la
búsqueda en cada uno triplicaba el tiempo.

Limitación: un caballo sin nadie encima (a la mano, suelto) no se detecta con este modo.
"""
from __future__ import annotations

import numpy as np

from ..core.skeleton import HORSE_KP, RIDER_KP
from .base import apply_mapping
from .horse import SA_TO_ROCA
from .rider import body_ok, box_from_keypoints, on_horse

GOOD_POINTS = 10   # puntos del caballo con confianza >= 0,4 para darlo por detectado en un recorte


def crop_square(kp: np.ndarray, conf: np.ndarray, width: int, height: int, min_conf: float = 0.3,
                scale: float = 3.2, min_px: int = 160) -> tuple[int, int, int] | None:
    """Recorte cuadrado (x0, y0, lado) para buscar el caballo de una persona: lado = `scale` alturas de la
    persona, centrado en ella en horizontal y con su cabeza a 1/4 de su altura del borde superior.
    Se desplaza (sin recortar) para no salirse de la imagen."""
    body = slice(0, 17)
    ok = (conf[body] >= min_conf) & np.isfinite(kp[body, 0])
    if ok.sum() < 6:
        return None
    p = kp[body][ok]
    x0, y0 = p.min(0)
    x1, y1 = p.max(0)
    h = max(float(y1 - y0), 40.0)
    s = int(min(max(scale * h, min_px), width, height))
    cx = (x0 + x1) / 2
    X0 = int(np.clip(cx - s / 2, 0, width - s))
    Y0 = int(np.clip(y0 - 0.25 * h, 0, height - s))
    return X0, Y0, s


def _hips(kp):
    return kp[[11, 12]].mean(axis=0)


class SuperAnimalCrops:
    """SuperAnimal-Quadruped sobre recortes en memoria (los modelos se cargan una vez)."""

    def __init__(self, model_name: str = "hrnet_w32", detector_name: str = "fasterrcnn_mobilenet_v3_large_fpn",
                 device: str = "cpu", bbox_threshold: float = 0.1):
        from deeplabcut.pose_estimation_pytorch import modelzoo
        from deeplabcut.pose_estimation_pytorch.apis.utils import get_detector_inference_runner, get_pose_inference_runner

        cfg = modelzoo.load_super_animal_config(super_animal="superanimal_quadruped", model_name=model_name,
                                                detector_name=detector_name, max_individuals=1, device=device)
        cfg["metadata"]["individuals"] = ["animal0"]
        cfg["detector"]["model"]["box_score_thresh"] = bbox_threshold
        snap = lambda name: modelzoo.get_super_animal_snapshot_path(dataset="superanimal_quadruped", model_name=name)  # noqa: E731
        self.pose = get_pose_inference_runner(model_config=cfg, snapshot_path=snap(model_name), device=device, max_individuals=1)
        self.det = get_detector_inference_runner(model_config=cfg, snapshot_path=snap(detector_name), device=device,
                                                 max_individuals=1)
        self.names = list(cfg["metadata"]["bodyparts"])
        self.token = f"{model_name}:{detector_name}:{bbox_threshold}"

    @staticmethod
    def _box(x, y, w, h):
        return {"bboxes": np.array([[x, y, w, h]], np.float32), "bbox_scores": np.array([1.0], np.float32)}

    def _run(self, imgs, boxes):
        out = self.pose.inference(list(zip(imgs, boxes)))
        res = []
        for o in out:
            b = o.get("bodyparts")
            res.append(np.asarray(b)[0] if b is not None and len(b) else None)
        return res

    def __call__(self, crops_rgb: list[np.ndarray], fallback_boxes: list[tuple]) -> list[np.ndarray | None]:
        """Recortes RGB -> por recorte (J, 3) [x, y, confianza] en coordenadas del recorte, o None."""
        if not crops_rgb:
            return []
        dets = self.det.inference(images=crops_rgb)
        boxes, used_fb = [], []
        for d, fb in zip(dets, fallback_boxes):
            has = d is not None and len(d.get("bboxes", [])) > 0
            boxes.append(d if has else self._box(*fb))
            used_fb.append(not has)
        res = self._run(crops_rgb, boxes)
        # sin caja del detector: segunda pasada con la caja ajustada a los puntos de la primera
        redo = [i for i, (r, fb) in enumerate(zip(res, used_fb)) if fb and r is not None and (r[:, 2] > 0.3).sum() >= 6]
        if redo:
            tight = []
            for i in redo:
                q = res[i][res[i][:, 2] > 0.3, :2]
                (x0, y0), (x1, y1) = q.min(0), q.max(0)
                w, h, m = x1 - x0, y1 - y0, 0.12
                tight.append(self._box(x0 - m * w, y0 - m * h, w * (1 + 2 * m), h * (1 + 2 * m)))
            for i, r in zip(redo, self._run([crops_rgb[i] for i in redo], tight)):
                res[i] = r
        return res


class RiderGuidedDetector:
    """Detector conjunto: devuelve caballo y jinete. Ver la documentación del módulo."""

    def __init__(self, rider, horse_crops, min_conf: float = 0.3, max_people: int = 3, crop_px: int = 640,
                 lost_full_s: float = 2.0, track_s: float = 0.5, idle_s: float = 0.15):
        self.rider, self.horse = rider, horse_crops
        self.idle_s = idle_s
        self.min_conf, self.max_people, self.crop_px = min_conf, max_people, crop_px
        self.lost_full_s, self.track_s = lost_full_s, track_s
        self.stats: dict = {}

    def cache_token(self) -> str:
        rt = self.rider.cache_token() if hasattr(self.rider, "cache_token") else ""
        return f"guided:{getattr(self.horse, 'token', '')}:{rt}:{self.max_people}:{self.crop_px}:{self.idle_s}"

    # ------------------------------------------------------------------ un frame
    def _horse_for(self, img, people: list[tuple[np.ndarray, np.ndarray]]):
        """Para cada persona, el caballo de su recorte en coordenadas de la imagen y mapeado a ROCA."""
        import cv2

        H, W = img.shape[:2]
        crops, geo = [], []
        for kp, sc in people:
            g = crop_square(kp, sc, W, H, self.min_conf)
            if g is None:
                geo.append(None)
                continue
            x0, y0, s = g
            crop = cv2.cvtColor(img[y0:y0 + s, x0:x0 + s], cv2.COLOR_BGR2RGB)
            crops.append(cv2.resize(crop, (self.crop_px, self.crop_px), interpolation=cv2.INTER_CUBIC))
            geo.append(g)
        # caja de respaldo: el caballo bajo la persona (de los hombros al borde inferior del recorte)
        fb = [(0, 0.15 * self.crop_px, self.crop_px, 0.85 * self.crop_px)] * len(crops)
        raw = iter(self.horse(crops, fb))
        out = []
        for g in geo:
            if g is None:
                out.append(None)
                continue
            r = next(raw)
            if r is None:
                out.append(None)
                continue
            x0, y0, s = g
            k = r[:, :2] * (s / self.crop_px) + [x0, y0]
            hk, hc = apply_mapping(self.horse.names, k, r[:, 2], SA_TO_ROCA, HORSE_KP)
            out.append((hk, hc, int((r[:, 2] >= 0.4).sum())))
        return out

    def _people(self, img, prev, f, fps):
        """Personas candidatas (kp y conf en el esqueleto del detector), las más prometedoras primero."""
        H, W = img.shape[:2]
        if prev is not None and f - prev[0] <= max(2, int(self.track_s * fps)):
            b = box_from_keypoints(prev[1], prev[2], W, H, self.min_conf)
            if b:
                kps, sc = self.rider._pose(img, [b])
                if body_ok(sc[0], self.min_conf):
                    return [(kps[0], sc[0])], "tracked"
        kps, sc = self.rider._full(img)
        cand = [i for i in range(len(kps)) if body_ok(sc[i], self.min_conf)]
        if prev is not None:
            ref = _hips(prev[1])
            cand.sort(key=lambda i: np.linalg.norm(_hips(kps[i]) - ref))
        else:
            cand.sort(key=lambda i: -float(sc[i, :17].mean()))
        return [(kps[i], sc[i]) for i in cand[: self.max_people]], "full"

    # ------------------------------------------------------------------ vídeo
    def detect_video(self, path: str, frames: list[int], context: dict | None = None):
        """-> (horse_kp (F,26,2), horse_conf (F,26), rider_kp (F,18,2), rider_conf (F,18))."""
        import cv2

        F = len(frames)
        hk = np.full((F, len(HORSE_KP), 2), np.nan)
        hc = np.zeros((F, len(HORSE_KP)))
        rk = np.full((F, len(RIDER_KP), 2), np.nan)
        rc = np.zeros((F, len(RIDER_KP)))
        st = {"montado": 0, "seguido": 0, "busqueda": 0, "solo_caballo": 0, "fuera_caballo": 0, "nada": 0, "omitido": 0}
        if not F:
            return hk, hc, rk, rc
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise FileNotFoundError(f"No se puede abrir el vídeo: {path}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        want = {int(f): k for k, f in enumerate(frames)}
        f, last = min(want), max(want)
        if f > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        prev = None   # (frame, kp_src, sc_src) del último jinete montado
        idle_until = -1   # sin nadie a quien seguir: búsqueda completa sólo 1 de cada idle_s segundos
        idle_step = max(1, int(round(self.idle_s * fps)))
        try:
            while f <= last:
                k = want.get(f)
                if k is None or f < idle_until:
                    if k is not None:
                        st["omitido"] += 1
                    if not cap.grab():
                        break
                    f += 1
                    continue
                ok, img = cap.read()
                if not ok:
                    break
                people, how = self._people(img, prev, f, fps)
                horses = self._horse_for(img, people) if people else []
                mounted = [(i, h) for i, h in enumerate(horses)
                           if h is not None and h[2] >= GOOD_POINTS and on_horse(people[i][0], people[i][1], h[0], h[1], self.min_conf)]
                if not mounted and how == "tracked":
                    # la caja de seguimiento no dio un jinete montado: búsqueda completa en este frame
                    people, how = self._people(img, None, f, fps)
                    horses = self._horse_for(img, people) if people else []
                    mounted = [(i, h) for i, h in enumerate(horses)
                               if h is not None and h[2] >= GOOD_POINTS and on_horse(people[i][0], people[i][1], h[0], h[1], self.min_conf)]
                if mounted:
                    i, h = max(mounted, key=lambda m: m[1][2])
                    hk[k], hc[k] = h[0], h[1]
                    rk[k], rc[k] = self.rider._to_roca(*people[i])
                    prev = (f, people[i][0], people[i][1])
                    st["montado"] += 1
                    st["seguido" if how == "tracked" else "busqueda"] += 1
                else:
                    good = [h for h in horses if h is not None and h[2] >= GOOD_POINTS]
                    if good:
                        h = max(good, key=lambda h: h[2])
                        hk[k], hc[k] = h[0], h[1]
                        st["solo_caballo"] += 1
                    # posible caída: la persona más cercana a donde estaba el jinete, poco después de perderlo
                    if people and prev is not None and f - prev[0] <= self.lost_full_s * fps:
                        ref = _hips(prev[1])
                        d = [np.linalg.norm(_hips(p[0]) - ref) for p in people]
                        j = int(np.argmin(d))
                        if d[j] < 0.25 * img.shape[0]:
                            rk[k], rc[k] = self.rider._to_roca(*people[j])
                            st["fuera_caballo"] += 1
                    if not good:
                        st["nada"] += 1
                        if prev is None or f - prev[0] > self.lost_full_s * fps:
                            idle_until = f + idle_step
                f += 1
        finally:
            cap.release()
        self.stats = st
        print(f"    guiado: {st['montado']} frames con jinete montado ({st['seguido']} por seguimiento, {st['busqueda']} "
              f"con búsqueda), {st['solo_caballo']} sólo caballo, {st['fuera_caballo']} jinete fuera del caballo, "
              f"{st['nada']} sin caballo, {st['omitido']} omitidos sin nadie a la vista")
        return hk, hc, rk, rc

