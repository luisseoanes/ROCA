"""Inferencia de un modelo de pose top-down exportado a ONNX (caballo; sirve para cualquier esqueleto).

Una sola implementación para el modo en vivo (`roca.live.detect.OnnxHorse`), la evaluación del modelo
(`roca.entrenamiento.evaluar`) y la instalación en el Mac (`scripts/instalar_modelo.py`): así lo que se mide es
exactamente lo que corre en la pista.

**Igual que DeepLabCut, número a número.** El recorte y la decodificación reproducen los de DeepLabCut 3
(`pose_estimation_pytorch/data/image.py::top_down_crop` y `models/predictors/single_predictor.py`), porque el
modelo se entrenó con ellos:
  * recorte con contexto: la caja se agranda hasta la proporción de la entrada, se rellena con negro lo que cae
    fuera de la imagen y se redimensiona con interpolación bilineal; vuelta a la imagen con `x·escala + desplazamiento`;
  * mapas de calor: argmax, `x = idx·stride + stride/2 + locref` (el `locref` ya va multiplicado por su σ dentro
    del ONNX). El ajuste fino con `locref` da décimas de píxel del recorte; sin él (modelos antiguos de una sola
    salida) el error mínimo sería de medio stride, ~2 px del recorte y ~5 px de la imagen en 1080p;
  * SimCC (RTMPose): softmax y argmax de cada eje entre `split_ratio`; la confianza es el menor de los dos
    máximos.

**Formato** (lo escribe `roca.entrenamiento.exportar`): `modelo.onnx` con entrada `imagen` (1, 3, H, W) RGB
normalizada, y `modelo.json` al lado:

    {"bodyparts": [...], "tipo": "heatmap" | "simcc", "input_size": [W, H], "stride": 4.0,
     "normalizacion": {"mean": [...], "std": [...]}, "simcc_split_ratio": 2.0, "mapping": {...}?,
     "licencia": {"estado": "solo_prototipo" | "revisar" | "comercial", "motivos": [...]}, ...}

Salidas: `heatmap` (1, J, h, w) en [0, 1] tras la sigmoide si el modelo la usa, y `locref` (1, 2J, h, w) en
píxeles de la entrada; o `simcc_x` (1, J, W·r) y `simcc_y` (1, J, H·r), logits ya escalados por σ·β (el softmax
se hace aquí, como en DeepLabCut).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

MEAN_IMAGENET = (0.485, 0.456, 0.406)
STD_IMAGENET = (0.229, 0.224, 0.225)


def ort_session(path: str, provider: str = "coreml", threads: int = 0):
    """Sesión de onnxruntime con el proveedor y los hilos pedidos.

    CoreML en formato MLProgram con todas las unidades: es el que da los mismos puntos que la CPU (el formato
    NeuralNetwork, en fp16, se desvía hasta 35-45 px en algunos modelos y no admite el YOLOX de rtmlib).
    `threads` = intra_op_num_threads (0 = lo que decida onnxruntime); solo importa en CPU. `provider="cuda"` para
    evaluar en el PC de entrenamiento (con onnxruntime-gpu); si no está, cae a CPU.
    """
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if threads:
        so.intra_op_num_threads = int(threads)
    if provider == "coreml":
        providers = [("CoreMLExecutionProvider", {"ModelFormat": "MLProgram", "MLComputeUnits": "ALL"}),
                     "CPUExecutionProvider"]
    elif provider == "cuda":
        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
                     if p in ort.get_available_providers()]
    elif provider == "cpu":
        providers = ["CPUExecutionProvider"]
    else:
        raise ValueError(f"proveedor desconocido: {provider}")
    return ort.InferenceSession(str(path), sess_options=so, providers=providers)


def recorte_top_down(img: np.ndarray, caja_xywh, salida_wh: tuple[int, int], margen: float = 0.0):
    """Recorte de DeepLabCut con contexto. -> (recorte (H,W,C), (desp_x, desp_y), (esc_x, esc_y)).

    Un punto del recorte (x, y) vuelve a la imagen como (x·esc_x + desp_x, y·esc_y + desp_y).
    """
    import cv2

    ih, iw = img.shape[:2]
    out_w, out_h = int(salida_wh[0]), int(salida_wh[1])
    x, y, w, h = map(float, caja_xywh)
    cx, cy = x + w / 2, y + h / 2
    w, h = w + 2 * margen, h + 2 * margen
    if w / h > out_w / out_h:
        h = w / (out_w / out_h)
    elif w / h < out_w / out_h:
        w = h * (out_w / out_h)
    x1, y1 = int(round(cx - w / 2)), int(round(cy - h / 2))
    x2, y2 = int(round(cx + w / 2)), int(round(cy + h / 2))
    pl = max(0, -x1)
    pt = max(0, -y1)
    pr = max(0, x2 - iw)
    pb = max(0, y2 - ih)
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(iw, x2), min(ih, y2)
    w, h = x2 - x1, y2 - y1
    if w <= 0 or h <= 0:
        return np.zeros((out_h, out_w) + img.shape[2:], img.dtype), (0.0, 0.0), (1.0, 1.0)
    lienzo = np.zeros((h + pt + pb, w + pl + pr) + img.shape[2:], img.dtype)
    lienzo[pt:pt + h, pl:pl + w] = img[y1:y2, x1:x2]
    rec = cv2.resize(lienzo, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    return rec, (float(x1 - pl), float(y1 - pt)), ((w + pl + pr) / out_w, (h + pt + pb) / out_h)


def caja_de_puntos(kp: np.ndarray, margen_px: float = 20.0, ancho: int | None = None, alto: int | None = None):
    """Caja (x, y, w, h) que envuelve los puntos etiquetados más un margen, como la que DeepLabCut usa al entrenar
    (`bbox_margin`). None si hay menos de 2 puntos."""
    ok = np.isfinite(kp[:, 0])
    if ok.sum() < 2:
        return None
    x0, y0 = kp[ok].min(0) - margen_px
    x1, y1 = kp[ok].max(0) + margen_px
    if ancho is not None:
        x0, x1 = max(0.0, x0), min(float(ancho), x1)
    if alto is not None:
        y0, y1 = max(0.0, y0), min(float(alto), y1)
    return float(x0), float(y0), float(x1 - x0), float(y1 - y0)


def decodificar_heatmap(hm: np.ndarray, locref: np.ndarray | None, stride: float) -> np.ndarray:
    """(J,h,w) [+ (2J,h,w)] -> (J,3) en píxeles de la entrada: x, y, confianza (recortada a [0,1])."""
    J, hh, hw = hm.shape
    idx = hm.reshape(J, -1).argmax(1)
    py, px = idx // hw, idx % hw
    conf = hm[np.arange(J), py, px]
    x = px * stride + 0.5 * stride
    y = py * stride + 0.5 * stride
    if locref is not None:
        lr = locref.reshape(J, 2, hh, hw)
        x = x + lr[np.arange(J), 0, py, px]
        y = y + lr[np.arange(J), 1, py, px]
    return np.stack([x, y, np.clip(conf, 0.0, 1.0)], 1).astype(np.float64)


def decodificar_simcc(sx: np.ndarray, sy: np.ndarray, split_ratio: float, softmax: bool = True) -> np.ndarray:
    """(J,Wr) y (J,Hr) logits ya escalados por σ·β -> (J,3) en píxeles de la entrada. Igual que
    `get_simcc_maximum` de DeepLabCut: softmax por eje, argmax, confianza = el menor de los dos máximos."""
    sx, sy = np.asarray(sx, np.float32), np.asarray(sy, np.float32)
    if softmax:
        ex, ey = np.exp(sx - sx.max(1, keepdims=True)), np.exp(sy - sy.max(1, keepdims=True))
        sx, sy = ex / ex.sum(1, keepdims=True), ey / ey.sum(1, keepdims=True)
    ix, iy = sx.argmax(1), sy.argmax(1)
    J = sx.shape[0]
    conf = np.minimum(sx[np.arange(J), ix], sy[np.arange(J), iy])
    return np.stack([ix / split_ratio, iy / split_ratio, np.clip(conf, 0.0, 1.0)], 1).astype(np.float64)


class ModeloPoseOnnx:
    """Modelo top-down en ONNX con su `.json`. `predecir(imagen_rgb, caja)` -> (J, 3) en píxeles de la imagen."""

    def __init__(self, path: str | Path, provider: str = "cpu", threads: int = 0):
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"No existe el modelo: {path}")
        meta_p = path.with_suffix(".json")
        self.meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
        self.path = path
        self.session = ort_session(str(path), provider, threads)
        self.provider = provider
        ins = self.session.get_inputs()[0]
        self.entrada = ins.name
        shp = ins.shape
        tam = self.meta.get("input_size")
        if tam:
            self.in_w, self.in_h = int(tam[0]), int(tam[1])
        elif isinstance(shp[2], int) and isinstance(shp[3], int):
            self.in_h, self.in_w = int(shp[2]), int(shp[3])
        else:
            self.in_w = self.in_h = 256
        self.salidas = [o.name for o in self.session.get_outputs()]
        self.tipo = self.meta.get("tipo") or ("simcc" if "simcc_x" in self.salidas else "heatmap")
        norm = self.meta.get("normalizacion") or {}
        self.mean = np.asarray(norm.get("mean", self.meta.get("mean", MEAN_IMAGENET)), np.float32)
        self.std = np.asarray(norm.get("std", self.meta.get("std", STD_IMAGENET)), np.float32)
        self.stride = float(self.meta.get("stride", 0) or 0)   # 0: se deduce del tamaño del mapa
        self.split = float(self.meta.get("simcc_split_ratio", 2.0))
        self.nombres = list(self.meta.get("bodyparts", []))

    @staticmethod
    def leer_meta(path: str | Path) -> dict:
        """El `.json` del modelo sin cargarlo (para informar antes de arrancar)."""
        p = Path(path).with_suffix(".json")
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

    @property
    def licencia(self) -> dict:
        return self.meta.get("licencia") or {"estado": "revisar", "motivos": ["el modelo no declara su licencia"]}

    def tensor(self, recorte_rgb: np.ndarray) -> np.ndarray:
        x = (recorte_rgb.astype(np.float32) / 255.0 - self.mean) / self.std
        return np.ascontiguousarray(x.transpose(2, 0, 1)[None])

    def inferir(self, recorte_rgb: np.ndarray) -> np.ndarray:
        """Recorte ya del tamaño de la entrada -> (J, 3) en píxeles del recorte."""
        outs = dict(zip(self.salidas, self.session.run(None, {self.entrada: self.tensor(recorte_rgb)})))
        if self.tipo == "simcc":
            return decodificar_simcc(outs["simcc_x"][0], outs["simcc_y"][0], self.split,
                                     bool(self.meta.get("simcc_softmax", True)))
        hm = outs.get("heatmap", next(iter(outs.values())))[0]
        locref = outs["locref"][0] if "locref" in outs else None
        stride = self.stride or self.in_w / hm.shape[-1]
        return decodificar_heatmap(hm, locref, stride)

    def predecir(self, imagen_rgb: np.ndarray, caja_xywh, margen: float = 0.0) -> np.ndarray:
        rec, (dx, dy), (sx, sy) = recorte_top_down(imagen_rgb, caja_xywh, (self.in_w, self.in_h), margen)
        r = self.inferir(rec)
        r[:, 0] = r[:, 0] * sx + dx
        r[:, 1] = r[:, 1] * sy + dy
        return r
