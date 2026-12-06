"""Exporta un modelo de pose de DeepLabCut 3 (PyTorch) a ONNX, en el formato de `roca.detectors.onnx_pose`.

Qué va dentro del grafo y qué fuera, y por qué:
  * dentro: la red, la sigmoide del mapa de calor si el modelo la usa, el `locref` multiplicado por su σ y, en
    RTMPose, la escala y el softmax de SimCC. Lo que queda fuera es un argmax y una suma, idénticos en numpy y en
    torch: así la decodificación no puede divergir entre el PC y el Mac;
  * fuera: el recorte (depende de la caja, que en vivo sale del seguimiento) y la vuelta a la imagen.

Entrada fija (1, 3, H, W) y opset 17: CoreML (MLProgram) solo acelera formas estáticas, y el vivo procesa un caballo
por cámara y fotograma.

**Comprobación al exportar**: la misma entrada por PyTorch + el predictor de DeepLabCut y por onnxruntime +
`onnx_pose`; la diferencia máxima de los puntos (en píxeles de la entrada) va al `.json`. Si supera
`tolerancia_px`, la exportación falla: un ONNX que no reproduce al modelo no se entrega.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
from pathlib import Path

import numpy as np

from ..detectors.onnx_pose import MEAN_IMAGENET, STD_IMAGENET, ModeloPoseOnnx
from .linaje import REVISAR, SOLO_PROTOTIPO

OPSET = 17


def sha256(path: str | Path, bloque: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(bloque), b""):
            h.update(b)
    return h.hexdigest()


# ----------------------------------------------------------------------------- localizar el modelo

def carpeta_entrenamiento(config_proyecto: str | Path, shuffle: int = 1) -> Path:
    """Carpeta `dlc-models-pytorch/iteration-N/<...>shuffle<s>/train` de la última iteración."""
    raiz = Path(config_proyecto).parent / "dlc-models-pytorch"
    cands = sorted(raiz.glob(f"iteration-*/*shuffle{shuffle}/train/pytorch_config.yaml"),
                   key=lambda p: int(p.parts[-4].split("-")[1]))
    if not cands:
        raise FileNotFoundError(f"no hay modelo entrenado (shuffle {shuffle}) en {raiz}")
    return cands[-1].parent


def _epoca(p: Path) -> int:
    try:
        return int(p.stem.split("-")[-1])
    except ValueError:
        return -1


def elegir_snapshot(carpeta: Path, cual: str = "mejor", detector: bool = False) -> Path:
    """`mejor`: snapshot-best-* (el de mejor métrica de validación, que elige DeepLabCut durante el
    entrenamiento); si no hay, el último. `ultimo`: el de más épocas. O una ruta."""
    if cual not in ("mejor", "ultimo"):
        p = Path(cual)
        if not p.exists():
            raise FileNotFoundError(p)
        return p
    pref = "snapshot-detector-" if detector else "snapshot-"
    todos = [p for p in carpeta.glob(f"{pref}*.pt") if detector or not p.name.startswith("snapshot-detector-")]
    if not todos:
        raise FileNotFoundError(f"no hay {pref}*.pt en {carpeta}")
    mejores = [p for p in todos if "-best-" in p.name]
    if cual == "mejor" and mejores:
        return max(mejores, key=_epoca)
    return max(todos, key=_epoca)


# ----------------------------------------------------------------------------- envoltorio exportable

def _envoltorio(modelo, cfg_modelo: dict):
    """nn.Module con las salidas de onnx_pose. Lee el predictor de la configuración: nada supuesto."""
    import torch

    cab = cfg_modelo["heads"]["bodypart"]
    pred = cab.get("predictor", {})
    tipo_cab = cab["type"]

    if tipo_cab == "HeatmapHead":
        sigmoide = bool(pred.get("apply_sigmoid", False))
        con_locref = bool(pred.get("location_refinement", False))
        locref_std = float(pred.get("locref_std", 7.2801))

        class Envoltorio(torch.nn.Module):
            def __init__(self, m):
                super().__init__()
                self.m = m

            def forward(self, imagen):
                o = self.m(imagen)["bodypart"]
                hm = torch.sigmoid(o["heatmap"]) if sigmoide else o["heatmap"]
                if con_locref:
                    return hm, o["locref"] * locref_std
                return hm

        salidas = ["heatmap", "locref"] if con_locref else ["heatmap"]
        return Envoltorio(modelo), "heatmap", salidas, {}

    if tipo_cab == "RTMCCHead":
        sigma = pred.get("sigma", [5.66, 5.66])
        beta = float(pred.get("decode_beta", 150.0))
        softmax = bool(pred.get("apply_softmax", True))
        normalizar = bool(pred.get("normalize_outputs", False))
        if normalizar:
            raise NotImplementedError("SimCC con normalize_outputs=True no está soportado (DeepLabCut no lo usa)")

        class Envoltorio(torch.nn.Module):
            def __init__(self, m):
                super().__init__()
                self.m = m

            def forward(self, imagen):
                # Logits escalados; el softmax, en numpy (onnx_pose), como hace DeepLabCut en get_simcc_maximum.
                o = self.m(imagen)["bodypart"]
                return o["x"] * (float(sigma[0]) * beta), o["y"] * (float(sigma[1]) * beta)

        return Envoltorio(modelo), "simcc", ["simcc_x", "simcc_y"], {
            "simcc_split_ratio": float(pred.get("simcc_split_ratio", 2.0)), "simcc_softmax": softmax}

    raise NotImplementedError(f"cabeza {tipo_cab} sin exportador (solo HeatmapHead y RTMCCHead)")


def _normalizacion(cfg: dict) -> dict:
    inf = cfg.get("data", {}).get("inference", {}) or {}
    if inf.get("normalize_images", True):
        return {"mean": list(MEAN_IMAGENET), "std": list(STD_IMAGENET)}
    if inf.get("scale_to_unit_range"):
        return {"mean": [0.0, 0.0, 0.0], "std": [1.0, 1.0, 1.0]}
    raise NotImplementedError("modelo sin normalize_images ni scale_to_unit_range")


def _tam_entrada(cfg: dict, por_defecto=(256, 256)) -> tuple[int, int]:
    tdc = (cfg.get("data", {}).get("inference", {}) or {}).get("top_down_crop") or {}
    return int(tdc.get("width", por_defecto[0])), int(tdc.get("height", por_defecto[1]))


def _referencia_dlc(modelo, cfg_modelo: dict, x):
    """Puntos (J,3) en píxeles de la entrada con el predictor de DeepLabCut: la verdad contra la que se compara."""
    import torch

    with torch.no_grad():
        out = modelo(x)
        stride = modelo.get_stride("bodypart")
        poses = modelo.heads["bodypart"].predictor(stride, out["bodypart"])["poses"]
    return np.asarray(poses[0, 0].cpu().numpy(), np.float64)


def exportar_modelo(modelo, cfg: dict, nombres: list[str], salida: str | Path, meta_extra: dict | None = None,
                    tolerancia_px: float = 0.5, n_pruebas: int = 4, semilla: int = 0) -> dict:
    """Exporta un PoseModel ya cargado. -> metadatos (también escritos en `<salida>.json`)."""
    import torch

    salida = Path(salida)
    salida.parent.mkdir(parents=True, exist_ok=True)
    modelo = modelo.eval().cpu()
    env, tipo, nombres_salida, extra_tipo = _envoltorio(modelo, cfg["model"])
    # eval() en el envoltorio, no solo en el modelo: torch.onnx.export restaura al acabar el modo del módulo que
    # recibe, y un envoltorio recién creado está en train(): dejaría dropout y BatchNorm de entrenamiento activos.
    env.eval()
    w, h = _tam_entrada(cfg)
    x = torch.zeros(1, 3, h, w)
    with torch.no_grad():
        torch.onnx.export(env, x, str(salida), input_names=["imagen"], output_names=nombres_salida,
                          opset_version=OPSET, dynamo=False, do_constant_folding=True)
    env.eval()
    stride = float(modelo.get_stride("bodypart")) if tipo == "heatmap" else 0.0
    meta = {"formato": "roca-pose-onnx/1", "bodyparts": list(nombres), "tipo": tipo, "input_size": [w, h],
            "stride": stride, "normalizacion": _normalizacion(cfg), "colormode": cfg.get("data", {}).get("colormode", "RGB"),
            "opset": OPSET, **extra_tipo, **(meta_extra or {})}
    meta_p = salida.with_suffix(".json")
    meta_p.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")

    # Comprobación, en dos niveles:
    #  1. salidas crudas de la red, PyTorch frente a onnxruntime (error relativo): es lo que dice que el ONNX
    #     reproduce el modelo, para cualquier peso;
    #  2. puntos decodificados, predictor de DeepLabCut frente a onnx_pose. En mapas de calor siempre; en SimCC, que
    #     multiplica los logits por σ·β ≈ 850 antes del softmax, un modelo sin entrenar da distribuciones de un solo
    #     bin y casi-empates que cambian de ganador con diferencias de 1e-6: ahí solo se informa (la decodificación
    #     de SimCC se prueba contra DeepLabCut en tests/test_entrenamiento.py, con las mismas entradas).
    import onnxruntime as ort

    sess = ort.InferenceSession(str(salida), providers=["CPUExecutionProvider"])
    om = ModeloPoseOnnx(salida, provider="cpu")
    rng = np.random.default_rng(semilla)
    peor = peor_conf = peor_rel = 0.0
    for i in range(n_pruebas):
        if i % 2 == 0:
            rec = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        else:
            yy, xx = np.mgrid[0:h, 0:w]
            rec = (127 + 120 * np.sin(xx / (7 + i) + rng.uniform(0, 6)) * np.cos(yy / (9 + i)))[..., None]
            rec = np.repeat(rec, 3, axis=2).clip(0, 255).astype(np.uint8)
        tens = om.tensor(rec)
        with torch.no_grad():
            sal_t = env(torch.from_numpy(tens))
        sal_t = sal_t if isinstance(sal_t, tuple) else (sal_t,)
        for a_t, a_o in zip(sal_t, sess.run(None, {"imagen": tens})):
            a_t = a_t.numpy()
            peor_rel = max(peor_rel, float(np.abs(a_t - a_o).max() / max(1e-6, np.abs(a_t).max())))
        ref = _referencia_dlc(modelo, cfg["model"], torch.from_numpy(tens))
        got = om.inferir(rec)
        ok = ref[:, 2] > 0.05   # puntos sin respuesta: su argmax es arbitrario en los dos
        if ok.any():
            peor = max(peor, float(np.abs(ref[ok, :2] - got[ok, :2]).max()))
        peor_conf = max(peor_conf, float(np.abs(np.clip(ref[:, 2], 0, 1) - got[:, 2]).max()))
    meta["comprobacion"] = {"max_rel_salidas": float(f"{peor_rel:.3g}"), "max_px_entrada": round(peor, 4),
                            "max_dif_confianza": round(peor_conf, 5), "pruebas": n_pruebas,
                            "tolerancia_px": tolerancia_px, "puntos_comprobados": tipo == "heatmap"}
    meta["sha256"] = sha256(salida)
    meta_p.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    if peor_rel > 1e-4:
        raise AssertionError(f"las salidas del ONNX difieren de PyTorch en {peor_rel:.2e} (relativo; tolerancia 1e-4)")
    if tipo == "heatmap" and peor > tolerancia_px:
        raise AssertionError(f"el ONNX difiere de PyTorch en {peor:.3f} px de la entrada (tolerancia {tolerancia_px})")
    if tipo == "heatmap" and peor_conf > 1e-3:
        raise AssertionError(f"la confianza del ONNX difiere de PyTorch en {peor_conf:.4f}")
    return meta


# ----------------------------------------------------------------------------- entradas de alto nivel

def _linaje_proyecto(config_proyecto: Path, cfg: dict) -> dict:
    """Linaje del entrenamiento (roca_entrenamiento.json, lo escribe dlc.preparar). Si no está (proyecto hecho a
    mano), se deduce de los pesos de partida y queda en `revisar` como mínimo: no se sabe con qué datos se entrenó."""
    for p in (config_proyecto.parent / "roca_entrenamiento.json", config_proyecto.parent.parent / "roca_entrenamiento.json"):
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))["linaje"]
    wi = (cfg.get("train_settings") or {}).get("weight_init") or {}
    if str(wi.get("dataset") or "").startswith("superanimal"):
        return {"estado": SOLO_PROTOTIPO, "motivos": [f"pesos de partida {wi.get('dataset')} (no comerciales)",
                                                       "datos de entrenamiento sin declarar"], "componentes": []}
    return {"estado": REVISAR, "motivos": ["proyecto sin roca_entrenamiento.json: pesos y datos sin declarar"],
            "componentes": []}


def cargar_modelo_proyecto(config_proyecto: str | Path, shuffle: int = 1, snapshot: str = "mejor"):
    """-> (PoseModel en eval, cfg, nombres, ruta del snapshot)."""
    import torch
    from deeplabcut.pose_estimation_pytorch.config import read_config_as_dict
    from deeplabcut.pose_estimation_pytorch.models import PoseModel

    carpeta = carpeta_entrenamiento(config_proyecto, shuffle)
    cfg = read_config_as_dict(carpeta / "pytorch_config.yaml")
    snap = elegir_snapshot(carpeta, snapshot)
    modelo = PoseModel.build(cfg["model"], pretrained_backbone=False)
    estado = torch.load(snap, map_location="cpu", weights_only=False)
    modelo.load_state_dict(estado["model"])
    nombres = list(cfg["metadata"]["bodyparts"])
    return modelo.eval(), cfg, nombres, snap


def exportar_proyecto(config_proyecto: str | Path, salida: str | Path, shuffle: int = 1, snapshot: str = "mejor",
                      tolerancia_px: float = 0.5) -> dict:
    """Proyecto DeepLabCut entrenado -> ONNX + json con linaje, origen y huellas."""
    import deeplabcut
    import torch

    config_proyecto = Path(config_proyecto).resolve()
    modelo, cfg, nombres, snap = cargar_modelo_proyecto(config_proyecto, shuffle, snapshot)
    estado = torch.load(snap, map_location="cpu", weights_only=False)
    epoca = (estado.get("metadata") or {}).get("epoch")
    meta_extra = {
        "nombre": config_proyecto.parent.name,
        "licencia": _linaje_proyecto(config_proyecto, cfg),
        "origen": {"proyecto": config_proyecto.parent.name, "snapshot": snap.name, "epoca": epoca,
                   "sha256_snapshot": sha256(snap), "arquitectura": cfg.get("net_type")},
        "versiones": {"deeplabcut": deeplabcut.__version__, "torch": torch.__version__},
        "fecha": _dt.datetime.now().isoformat(timespec="seconds"),
    }
    return exportar_modelo(modelo, cfg, nombres, salida, meta_extra, tolerancia_px)


def exportar_superanimal(salida: str | Path, modelo: str = "hrnet_w32", tam=(256, 256)) -> dict:
    """SuperAnimal-Quadruped sin ajustar, con el mapeo a los puntos de ROCA: la referencia que el ajuste fino tiene
    que mejorar, medida con el mismo recorte y la misma decodificación. **solo_prototipo**."""
    import torch
    from deeplabcut.pose_estimation_pytorch.models import PoseModel
    from deeplabcut.pose_estimation_pytorch.modelzoo.utils import (get_super_animal_snapshot_path,
                                                                    load_super_animal_config)

    from ..detectors.horse import SA_TO_ROCA

    pc = load_super_animal_config("superanimal_quadruped", modelo)
    cfg = pc.model_dump(mode="json") if hasattr(pc, "model_dump") else dict(pc)
    cfg.setdefault("data", {}).setdefault("inference", {})["top_down_crop"] = {"width": tam[0], "height": tam[1]}
    m = PoseModel.build(cfg["model"], pretrained_backbone=False)
    snap = get_super_animal_snapshot_path("superanimal_quadruped", modelo)
    estado = torch.load(snap, map_location="cpu", weights_only=False)
    m.load_state_dict(estado["model"] if "model" in estado else estado)
    meta_extra = {"nombre": f"superanimal_quadruped_{modelo}", "mapping": SA_TO_ROCA,
                  "licencia": {"estado": SOLO_PROTOTIPO, "motivos": ["SuperAnimal-Quadruped: licencia no comercial"],
                               "componentes": []},
                  "origen": {"modelo": f"superanimal_quadruped_{modelo}", "sha256_snapshot": sha256(snap)}}
    return exportar_modelo(m, cfg, list(cfg["metadata"]["bodyparts"]), salida, meta_extra)
