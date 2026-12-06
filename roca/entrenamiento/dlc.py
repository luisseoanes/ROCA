"""Proyecto DeepLabCut 3 a partir de una receta y una división, y entrenamiento reanudable.

DeepLabCut solo conoce «entrenamiento» y «test», y usa el test para elegir el mejor snapshot. Por eso aquí:
  * su «test» es nuestra **validación** (tomas o bloques de los caballos de entrenamiento);
  * nuestra **prueba** (caballos enteros reservados) **no entra en el proyecto**: se evalúa después con el ONNX
    (`evaluar.py`), sin que haya influido en ninguna decisión del entrenamiento.

Las carpetas del proyecto se llaman `<fuente>__<carpeta>__e` (entrenamiento), `__v` (validación) y `__e__r<k>`
(repeticiones de fuentes pequeñas, solo en entrenamiento). Las imágenes se enlazan (hard link) en vez de copiarse
cuando el sistema de ficheros lo permite: PFERD son ~15 GB de PNG.

Todo lo que DeepLabCut no deja elegir por API (aumentos, lr, hitos, semilla, trabajadores...) se escribe en su
`pytorch_config.yaml` desde la receta (`ajustar_config`), y queda registrado en `roca_entrenamiento.json`.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import platform
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..core.skeleton import HORSE_EDGES, HORSE_KP
from ..data.dlc_io import write_collected_data
from . import receta as R
from .datos import ENTRENAMIENTO, SIMETRIAS, VALIDACION, Muestra
from .linaje import DETECTOR_INICIOS, Linaje, linaje_de

EXPERIMENTADOR = "roca"
FICHERO_REGISTRO = "roca_entrenamiento.json"


def _dlc():
    try:
        import deeplabcut
    except ImportError as e:  # pragma: no cover
        raise SystemExit("Falta DeepLabCut (Python 3.10-3.12): pip install -e '.[dlc]'") from e
    return deeplabcut


def _enlazar(src: Path, dst: Path) -> None:
    try:
        os.link(src, dst)
    except OSError:          # otro disco, FAT/exFAT, permisos: se copia
        shutil.copy2(src, dst)


def _video_marcador(path: Path, w: int, h: int) -> Path:
    """DeepLabCut exige un vídeo legible para crear el proyecto; uno negro de 3 fotogramas."""
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
    for _ in range(3):
        vw.write(np.zeros((h, w, 3), np.uint8))
    vw.release()
    return path


def git_commit(raiz: Path) -> str | None:
    try:
        r = subprocess.run(["git", "-C", str(raiz), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5)
        sucio = subprocess.run(["git", "-C", str(raiz), "status", "--porcelain"], capture_output=True, text=True,
                               timeout=5).stdout.strip()
        return r.stdout.strip() + ("+cambios" if sucio else "") if r.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def versiones() -> dict:
    out = {"python": sys.version.split()[0], "plataforma": platform.platform()}
    for mod in ("deeplabcut", "torch", "torchvision", "onnx", "onnxruntime", "numpy", "cv2"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:   # noqa: BLE001 - informativo
            pass
    try:
        import torch

        if torch.cuda.is_available():
            out["gpu"] = torch.cuda.get_device_name(0)
            out["cuda"] = torch.version.cuda
    except Exception:   # noqa: BLE001
        pass
    return out


# ----------------------------------------------------------------------------- linaje del entrenamiento

def calcular_linaje(receta: dict, fuentes: list[dict], usadas: set[str], paquete_inicio: dict | None = None) -> Linaje:
    """Solo cuentan las fuentes que entran en entrenamiento o validación: los caballos de prueba no tocan pesos."""
    m = receta["modelo"]
    lin = linaje_de(m["inicio"], [f for f in fuentes if f["nombre"] in usadas],
                    (paquete_inicio or {}).get("licencia"))
    if m["inicio"] in DETECTOR_INICIOS:
        estado, motivo = DETECTOR_INICIOS[m["inicio"]]
        lin.anadir("pesos", f"detector {m['detector']}", estado, motivo)
    return lin


# ----------------------------------------------------------------------------- proyecto

def _destinos(division: dict[str, list[Muestra]], repeticiones: dict[str, int]) -> dict[str, list[Muestra]]:
    """Carpeta del proyecto -> muestras. Validación sin repeticiones (no debe pesar más una fuente al elegir)."""
    out = defaultdict(list)
    for parte, suf in ((ENTRENAMIENTO, "e"), (VALIDACION, "v")):
        for m in division[parte]:
            base = f"{m.fuente}__{m.carpeta}__{suf}"
            out[base].append(m)
            if parte == ENTRENAMIENTO:
                for k in range(2, repeticiones.get(m.fuente, 1) + 1):
                    out[f"{base}__r{k}"].append(m)
    return dict(out)


def _planificador(lr: float, epocas: int, hitos: list[float]) -> dict:
    eps = R.hitos_en_epocas(epocas, hitos)
    return {"type": "LRListScheduler",
            "params": {"milestones": eps, "lr_list": [[lr * 0.1 ** (i + 1)] for i in range(len(eps))]}}


def ajustar_config(path: Path, receta: dict) -> dict:
    """Escribe la receta en el `pytorch_config.yaml` de DeepLabCut (pose y, en su sección `detector`, el detector
    de cajas). -> la configuración resultante."""
    import yaml

    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    e, a = receta["entrenamiento"], receta["aumentos"]
    w, h = receta["modelo"]["entrada"]
    semilla = int(receta["semilla"])

    tr = cfg["data"]["train"]
    tr["hflip"] = {"p": float(a["volteo"]), "symmetries": [list(p) for p in SIMETRIAS]} if a["volteo"] > 0 else None
    tr["affine"] = {"p": float(a["prob_afin"]), "rotation": int(a["rotacion_deg"]),
                    "scaling": [float(x) for x in a["escala"]], "translation": 0}
    tr["random_bbox_transform"] = ({"shift_factor": float(a["caja_desplazamiento"]), "shift_prob": 1.0,
                                    "scale_factor": [float(x) for x in a["caja_escala"]], "scale_prob": 1.0,
                                    "p": float(a["prob_caja"])} if a["prob_caja"] > 0 else None)
    tr["covering"] = bool(a["oclusion"])
    tr["motion_blur"] = bool(a["desenfoque_movimiento"])
    tr["gaussian_noise"] = float(a["ruido"]) if a["ruido"] else False
    tr["hist_eq"] = bool(a["ecualizacion"])
    for parte in ("train", "inference"):
        cfg["data"][parte]["top_down_crop"] = {"width": int(w), "height": int(h)}
    cfg.setdefault("train_settings", {}).update({
        "epochs": int(e["epocas"]), "batch_size": int(e["lote"]), "dataloader_workers": int(e["trabajadores"]),
        "dataloader_pin_memory": True, "seed": semilla})
    run = cfg.setdefault("runner", {})
    run.setdefault("optimizer", {"type": "AdamW", "params": {}}).setdefault("params", {})["lr"] = float(e["lr"])
    run["scheduler"] = _planificador(float(e["lr"]), int(e["epocas"]), e["hitos"])
    run["eval_interval"] = int(e["evaluar_cada"])
    run.setdefault("snapshots", {}).update({"save_epochs": int(e["guardar_cada"]),
                                            "max_snapshots": int(e["max_snapshots"]), "save_optimizer_state": True})
    # La métrica que elige el mejor snapshot: el error medio en píxeles de la validación (más bajo, mejor). El mAP
    # de DeepLabCut usa sigmas de COCO pensados para personas, no para los 26 puntos del caballo.
    run["key_metric"], run["key_metric_asc"] = "test.rmse", False

    det = cfg.get("detector")
    if det:
        d = e["detector"]
        det.setdefault("train_settings", {}).update({
            "epochs": int(d["epocas"]), "batch_size": int(d["lote"]), "dataloader_workers": int(e["trabajadores"]),
            "seed": semilla})
        drun = det.setdefault("runner", {})
        drun.setdefault("optimizer", {"type": "AdamW", "params": {}}).setdefault("params", {})["lr"] = float(d["lr"])
        drun["scheduler"] = _planificador(float(d["lr"]), max(1, int(d["epocas"])), [0.8])
        drun["eval_interval"] = max(1, min(int(e["evaluar_cada"]), int(d["epocas"]) or 1))
        drun.setdefault("snapshots", {}).update({"save_epochs": max(1, min(int(e["guardar_cada"]), int(d["epocas"]) or 1)),
                                                 "max_snapshots": int(e["max_snapshots"]),
                                                 "save_optimizer_state": True})
    path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return cfg


def preparar(receta: dict, fuentes: list[dict], division: dict[str, list[Muestra]], salida: str | Path,
             raiz_repo: str | Path, informes: dict | None = None, paquete_inicio: dict | None = None) -> Path:
    """Crea el proyecto en `salida/` y devuelve su `config.yaml`. Si ya existe con la misma receta, lo reutiliza."""
    dlc = _dlc()
    from deeplabcut.core.engine import Engine
    from deeplabcut.utils import auxiliaryfunctions

    salida = Path(salida).resolve()
    reg_p = salida / FICHERO_REGISTRO
    if reg_p.exists():
        reg = json.loads(reg_p.read_text(encoding="utf-8"))
        if reg["receta"] != receta:
            raise SystemExit(f"{salida} ya tiene un proyecto con otra receta. Usa otra carpeta de salida.")
        print(f"Proyecto ya preparado: {reg['config']}")
        return Path(reg["config"])
    if not division[VALIDACION]:
        raise SystemExit("La validación está vacía: hace falta para elegir el snapshot (datos.division.validacion > 0 "
                         "y al menos 2 tomas o bloques por caballo).")

    repes = {f["nombre"]: int(f.get("repeticiones", 1)) for f in fuentes}
    destinos = _destinos(division, repes)
    salida.mkdir(parents=True, exist_ok=True)
    tam_max = max((m.tam for ms in destinos.values() for m in ms), key=lambda t: t[0] * t[1])
    marcador = _video_marcador(salida / "_marcador" / "marcador.mp4", *tam_max)
    config = dlc.create_new_project(receta["nombre"], EXPERIMENTADOR, [str(marcador)], working_directory=str(salida),
                                    copy_videos=False)
    if config in (None, "nothingcreated"):
        raise SystemExit("DeepLabCut no creó el proyecto")
    config = Path(config)
    cfg = auxiliaryfunctions.read_config(str(config))
    proyecto = Path(cfg["project_path"])
    cfg["bodyparts"] = list(HORSE_KP)
    cfg["skeleton"] = [list(e) for e in HORSE_EDGES]
    cfg["video_sets"] = {str(proyecto / "videos" / f"{d}.mp4"): {"crop": f"0, {ms[0].tam[0]}, 0, {ms[0].tam[1]}"}
                         for d, ms in destinos.items()}

    ld = proyecto / "labeled-data"
    for viejo in ld.iterdir():
        shutil.rmtree(viejo)
    for d, ms in destinos.items():
        dst = ld / d
        dst.mkdir(parents=True)
        filas = []
        for m in ms:
            _enlazar(m.ruta, dst / m.imagen)
            filas.append((m.imagen, m.kp))
        write_collected_data(dst, filas, HORSE_KP, EXPERIMENTADOR)
    auxiliaryfunctions.write_config(str(config), cfg)
    dlc.convertcsv2h5(str(config), userfeedback=False)

    # Índices en el orden en que DeepLabCut junta las etiquetas (ordenado por carpeta e imagen).
    from deeplabcut.generate_training_dataset.trainingsetmanipulation import merge_annotateddatasets

    carpeta_ts = proyecto / auxiliaryfunctions.get_training_set_folder(cfg)
    carpeta_ts.mkdir(parents=True, exist_ok=True)
    datos = merge_annotateddatasets(cfg, carpeta_ts)
    idx = [tuple(i) if isinstance(i, tuple) else tuple(Path(str(i).replace("\\", "/")).parts) for i in datos.index]
    tr = [i for i, k in enumerate(idx) if not k[1].endswith("__v")]
    te = [i for i, k in enumerate(idx) if k[1].endswith("__v")]
    frac = round(len(tr) / (len(tr) + len(te)), 2)
    cfg = auxiliaryfunctions.read_config(str(config))
    cfg["TrainingFraction"] = [frac]
    auxiliaryfunctions.write_config(str(config), cfg)

    m = receta["modelo"]
    kw = {}
    if m["inicio"] == "superanimal_quadruped":
        from deeplabcut.core.weight_init import WeightInitialization

        kw["weight_init"] = WeightInitialization.build(cfg, super_animal="superanimal_quadruped", model_name="hrnet_w32",
                                                       detector_name=m["detector"], with_decoder=False)
    elif m["inicio"] == "roca":
        from deeplabcut.core.weight_init import WeightInitialization

        pi = paquete_inicio or {}
        kw["weight_init"] = WeightInitialization(
            snapshot_path=pi["snapshot"], detector_snapshot_path=pi.get("snapshot_detector"), with_decoder=True,
            conversion_array=np.arange(len(HORSE_KP)), bodyparts=list(HORSE_KP))
    dlc.create_training_dataset(str(config), Shuffles=[1], trainIndices=[tr], testIndices=[te],
                                net_type=R.red_dlc(receta), detector_type=m["detector"],
                                augmenter_type="albumentations", engine=Engine.PYTORCH, userfeedback=False, **kw)

    from .exportar import carpeta_entrenamiento

    tren = carpeta_entrenamiento(config, 1)
    ajustar_config(tren / "pytorch_config.yaml", receta)

    usadas = {mu.fuente for p in (ENTRENAMIENTO, VALIDACION) for mu in division[p]}
    lin = calcular_linaje(receta, fuentes, usadas, paquete_inicio)
    reg = {"receta": receta, "config": str(config), "proyecto": str(proyecto), "linaje": lin.a_dict(),
           "fuentes": fuentes, "division": (informes or {}).get("division"), "revision": (informes or {}).get("revision"),
           "indices": {"entrenamiento": len(tr), "validacion": len(te), "fraccion": frac},
           "versiones": versiones(), "git": git_commit(Path(raiz_repo)),
           "fecha": _dt.datetime.now().isoformat(timespec="seconds")}
    texto = json.dumps(reg, ensure_ascii=False, indent=1, default=str)
    reg_p.write_text(texto, encoding="utf-8")
    (proyecto / FICHERO_REGISTRO).write_text(texto, encoding="utf-8")   # viaja con el proyecto
    print(f"Proyecto: {config}\n  entrenamiento {len(tr)} · validación {len(te)} imágenes · licencia {lin.estado}")
    return config


# ----------------------------------------------------------------------------- entrenamiento

def _ultimo(carpeta: Path, detector: bool) -> tuple[Path | None, int]:
    """Último snapshot guardado y su época. Cuenta también los «-best-»: cuando la última época es además la
    mejor, DeepLabCut la guarda solo como `snapshot-best-NNN` y no como `snapshot-NNN`."""
    pref = "snapshot-detector-" if detector else "snapshot-"
    snaps = [p for p in carpeta.glob(f"{pref}*.pt") if detector or not p.name.startswith("snapshot-detector-")]
    if not snaps:
        return None, 0
    import torch

    # a igual época, el normal antes que el «best» (son el mismo estado)
    p = max(snaps, key=lambda q: (int(q.stem.split("-")[-1]), "-best-" not in q.name))
    meta = torch.load(p, map_location="cpu", weights_only=False).get("metadata") or {}
    return p, int(meta.get("epoch", int(p.stem.split("-")[-1])))


def entrenar(config: str | Path, receta: dict, dispositivo: str | None = None, reanudar: bool = True,
             con_detector: bool = True) -> dict:
    """Entrena detector (si toca) y pose. Si se cortó, sigue desde el último snapshot con su optimizador y su
    planificador (`save_optimizer_state`), así que cortar y reanudar da el mismo modelo que no cortar."""
    dlc = _dlc()
    from .exportar import carpeta_entrenamiento

    tren = carpeta_entrenamiento(config, 1)
    e = receta["entrenamiento"]
    hecho = {}
    kw = {"device": dispositivo} if dispositivo else {}

    ep_det = int(e["detector"]["epocas"]) if con_detector else 0
    snap_det, hechas_det = _ultimo(tren, detector=True) if reanudar else (None, 0)
    falta_det = max(0, ep_det - hechas_det)
    snap_pose, hechas = _ultimo(tren, detector=False) if reanudar else (None, 0)
    falta = max(0, int(e["epocas"]) - hechas)
    hecho.update({"detector_hechas": hechas_det, "detector_faltan": falta_det, "pose_hechas": hechas, "pose_faltan": falta})
    print(f"Detector: {hechas_det}/{ep_det} épocas · pose: {hechas}/{e['epocas']} épocas")
    if falta == 0 and falta_det == 0:
        return hecho
    args = dict(shuffle=1, trainingsetindex=0, epochs=falta, batch_size=int(e["lote"]),
                save_epochs=int(e["guardar_cada"]), detector_epochs=falta_det,
                detector_batch_size=int(e["detector"]["lote"]), detector_save_epochs=int(e["guardar_cada"]), **kw)
    if snap_pose is not None and falta > 0:
        args["snapshot_path"] = str(snap_pose)
    if snap_det is not None and falta_det > 0:
        args["detector_path"] = str(snap_det)
    if falta == 0:   # solo faltaba el detector: DeepLabCut entrena la pose si epochs > 0
        args["epochs"] = 0
    dlc.train_network(str(config), **args)
    return hecho
