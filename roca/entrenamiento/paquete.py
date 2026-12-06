"""Paquete de un modelo entrenado: un .zip que va del PC de entrenamiento al Mac y se instala en `modelos/`.

Contenido (la raíz del paquete es un proyecto DeepLabCut válido, para que `DLCProjectHorse` y `--init` de la ronda
siguiente lo usen tal cual):

    config.yaml                                  proyecto DeepLabCut (project_path se reescribe al instalar)
    dlc-models-pytorch/.../train/                pytorch_config.yaml + mejor snapshot de pose y de detector
    training-datasets/                           metadatos de la división (pequeños; sin imágenes)
    roca/caballo.onnx, roca/caballo.json         el modelo del modo en vivo, con su linaje y su comprobación
    roca/evaluacion.json, roca/evaluacion.md     métricas en validación y en caballos no vistos
    roca/receta.yaml, roca/registro.json         receta, división, revisión de etiquetas, versiones y commit
    roca/learning_stats.csv                      curvas de entrenamiento de DeepLabCut
    manifiesto.json                              sha256 de cada fichero, licencia, aceptación y resumen

Sin imágenes ni vídeos: el paquete pesa lo que los pesos (~120 MB con HRNet-w32 y su detector) y no redistribuye
datos de terceros (PFERD no permite redistribuir).

Al instalar se comprueban todas las huellas: un paquete copiado a medias o tocado a mano no se instala.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

from .exportar import carpeta_entrenamiento, elegir_snapshot, sha256

FORMATO = "roca-paquete-modelo/1"
ACTIVO = "activo.json"


def _ficheros_proyecto(config: Path) -> list[tuple[Path, str]]:
    """(origen, ruta en el zip) del proyecto sin imágenes, sin vídeos y solo con los snapshots elegidos."""
    raiz = config.parent
    tren = carpeta_entrenamiento(config, 1)
    pose = elegir_snapshot(tren, "mejor")
    try:
        det = elegir_snapshot(tren, "mejor", detector=True)
    except FileNotFoundError:
        det = None
    out = [(config, "config.yaml")]
    for p in sorted(tren.parent.rglob("*")):           # carpeta del shuffle: train/ y test/
        if p.is_dir() or (p.suffix == ".pt" and p not in (pose, det)):
            continue
        out.append((p, p.relative_to(raiz).as_posix()))
    for p in sorted((raiz / "training-datasets").rglob("*")):
        if p.is_file():
            out.append((p, p.relative_to(raiz).as_posix()))
    return out


def empaquetar(config: str | Path, onnx: str | Path, salida: str | Path, receta_path: str | Path | None = None,
               evaluacion: dict | None = None, evaluacion_md: str | None = None) -> Path:
    """-> ruta del .zip. `onnx` con su `.json` al lado (exportar.exportar_proyecto)."""
    config, onnx = Path(config).resolve(), Path(onnx).resolve()
    meta = json.loads(onnx.with_suffix(".json").read_text(encoding="utf-8"))
    reg_p = config.parent / "roca_entrenamiento.json"
    registro = json.loads(reg_p.read_text(encoding="utf-8")) if reg_p.exists() else {}
    nombre = registro.get("receta", {}).get("nombre") or meta.get("nombre") or config.parent.name
    fecha = _dt.datetime.now().strftime("%Y%m%d-%H%M")
    salida = Path(salida)
    salida.mkdir(parents=True, exist_ok=True)
    zp = salida / f"roca_modelo_{nombre}_{fecha}.zip"

    entradas = _ficheros_proyecto(config)
    entradas += [(onnx, "roca/caballo.onnx"), (onnx.with_suffix(".json"), "roca/caballo.json")]
    if reg_p.exists():
        entradas.append((reg_p, "roca/registro.json"))
    if receta_path:
        entradas.append((Path(receta_path), "roca/receta" + Path(receta_path).suffix))
    stats = carpeta_entrenamiento(config, 1) / "learning_stats.csv"
    if stats.exists():
        entradas.append((stats, "roca/learning_stats.csv"))
    extra = {}
    if evaluacion is not None:
        extra["roca/evaluacion.json"] = json.dumps(evaluacion, ensure_ascii=False, indent=1, default=str)
    if evaluacion_md:
        extra["roca/evaluacion.md"] = evaluacion_md

    huellas = {}
    import tempfile

    with tempfile.TemporaryDirectory() as tmp, \
            zipfile.ZipFile(zp, "w", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as z:
        for src, arc in entradas:
            if src.suffix == ".pt":
                src = _sin_optimizador(src, Path(tmp) / src.name)
            z.write(src, arc)
            huellas[arc] = sha256(src)
        for arc, texto in extra.items():
            z.writestr(arc, texto)
            huellas[arc] = hashlib.sha256(texto.encode("utf-8")).hexdigest()
        resumen = {}
        for conjunto, res in (evaluacion or {}).items():
            m = res.get("modelo", {})
            resumen[conjunto] = {k: m.get(k) for k in ("imagenes", "mediana_px", "pck_0.1", "nme")}
            if "comparacion" in res:
                resumen[conjunto]["frente_a_referencia"] = res["comparacion"].get("veredicto")
        acept = (evaluacion or {}).get("prueba", (evaluacion or {}).get("validacion", {})).get("aceptacion")
        man = {"formato": FORMATO, "nombre": nombre, "fecha": _dt.datetime.now().isoformat(timespec="seconds"),
               "licencia": meta.get("licencia"), "aceptacion": acept, "resumen": resumen,
               "onnx": {"tipo": meta.get("tipo"), "input_size": meta.get("input_size"),
                        "comprobacion": meta.get("comprobacion")},
               "versiones": registro.get("versiones") or meta.get("versiones"), "git": registro.get("git"),
               "ficheros": huellas}
        z.writestr("manifiesto.json", json.dumps(man, ensure_ascii=False, indent=1, default=str))
    return zp


def _sin_optimizador(src: Path, dst: Path) -> Path:
    """Snapshot solo con pesos y metadatos. El estado de AdamW (2 tensores por peso) triplica el tamaño y no hace
    falta ni para usar el modelo ni para la ronda siguiente, que empieza su propio optimizador."""
    import torch

    d = torch.load(src, map_location="cpu", weights_only=False)
    torch.save({k: v for k, v in d.items() if k in ("model", "metadata")}, dst)
    return dst


def _reescribir_rutas(destino: Path) -> None:
    """DeepLabCut guarda rutas absolutas del PC de entrenamiento: se cambian por las de aquí."""
    import yaml

    cfg_p = destino / "config.yaml"
    cfg = yaml.safe_load(cfg_p.read_text(encoding="utf-8"))
    cfg["project_path"] = str(destino)
    cfg["video_sets"] = {}
    cfg_p.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    for pc in destino.glob("dlc-models-pytorch/**/pytorch_config.yaml"):
        d = yaml.safe_load(pc.read_text(encoding="utf-8"))
        md = d.setdefault("metadata", {})
        md["project_path"] = str(destino)
        md["pose_config_path"] = str(pc)
        pc.write_text(yaml.safe_dump(d, sort_keys=False, allow_unicode=True), encoding="utf-8")


def instalar(zp: str | Path, modelos: str | Path, nombre: str | None = None, sobrescribir: bool = False) -> Path:
    """Descomprime en `modelos/<nombre>/`, comprueba las huellas y ajusta las rutas. -> carpeta instalada."""
    zp, modelos = Path(zp), Path(modelos)
    with zipfile.ZipFile(zp) as z:
        man = json.loads(z.read("manifiesto.json"))
        if man.get("formato") != FORMATO:
            raise ValueError(f"{zp.name}: formato de paquete desconocido ({man.get('formato')})")
        destino = (modelos / (nombre or man["nombre"])).resolve()
        if destino.exists():
            if not sobrescribir:
                raise FileExistsError(f"{destino} ya existe (usa --sobrescribir o --nombre)")
            shutil.rmtree(destino)
        for info in z.infolist():   # sin rutas absolutas ni «..»
            p = Path(info.filename)
            if p.is_absolute() or ".." in p.parts:
                raise ValueError(f"ruta no permitida en el paquete: {info.filename}")
        z.extractall(destino)
    malos = [arc for arc, h in man["ficheros"].items() if not (destino / arc).exists() or sha256(destino / arc) != h]
    if malos:
        shutil.rmtree(destino)
        raise ValueError(f"huellas que no cuadran (paquete dañado o modificado): {malos[:5]}")
    _reescribir_rutas(destino)
    return destino


def activar(destino: str | Path, modelos: str | Path) -> Path:
    """Marca el modelo instalado como el que usa `roca live --caballo activo`."""
    destino, modelos = Path(destino).resolve(), Path(modelos)
    p = modelos / ACTIVO
    p.write_text(json.dumps({"carpeta": str(destino), "onnx": str(destino / "roca" / "caballo.onnx"),
                             "fecha": _dt.datetime.now().isoformat(timespec="seconds")}, indent=1), encoding="utf-8")
    return p


def modelo_activo(modelos: str | Path) -> Path | None:
    p = Path(modelos) / ACTIVO
    if not p.exists():
        return None
    onnx = Path(json.loads(p.read_text(encoding="utf-8"))["onnx"])
    return onnx if onnx.exists() else None
