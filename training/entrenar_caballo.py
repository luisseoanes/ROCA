"""Ajuste fino del detector del caballo de punta a punta, desde una receta. Se lanza en el PC con GPU NVIDIA.

Una orden lo hace todo, y cada paso se puede repetir o retomar (si se corta la luz, se vuelve a lanzar la misma
orden y sigue donde iba):

    python training/entrenar_caballo.py todo --receta training/recetas/r0_pferd.yaml --salida entrenos/r0

Pasos (también sueltos, con la misma receta y la misma salida):
    comprobar   GPU, memoria, disco, versiones, receta y fuentes. No toca nada.
    datos       revisa las etiquetas y divide en entrenamiento / validación / prueba     -> <salida>/datos/
    preparar    proyecto DeepLabCut con la receta aplicada                              -> <salida>/proyecto/
    entrenar    detector de cajas y pose (reanuda desde el último snapshot)
    exportar    ONNX comprobado frente a PyTorch, y la referencia SuperAnimal            -> <salida>/roca/
    evaluar     el ONNX en validación y en los caballos de prueba, frente a la referencia -> <salida>/roca/evaluacion.*
    empaquetar  .zip con modelo, informes y huellas para copiar al Mac                   -> <salida>/paquete/

En el Mac: `roca modelo-instalar <paquete.zip> --activar` (scripts/instalar_modelo.py).
Guía completa: docs/tecnico/ENTRENAMIENTO_PC.md.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from roca.entrenamiento import datos as D  # noqa: E402
from roca.entrenamiento import receta as R  # noqa: E402

# Memoria de GPU por imagen del lote al entrenar a 256×256 con AdamW (GB, estimada; el margen cubre CUDA y el
# detector). Sirve para avisar antes de lanzar, no para decidir: el lote lo fija la receta.
GB_POR_IMAGEN = {"hrnet_w32": 0.55, "hrnet_w48": 0.85, "resnet_50": 0.35, "rtmpose_s": 0.12, "rtmpose_m": 0.22,
                 "rtmpose_x": 0.55}
GB_RESERVA = 1.2
PASOS = ("comprobar", "datos", "preparar", "entrenar", "exportar", "evaluar", "empaquetar")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class Trabajo:
    """Receta + carpeta de salida + estado de cada paso (estado.json), para retomar y para el informe."""

    def __init__(self, receta_path: str, salida: str):
        self.receta_path = Path(receta_path).resolve()
        self.receta = R.leer(self.receta_path)
        self.salida = Path(salida).resolve()
        self.salida.mkdir(parents=True, exist_ok=True)
        self.estado_p = self.salida / "estado.json"
        self.estado = json.loads(self.estado_p.read_text(encoding="utf-8")) if self.estado_p.exists() else {}
        guardada = self.salida / "receta_usada.json"
        if guardada.exists() and json.loads(guardada.read_text(encoding="utf-8")) != self.receta:
            raise SystemExit(f"{self.salida} se creó con otra receta. Usa otra carpeta de salida (o bórrala).")
        guardada.write_text(json.dumps(self.receta, ensure_ascii=False, indent=1), encoding="utf-8")
        self._fuentes = self._muestras = None

    def marcar(self, paso: str, **info) -> None:
        self.estado[paso] = {"hecho": time.strftime("%Y-%m-%d %H:%M:%S"), **info}
        self.estado_p.write_text(json.dumps(self.estado, ensure_ascii=False, indent=1, default=str), encoding="utf-8")

    def hecho(self, paso: str) -> bool:
        return paso in self.estado

    def fuentes_y_muestras(self):
        if self._muestras is None:
            self._fuentes, ms = D.cargar(self.receta, ROOT)
            self._muestras, self._revision = D.revisar(ms, int(self.receta["datos"]["min_puntos"]))
        return self._fuentes, self._muestras

    @property
    def config(self) -> Path:
        reg = self.salida / "proyecto" / "roca_entrenamiento.json"
        if not reg.exists():
            raise SystemExit("Falta el paso «preparar».")
        return Path(json.loads(reg.read_text(encoding="utf-8"))["config"])

    @property
    def onnx(self) -> Path:
        return self.salida / "roca" / "caballo.onnx"


# ----------------------------------------------------------------------------- pasos

def paso_comprobar(t: Trabajo, dispositivo: str | None) -> bool:
    """Todo lo que puede hacer fallar un entrenamiento de horas, comprobado en segundos."""
    ok = True

    def mal(msg):
        nonlocal ok
        ok = False
        log(f"  ✗ {msg}")

    def bien(msg):
        log(f"  ✓ {msg}")

    def aviso(msg):
        log(f"  ! {msg}")

    log(f"Receta {t.receta_path.name}: «{t.receta['nombre']}» ({t.receta['modelo']['arquitectura']}, "
        f"inicio {t.receta['modelo']['inicio']})")
    v = sys.version_info
    (bien if (3, 10) <= v[:2] <= (3, 12) else mal)(f"Python {v.major}.{v.minor} (DeepLabCut necesita 3.10-3.12)")
    try:
        import deeplabcut

        bien(f"DeepLabCut {deeplabcut.__version__}")
        if not deeplabcut.__version__.startswith("3.0"):
            aviso("ROCA está probado con DeepLabCut 3.0.x: con otra versión puede cambiar el formato de los snapshots")
    except ImportError:
        mal("falta DeepLabCut: pip install -e \".[dlc]\"")
    try:
        import onnx  # noqa: F401

        bien("onnx instalado (exportación)")
    except ImportError:
        mal("falta onnx: pip install -e \".[dlc]\"")
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            gb = props.total_memory / 1e9
            bien(f"GPU {props.name}, {gb:.1f} GB, CUDA {torch.version.cuda}")
            arq = t.receta["modelo"]["arquitectura"]
            lote = int(t.receta["entrenamiento"]["lote"])
            necesita = GB_RESERVA + lote * GB_POR_IMAGEN.get(arq, 0.6)
            maximo = max(1, int((gb - GB_RESERVA) / GB_POR_IMAGEN.get(arq, 0.6)))
            (bien if necesita <= gb else aviso)(
                f"lote {lote} ≈ {necesita:.1f} GB estimados (lote máximo estimado con esta GPU: {maximo}; si sale "
                f"«CUDA out of memory», bájalo en la receta)")
        elif dispositivo in (None, "cuda"):
            mal("PyTorch no ve ninguna GPU CUDA. Instala torch con CUDA ANTES que DeepLabCut "
                "(docs/tecnico/ENTRENAMIENTO_PC.md, paso 1)")
        else:
            aviso(f"entrenando en {dispositivo}: será muy lento salvo para la receta de humo")
    except ImportError:
        mal("falta torch")

    try:
        fuentes, ms = D.cargar(t.receta, ROOT)
    except (FileNotFoundError, ValueError) as e:
        mal(str(e))
        return False
    for f in fuentes:
        n = sum(1 for m in ms if m.fuente == f["nombre"])
        txt = f"fuente «{f['nombre']}»: {n} imágenes, licencia {f['licencia']}"
        (bien if f["con_manifiesto"] else aviso)(txt + ("" if f["con_manifiesto"] else " (sin fuente.json)"))
    caballos = {m.caballo for m in ms}
    for c in t.receta["datos"]["division"]["prueba_caballos"]:
        (bien if c in caballos else aviso)(f"caballo de prueba {c}: {'con' if c in caballos else 'SIN'} datos")
    if not t.receta["datos"]["division"]["prueba_caballos"]:
        aviso("sin caballos de prueba: las métricas finales serán de validación (mismos caballos, otras tomas)")

    muestra = [m.ruta.stat().st_size for m in ms[:: max(1, len(ms) // 200)] if m.ruta.exists()]
    tam = (sum(muestra) / max(1, len(muestra))) * len(ms)   # tamaño medio de una muestra de 200 × imágenes
    libre = shutil.disk_usage(t.salida).free
    necesita = 2e9 + (tam if _otro_disco(ms, t.salida) else 0)
    (bien if libre > necesita else mal)(f"disco libre en la salida: {libre / 1e9:.0f} GB (hacen falta ~{necesita / 1e9:.0f})")
    return ok


def _otro_disco(ms, salida: Path) -> bool:
    """Si las imágenes están en otro disco no se pueden enlazar: se copian y ocupan sitio."""
    if not ms:
        return False
    try:
        return ms[0].ruta.stat().st_dev != salida.stat().st_dev
    except OSError:
        return True


def paso_datos(t: Trabajo) -> None:
    fuentes, ms = t.fuentes_y_muestras()
    rev = t._revision
    division, inf = D.dividir(ms, t.receta)
    dd = t.salida / "datos"
    previa = dd / "division.json"
    if previa.exists() and t.hecho("preparar"):
        nueva = {p: [[m.fuente, m.carpeta, m.imagen, m.caballo, m.toma] for m in v] for p, v in division.items()}
        if json.loads(previa.read_text(encoding="utf-8")) != nueva:
            raise SystemExit("La división ha cambiado (¿fuentes nuevas o etiquetas cambiadas?) y el proyecto ya está "
                             "preparado con la anterior. Usa otra carpeta de salida para entrenar con los datos nuevos.")
    D.guardar_division(previa, division)
    (dd / "revision.json").write_text(json.dumps(rev, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    (dd / "division_informe.json").write_text(json.dumps(inf, ensure_ascii=False, indent=1), encoding="utf-8")
    (dd / "fuentes.json").write_text(json.dumps(fuentes, ensure_ascii=False, indent=1), encoding="utf-8")
    md = _informe_datos(fuentes, rev, inf)
    (dd / "datos.md").write_text(md, encoding="utf-8")
    log(f"Etiquetas: {rev['utiles']}/{rev['total']} útiles · {len(rev['sin_imagen'])} sin imagen · "
        f"{rev['pocos_puntos']} con pocos puntos · {rev['puntos_fuera']} puntos fuera de la imagen · "
        f"{len(rev['sospechosas'])} sospechosas (ver {dd / 'revision.json'})")
    for parte in (D.ENTRENAMIENTO, D.VALIDACION, D.PRUEBA):
        log(f"  {parte}: {inf[parte]['imagenes']} imágenes · caballos {inf[parte]['caballos']}")
    if "aviso_prueba" in inf:
        log(f"  ! {inf['aviso_prueba']}")
    t.marcar("datos", **{p: inf[p]["imagenes"] for p in (D.ENTRENAMIENTO, D.VALIDACION, D.PRUEBA)})


def _informe_datos(fuentes, rev, inf) -> str:
    L = ["# Datos del entrenamiento", "", "| Fuente | Licencia | Tipo | Imágenes | Caballos |", "|---|---|---|---|---|"]
    for f in fuentes:
        pf = rev["por_fuente"].get(f["nombre"], {})
        L.append(f"| {f['nombre']} | {f['licencia']} | {f['tipo']} | {pf.get('imagenes', 0)} | "
                 f"{', '.join(pf.get('caballos', []))} |")
    L += ["", f"Útiles {rev['utiles']} de {rev['total']}. Sin imagen: {len(rev['sin_imagen'])}. Pocos puntos: "
          f"{rev['pocos_puntos']}. Puntos fuera de la imagen (quitados): {rev['puntos_fuera']}. Sospechosas (huesos "
          f"anómalos, revisar a mano): {len(rev['sospechosas'])}.", "", "| Parte | Imágenes | Caballos | Agrupación |",
          "|---|---|---|---|"]
    for p in (D.ENTRENAMIENTO, D.VALIDACION, D.PRUEBA):
        L.append(f"| {p} | {inf[p]['imagenes']} | {', '.join(inf[p]['caballos'])} | "
                 f"{', '.join(f'{c}: {g}' for c, g in inf['modo_grupo'].items()) if p == D.VALIDACION else ''} |")
    L += ["", "| Punto | Entrenamiento | Validación | Prueba |", "|---|---|---|---|"]
    for n in inf[D.ENTRENAMIENTO]["cobertura"]:
        L.append(f"| {n} | " + " | ".join(f"{inf[p]['cobertura'][n]:.2f}" for p in (D.ENTRENAMIENTO, D.VALIDACION, D.PRUEBA)) + " |")
    return "\n".join(L) + "\n"


def _paquete_inicio(t: Trabajo) -> dict | None:
    """Con inicio: roca, el modelo anterior (paquete .zip o carpeta instalada): snapshots y linaje."""
    if t.receta["modelo"]["inicio"] != "roca":
        return None
    from roca.entrenamiento import paquete as P
    from roca.entrenamiento.exportar import carpeta_entrenamiento, elegir_snapshot

    src = Path(t.receta["modelo"]["paquete_inicio"])
    src = src if src.is_absolute() else ROOT / src
    if src.suffix == ".zip":
        src = P.instalar(src, t.salida / "inicio", sobrescribir=True)
    tren = carpeta_entrenamiento(src / "config.yaml", 1)
    meta = json.loads((src / "roca" / "caballo.json").read_text(encoding="utf-8"))
    try:
        det = str(elegir_snapshot(tren, "mejor", detector=True))
    except FileNotFoundError:
        det = None
    return {"snapshot": str(elegir_snapshot(tren, "mejor")), "snapshot_detector": det, "licencia": meta.get("licencia")}


def paso_preparar(t: Trabajo) -> None:
    from roca.entrenamiento import dlc

    fuentes, ms = t.fuentes_y_muestras()
    division = D.cargar_division(t.salida / "datos" / "division.json", ms)
    informes = {"division": json.loads((t.salida / "datos" / "division_informe.json").read_text(encoding="utf-8")),
                "revision": {k: v for k, v in t._revision.items() if k != "sin_imagen"}}
    config = dlc.preparar(t.receta, fuentes, division, t.salida / "proyecto", ROOT, informes, _paquete_inicio(t))
    t.marcar("preparar", config=str(config))


def paso_entrenar(t: Trabajo, dispositivo: str | None) -> None:
    from roca.entrenamiento import dlc

    t0 = time.time()
    info = dlc.entrenar(t.config, t.receta, dispositivo)
    t.marcar("entrenar", minutos=round((time.time() - t0) / 60, 1), **info)


def paso_exportar(t: Trabajo) -> None:
    from roca.entrenamiento.exportar import exportar_proyecto, exportar_superanimal

    meta = exportar_proyecto(t.config, t.onnx)
    log(f"ONNX: {t.onnx} · {meta['tipo']} {meta['input_size']} · diferencia con PyTorch "
        f"{meta['comprobacion']['max_px_entrada']} px · licencia {meta['licencia']['estado']}")
    ref = t.salida / "roca" / "referencia_superanimal.onnx"
    try:
        exportar_superanimal(ref, tam=tuple(t.receta["modelo"]["entrada"]))
        log(f"Referencia: {ref}")
    except Exception as e:  # noqa: BLE001 - sin los pesos de SuperAnimal no hay referencia, pero sí modelo
        log(f"  ! sin referencia SuperAnimal ({e}): la evaluación no tendrá comparación")
    t.marcar("exportar", onnx=str(t.onnx), comprobacion=meta["comprobacion"])


def paso_evaluar(t: Trabajo, proveedor: str) -> dict:
    from roca.detectors.onnx_pose import ModeloPoseOnnx
    from roca.entrenamiento.evaluar import evaluar, informe_md

    fuentes, ms = t.fuentes_y_muestras()
    division = D.cargar_division(t.salida / "datos" / "division.json", ms)
    modelo = ModeloPoseOnnx(t.onnx, provider=proveedor)
    ref_p = t.salida / "roca" / "referencia_superanimal.onnx"
    base = ModeloPoseOnnx(ref_p, provider=proveedor) if ref_p.exists() else None
    res = {}
    for parte in (D.VALIDACION, D.PRUEBA):
        if division[parte]:
            log(f"Evaluando {parte}: {len(division[parte])} imágenes…")
            res[parte] = evaluar(modelo, division[parte], t.receta["evaluacion"], base, semilla=int(t.receta["semilla"]))
    md = informe_md(f"Evaluación del modelo «{t.receta['nombre']}»", res, modelo.licencia)
    (t.salida / "roca" / "evaluacion.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str),
                                                       encoding="utf-8")
    (t.salida / "roca" / "evaluacion.md").write_text(md, encoding="utf-8")
    for parte, r in res.items():
        m = r["modelo"]
        txt = f"  {parte}: mediana {m['mediana_px']:.1f} px · PCK@0,1 {m['pck_0.1']:.3f}"
        if "comparacion" in r and r["comparacion"].get("imagenes"):
            c = r["comparacion"]
            txt += f" · frente a SuperAnimal {c['diferencia_media_px']:+.1f} px ({c['veredicto']})"
        log(txt + (" · ACEPTADO" if r["aceptacion"]["aceptado"] else " · NO ACEPTADO: " + "; ".join(r["aceptacion"]["motivos"])))
    t.marcar("evaluar", **{p: {"mediana_px": r["modelo"]["mediana_px"], "aceptado": r["aceptacion"]["aceptado"]}
                           for p, r in res.items()})
    return res


def paso_empaquetar(t: Trabajo) -> Path:
    from roca.entrenamiento.paquete import empaquetar

    ev_p, md_p = t.salida / "roca" / "evaluacion.json", t.salida / "roca" / "evaluacion.md"
    ev = json.loads(ev_p.read_text(encoding="utf-8")) if ev_p.exists() else None
    md = md_p.read_text(encoding="utf-8") if md_p.exists() else None
    zp = empaquetar(t.config, t.onnx, t.salida / "paquete", t.receta_path, ev, md)
    log(f"Paquete: {zp} ({zp.stat().st_size / 1e6:.0f} MB)")
    t.marcar("empaquetar", paquete=str(zp))
    return zp


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paso", choices=(*PASOS, "todo"))
    ap.add_argument("--receta", required=True, help="training/recetas/<receta>.yaml")
    ap.add_argument("--salida", required=True, help="carpeta del entrenamiento (una por receta)")
    ap.add_argument("--dispositivo", default=None, help="cuda | cpu | mps (por defecto, el que elija DeepLabCut)")
    ap.add_argument("--proveedor-onnx", default="cuda", help="cuda | cpu | coreml: onnxruntime para evaluar")
    ap.add_argument("--rehacer", nargs="*", default=[], choices=PASOS, help="pasos que repetir aunque estén hechos")
    a = ap.parse_args(argv)
    t = Trabajo(a.receta, a.salida)
    for p in a.rehacer:
        t.estado.pop(p, None)

    pasos = PASOS if a.paso == "todo" else (a.paso,)
    for p in pasos:
        if a.paso == "todo" and p != "comprobar" and t.hecho(p) and p != "entrenar":
            log(f"{p}: ya hecho ({t.estado[p]['hecho']})")
            continue
        log(f"=== {p} ===")
        if p == "comprobar":
            if not paso_comprobar(t, a.dispositivo):
                raise SystemExit("La comprobación ha fallado: corrige lo marcado con ✗ antes de entrenar.")
        elif p == "datos":
            paso_datos(t)
        elif p == "preparar":
            paso_preparar(t)
        elif p == "entrenar":
            paso_entrenar(t, a.dispositivo)
        elif p == "exportar":
            paso_exportar(t)
        elif p == "evaluar":
            paso_evaluar(t, a.proveedor_onnx)
        elif p == "empaquetar":
            zp = paso_empaquetar(t)
            if a.paso == "todo":
                log(f"Listo. Copia {zp.name} al Mac y ejecuta: roca modelo-instalar {zp.name} --activar")


if __name__ == "__main__":
    main()
