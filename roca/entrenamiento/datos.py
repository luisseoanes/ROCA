"""Fuentes de datos etiquetados, revisión de etiquetas y división en entrenamiento, validación y prueba.

**Fuente**: una carpeta `labeled-data/` con subcarpetas en formato DeepLabCut (`CollectedData_<scorer>.csv` e
imágenes), y un manifiesto `fuente.json` en la raíz que dice de dónde salen los datos y con qué licencia:

    {"nombre": "pferd", "licencia": "no_comercial", "tipo": "mocap", "origen": "PFERD (Li et al. 2024)",
     "fps": 50,
     "carpetas": {"ID_3_20201128_ID_3_0001_Miqus_46_23350": {"caballo": "ID_3", "toma": "20201128_ID_3_0001",
                                                              "camara": "Miqus_46_23350"}}}

Lo escriben `training/pferd_to_dlc.py`, `scripts/label_tool.py export` y `scripts/make_pseudolabels.py`
(`escribir_manifiesto`). Sin manifiesto, la licencia es `revisar` y el caballo y la toma se deducen del nombre.

**Por qué importa la división.** Las imágenes de un mismo instante tomadas por varias cámaras, y los fotogramas
seguidos de un mismo vídeo, son casi la misma muestra. Si unas caen en entrenamiento y otras en prueba, el error
medido sale optimista y no dice nada del caballo de mañana. Por eso:
  * **prueba**: caballos enteros (`prueba_caballos`) que el modelo no ve nunca;
  * **validación** (elige el mejor snapshot): tomas enteras, o bloques de tiempo con todas sus cámaras, de los
    caballos de entrenamiento;
  * **entrenamiento**: el resto.
"""
from __future__ import annotations

import csv
import json
import re
import zlib
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..core.skeleton import HORSE_EDGES, HORSE_KP

MANIFIESTO = "fuente.json"
ENTRENAMIENTO, VALIDACION, PRUEBA = "entrenamiento", "validacion", "prueba"

# Pares izquierda/derecha (índices de HORSE_KP) para el volteo horizontal de DeepLabCut.
SIMETRIAS = [(HORSE_KP.index(n), HORSE_KP.index("R" + n[1:])) for n in HORSE_KP if n[:2] in ("LF", "LH")]
# Segmentos de las patas: su longitud en la imagen cambia poco con el punto de vista (las patas son casi verticales
# y la cámara está a la altura del caballo). Los que cruzan el cuerpo (cadera izquierda-derecha) o dependen de la
# postura del cuello cambian de 0 al máximo al girar el caballo, y no sirven para detectar etiquetas mal puestas.
_ARISTAS = [(HORSE_KP.index(a), HORSE_KP.index(b)) for a, b in HORSE_EDGES
            if a[:2] == b[:2] and a[:2] in ("LF", "RF", "LH", "RH")]
_PFERD = re.compile(r"^(ID_\d+)_(.+?_ID_\d+_\d+)_(.+)$")   # <sujeto>_<prueba>_<cámara> (pferd_to_dlc.py)
_NUM = re.compile(r"(\d+)")


@dataclass
class Muestra:
    fuente: str
    raiz: Path          # carpeta labeled-data/ de la fuente
    carpeta: str
    imagen: str
    kp: np.ndarray      # (26, 2), NaN = sin etiqueta
    caballo: str
    toma: str
    camara: str
    instante: int | None   # número de fotograma del vídeo (para agrupar todas las cámaras de un instante)
    fps: float
    tam: tuple[int, int] = (0, 0)   # (ancho, alto) de la imagen
    marcas: list[str] = field(default_factory=list)

    @property
    def ruta(self) -> Path:
        return self.raiz / self.carpeta / self.imagen

    @property
    def n_puntos(self) -> int:
        return int(np.isfinite(self.kp[:, 0]).sum())


# ----------------------------------------------------------------------------- manifiesto

def leer_manifiesto(raiz: str | Path) -> dict | None:
    p = Path(raiz) / MANIFIESTO
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def escribir_manifiesto(raiz: str | Path, nombre: str, licencia: str, tipo: str, carpetas: dict[str, dict],
                        **extra) -> Path:
    """Crea o amplía `fuente.json`. Las carpetas nuevas se añaden a las que ya hubiera (se puede exportar una
    sesión tras otra a la misma fuente). Cambiar la licencia de una fuente existente es un error: mezclar datos con
    licencias distintas en una misma fuente rompería el linaje."""
    from .linaje import estado_de_datos

    estado_de_datos(licencia)  # valida
    raiz = Path(raiz)
    raiz.mkdir(parents=True, exist_ok=True)
    prev = leer_manifiesto(raiz) or {}
    if prev and prev.get("licencia") not in (None, licencia):
        raise ValueError(f"{raiz}: la fuente ya tiene licencia «{prev['licencia']}» y se intenta añadir «{licencia}».\n"
                         "Exporta a otra carpeta: una fuente, una licencia.")
    man = {**prev, **extra, "nombre": prev.get("nombre", nombre), "licencia": licencia, "tipo": tipo,
           "carpetas": {**prev.get("carpetas", {}), **carpetas}}
    p = raiz / MANIFIESTO
    p.write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
    return p


def _meta_carpeta(carpeta: str, man: dict | None) -> dict:
    if man and carpeta in man.get("carpetas", {}):
        return man["carpetas"][carpeta]
    m = _PFERD.match(carpeta)
    if m:
        return {"caballo": m.group(1), "toma": m.group(2), "camara": m.group(3)}
    return {"caballo": carpeta, "toma": carpeta, "camara": carpeta}


# ----------------------------------------------------------------------------- lectura

def leer_csv_dlc(path: str | Path) -> tuple[list[str], list[tuple[str, np.ndarray]]]:
    """CollectedData_<scorer>.csv -> (bodyparts, [(imagen, kp (J,2))]).

    Acepta las dos formas de índice de DeepLabCut: tres columnas (labeled-data, carpeta, imagen) o una sola con la
    ruta `labeled-data/carpeta/imagen`.
    """
    with open(path, newline="", encoding="utf-8") as fh:
        filas = list(csv.reader(fh))
    if len(filas) < 3 or filas[0][0] != "scorer":
        raise ValueError(f"{path}: no es un CSV de DeepLabCut")
    cab_bp, cab_co = filas[1], filas[2]
    n_idx = 3 if len(cab_bp) > 2 and cab_bp[1] == "" and cab_bp[2] == "" else 1
    bps = list(dict.fromkeys(cab_bp[n_idx:]))
    cols = {(cab_bp[i], cab_co[i]): i for i in range(n_idx, len(cab_bp))}
    out = []
    for fila in filas[3:]:
        if not fila or not any(fila):
            continue
        img = fila[2] if n_idx == 3 else Path(fila[0].replace("\\", "/")).name
        kp = np.full((len(bps), 2), np.nan)
        for j, bp in enumerate(bps):
            for c, eje in enumerate("xy"):
                v = fila[cols[(bp, eje)]] if cols[(bp, eje)] < len(fila) else ""
                if v not in ("", "nan", "NaN"):
                    kp[j, c] = float(v)
        out.append((img, kp))
    return bps, out


def _tam_imagen(p: Path) -> tuple[int, int]:
    import cv2

    img = cv2.imread(str(p), cv2.IMREAD_REDUCED_GRAYSCALE_2)
    if img is None:
        raise FileNotFoundError(f"no se puede leer la imagen {p}")
    return img.shape[1] * 2, img.shape[0] * 2


def cargar_fuente(ruta: str | Path, raiz_repo: str | Path | None = None) -> tuple[dict, list[Muestra]]:
    """Lee una fuente entera. -> (info de la fuente, muestras)."""
    ruta = Path(ruta)
    if not ruta.is_absolute() and raiz_repo is not None:
        ruta = Path(raiz_repo) / ruta
    if not ruta.is_dir():
        raise FileNotFoundError(f"no existe la fuente {ruta}")
    man = leer_manifiesto(ruta)
    info = {"nombre": (man or {}).get("nombre", ruta.parent.name if ruta.name == "labeled-data" else ruta.name),
            "licencia": (man or {}).get("licencia", "no_comercial"), "tipo": (man or {}).get("tipo", "desconocido"),
            "origen": (man or {}).get("origen", ""), "ruta": str(ruta), "con_manifiesto": man is not None}
    if man is None:
        # Procedencia sin declarar: se trata como no comercial. Lo contrario dejaría pasar al producto datos de
        # cualquier origen por olvido. Se declara en fuente.json o en la receta (datos.fuentes[].licencia).
        info["motivo"] = "fuente sin fuente.json: procedencia sin declarar, se trata como no comercial"
    fps = float((man or {}).get("fps", 30.0))
    muestras = []
    for d in sorted(p for p in ruta.iterdir() if p.is_dir()):
        csvs = sorted(d.glob("CollectedData_*.csv"))
        if not csvs:
            continue
        bps, filas = leer_csv_dlc(csvs[0])
        falta = [n for n in HORSE_KP if n not in bps]
        if falta:
            raise ValueError(f"{csvs[0]}: faltan puntos de ROCA {falta}")
        orden = [bps.index(n) for n in HORSE_KP]
        meta = _meta_carpeta(d.name, man)
        for img, kp in filas:
            num = _NUM.findall(Path(img).stem)
            muestras.append(Muestra(info["nombre"], ruta, d.name, img, kp[orden], str(meta.get("caballo", d.name)),
                                    str(meta.get("toma", d.name)), str(meta.get("camara", d.name)),
                                    int(num[-1]) if num else None, float(meta.get("fps", fps))))
    return info, muestras


def cargar(receta: dict, raiz_repo: str | Path) -> tuple[list[dict], list[Muestra]]:
    fuentes, muestras = [], []
    vistos = set()
    for f in receta["datos"]["fuentes"]:
        info, ms = cargar_fuente(f["ruta"], raiz_repo)
        if f.get("licencia"):   # declarada en la receta (fuentes antiguas sin fuente.json)
            if info["con_manifiesto"] and f["licencia"] != info["licencia"]:
                raise ValueError(f"{f['ruta']}: la receta dice licencia «{f['licencia']}» y fuente.json «{info['licencia']}»")
            info["licencia"] = f["licencia"]
            info["motivo"] = f"licencia «{f['licencia']}» declarada en la receta" + (f": {f['motivo']}" if f.get("motivo") else "")
        if f.get("caballo") and not info["con_manifiesto"]:   # fuentes antiguas: un solo caballo
            for m in ms:
                m.caballo = str(f["caballo"])
        if f.get("nombre"):
            info["nombre"] = str(f["nombre"])
            for m in ms:
                m.fuente = info["nombre"]
        if info["nombre"] in vistos:   # dos fuentes con el mismo nombre chocarían en el proyecto
            info["nombre"] = f"{info['nombre']}_{len(vistos)}"
            for m in ms:
                m.fuente = info["nombre"]
        vistos.add(info["nombre"])
        info["repeticiones"] = int(f.get("repeticiones", 1))
        fuentes.append(info)
        muestras += ms
    return fuentes, muestras


# ----------------------------------------------------------------------------- revisión

def revisar(muestras: list[Muestra], min_puntos: int = 8, factor_hueso: float = 3.0) -> tuple[list[Muestra], dict]:
    """Revisa las etiquetas antes de entrenar. -> (muestras útiles, informe).

    Corrige lo que es seguro corregir y documenta el resto:
      * imagen que no existe o no se lee: fuera;
      * puntos fuera de la imagen: se quitan (NaN), nunca se recortan al borde;
      * menos de `min_puntos` puntos: fuera;
      * segmentos de las patas anómalos (relativos al tamaño del caballo, más de `factor_hueso` veces o menos de
        1/`factor_hueso` de la mediana de su carpeta):
        se marcan como sospechosos y se listan para revisarlos a mano. No se quitan: un escorzo fuerte también
        acorta un hueso, y quitarlos sesgaría el modelo contra las vistas difíciles.
    """
    inf = {"total": len(muestras), "sin_imagen": [], "puntos_fuera": 0, "pocos_puntos": 0, "sospechosas": [],
           "por_fuente": {}}
    tam_carpeta: dict[tuple, tuple[int, int] | None] = {}
    utiles = []
    for m in muestras:
        clave = (m.raiz, m.carpeta)
        if clave not in tam_carpeta:
            try:
                tam_carpeta[clave] = _tam_imagen(m.ruta)
            except FileNotFoundError:
                tam_carpeta[clave] = None
        if tam_carpeta[clave] is None or not m.ruta.exists():
            inf["sin_imagen"].append(str(m.ruta))
            continue
        m.tam = tam_carpeta[clave]
        w, h = m.tam
        fuera = np.isfinite(m.kp[:, 0]) & ((m.kp[:, 0] < 0) | (m.kp[:, 0] >= w) | (m.kp[:, 1] < 0) | (m.kp[:, 1] >= h))
        if fuera.any():
            inf["puntos_fuera"] += int(fuera.sum())
            m.kp = m.kp.copy()
            m.kp[fuera] = np.nan
            m.marcas.append("puntos_fuera")
        if m.n_puntos < min_puntos:
            inf["pocos_puntos"] += 1
            continue
        utiles.append(m)

    por_carpeta = defaultdict(list)
    for m in utiles:
        por_carpeta[(m.raiz, m.carpeta)].append(m)
    for ms in por_carpeta.values():
        # Longitud relativa a la diagonal de la caja del caballo en esa imagen: independiente de la distancia.
        diag = np.array([np.hypot(*np.ptp(m.kp[np.isfinite(m.kp[:, 0])], axis=0)) for m in ms])
        L = np.array([[np.linalg.norm(m.kp[a] - m.kp[b]) for a, b in _ARISTAS] for m in ms]) / diag[:, None]
        med = np.nanmedian(L, axis=0) if np.isfinite(L).any() else np.full(len(_ARISTAS), np.nan)
        for m, fila in zip(ms, L):
            ok = np.isfinite(fila) & np.isfinite(med) & (med > 0.01)
            raro = ok & ((fila > factor_hueso * med) | (fila < med / factor_hueso))
            if raro.any():
                m.marcas.append("hueso_anomalo")
                malos = [f"{HORSE_KP[_ARISTAS[i][0]]}-{HORSE_KP[_ARISTAS[i][1]]}" for i in np.where(raro)[0]]
                inf["sospechosas"].append({"imagen": str(m.ruta), "huesos": malos})

    for m in utiles:
        f = inf["por_fuente"].setdefault(m.fuente, {"imagenes": 0, "caballos": set(), "tomas": set()})
        f["imagenes"] += 1
        f["caballos"].add(m.caballo)
        f["tomas"].add((m.caballo, m.toma))
    for f in inf["por_fuente"].values():
        f["caballos"], f["tomas"] = sorted(f["caballos"]), len(f["tomas"])
    inf["utiles"] = len(utiles)
    inf["cobertura"] = cobertura(utiles)
    return utiles, inf


def cobertura(muestras: list[Muestra]) -> dict[str, float]:
    """Fracción de imágenes con cada punto etiquetado. Un punto con poca cobertura será el peor del modelo."""
    if not muestras:
        return {n: 0.0 for n in HORSE_KP}
    ok = np.mean([np.isfinite(m.kp[:, 0]) for m in muestras], axis=0)
    return {n: round(float(v), 3) for n, v in zip(HORSE_KP, ok)}


# ----------------------------------------------------------------------------- división

def _grupo(m: Muestra, por_toma: bool, bloque_s: float) -> tuple:
    if por_toma:
        return (m.caballo, m.toma)
    if m.instante is None:
        return (m.caballo, m.toma, m.carpeta, m.imagen)   # sin número de fotograma: cada imagen es su grupo
    return (m.caballo, m.toma, m.instante // max(1, round(bloque_s * m.fps)))


def dividir(muestras: list[Muestra], receta: dict) -> tuple[dict[str, list[Muestra]], dict]:
    """-> ({entrenamiento, validacion, prueba: [Muestra]}, informe). Determinista para una semilla."""
    div = receta["datos"]["division"]
    semilla = int(receta["semilla"])
    prueba_cab = set(map(str, div["prueba_caballos"]))
    frac = float(div["validacion"])
    out = {ENTRENAMIENTO: [], VALIDACION: [], PRUEBA: []}
    inf = {"modo_grupo": {}, "grupos_validacion": {}}

    por_caballo = defaultdict(list)
    for m in muestras:
        (out[PRUEBA] if m.caballo in prueba_cab else por_caballo[m.caballo]).append(m)
    falta = prueba_cab - {m.caballo for m in out[PRUEBA]}
    if falta:
        inf["aviso_prueba"] = f"caballos de prueba sin datos: {sorted(falta)}"

    for caballo in sorted(por_caballo):
        ms = por_caballo[caballo]
        tomas = {m.toma for m in ms}
        por_toma = div["grupo"] == "toma" or (div["grupo"] == "auto" and len(tomas) >= 3)
        inf["modo_grupo"][caballo] = "toma" if por_toma else f"bloque de {div['bloque_s']:g} s"
        grupos = defaultdict(list)
        for m in ms:
            grupos[_grupo(m, por_toma, float(div["bloque_s"]))].append(m)
        claves = sorted(grupos, key=str)
        rng = np.random.default_rng([semilla, zlib.crc32(caballo.encode())])
        rng.shuffle(claves)
        val, n_val = [], 0
        if frac > 0 and len(claves) >= 2:
            for k in claves:
                if n_val >= frac * len(ms) or len(val) >= len(claves) - 1:
                    break
                val.append(k)
                n_val += len(grupos[k])
        inf["grupos_validacion"][caballo] = len(val)
        for k in claves:
            (out[VALIDACION] if k in val else out[ENTRENAMIENTO]).extend(grupos[k])

    # Comprobación de fugas: ningún (caballo, toma, instante) en dos divisiones distintas.
    donde = {}
    fugas = 0
    for nombre, ms in out.items():
        for m in ms:
            if m.instante is None:
                continue
            k = (m.caballo, m.toma, m.instante)
            if donde.setdefault(k, nombre) != nombre:
                fugas += 1
    if fugas:
        raise AssertionError(f"{fugas} instantes repartidos entre dos divisiones: la división tiene fugas")

    for nombre, ms in out.items():
        inf[nombre] = {"imagenes": len(ms), "caballos": sorted({m.caballo for m in ms}),
                       "por_fuente": dict(Counter(m.fuente for m in ms)), "cobertura": cobertura(ms)}
    return out, inf


# ----------------------------------------------------------------------------- persistencia

def guardar_division(path: str | Path, division: dict[str, list[Muestra]]) -> Path:
    """Lista de imágenes de cada parte (fuente, carpeta, imagen, caballo, toma). Es la división de verdad: la
    evaluación la vuelve a leer en vez de recalcularla, así nada puede cambiarla entre pasos."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    d = {parte: [[m.fuente, m.carpeta, m.imagen, m.caballo, m.toma] for m in ms] for parte, ms in division.items()}
    path.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    return path


def cargar_division(path: str | Path, muestras: list[Muestra]) -> dict[str, list[Muestra]]:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    por_clave = {(m.fuente, m.carpeta, m.imagen): m for m in muestras}
    out, faltan = {}, 0
    for parte, filas in d.items():
        out[parte] = []
        for f in filas:
            m = por_clave.get((f[0], f[1], f[2]))
            if m is None:
                faltan += 1
            else:
                out[parte].append(m)
    if faltan:
        raise FileNotFoundError(f"{faltan} imágenes de la división ya no están en las fuentes")
    return out
