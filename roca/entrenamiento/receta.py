"""Receta de entrenamiento: un fichero YAML que describe un entrenamiento entero y lo hace repetible.

Una receta fija la arquitectura, los pesos de partida, las fuentes de datos, la división, los hiperparámetros y los
aumentos. El orquestador (`training/entrenar_caballo.py`) no tiene más opciones que la receta y la carpeta de
salida: así, lo que se entrena en el otro PC es exactamente lo que dice un fichero versionado en git, y el paquete
del modelo guarda una copia.

Recetas de ejemplo en `training/recetas/`. Valores por defecto y su porqué en `POR_DEFECTO`.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

from .linaje import INICIOS

ARQUITECTURAS = {
    # arquitectura -> (tipo de salida, tipo de red de DeepLabCut). Todas top-down: el vivo ya da la caja.
    "hrnet_w32": ("heatmap", "top_down_hrnet_w32"),
    "hrnet_w48": ("heatmap", "top_down_hrnet_w48"),
    "resnet_50": ("heatmap", "top_down_resnet_50"),
    "rtmpose_s": ("simcc", "rtmpose_s"),
    "rtmpose_m": ("simcc", "rtmpose_m"),
    "rtmpose_x": ("simcc", "rtmpose_x"),
}
DETECTORES = ("fasterrcnn_mobilenet_v3_large_fpn", "fasterrcnn_resnet50_fpn_v2")

POR_DEFECTO: dict = {
    "semilla": 42,
    "modelo": {
        "arquitectura": "hrnet_w32",
        "inicio": "superanimal_quadruped",
        "paquete_inicio": None,
        # El detector de cajas solo se usa en el carril de después (DLCProjectHorse); en vivo la caja sale del
        # jinete y del caballo anterior. El MobileNet es ~4× más rápido que el ResNet-50 con cajas casi iguales
        # para un animal grande y solo.
        "detector": "fasterrcnn_mobilenet_v3_large_fpn",
        "entrada": [256, 256],
    },
    "datos": {
        "fuentes": [],
        # Menos de 8 de 26 puntos: suele ser un caballo cortado por el borde o tapado; enseña poco y mete ruido.
        "min_puntos": 8,
        "division": {
            "prueba_caballos": [],   # caballos enteros reservados para la prueba final: nunca se entrenan
            "validacion": 0.15,      # fracción de grupos de cada caballo de entrenamiento para elegir el snapshot
            "grupo": "auto",         # toma | bloque | auto (toma si el caballo tiene ≥ 3 tomas; si no, bloque)
            "bloque_s": 20.0,        # bloques temporales (todas las cámaras juntas) cuando no hay tomas bastantes
        },
    },
    "entrenamiento": {
        "epocas": 60,
        "lote": 8,
        # Ajuste fino: 1e-4 (DeepLabCut usa 5e-4 desde ImageNet). Bajadas ×0,1 al 75 % y al 90 % de las épocas.
        "lr": 1.0e-4,
        "hitos": [0.75, 0.9],
        "trabajadores": 4,
        "evaluar_cada": 5,
        "guardar_cada": 5,
        "max_snapshots": 5,
        "detector": {"epocas": 10, "lote": 4, "lr": 1.0e-4},
    },
    "aumentos": {
        # Volteo horizontal intercambiando izquierda y derecha: dobla los puntos de vista sin etiquetar más.
        "volteo": 0.5,
        "rotacion_deg": 20,
        "escala": [0.75, 1.25],
        "prob_afin": 0.7,
        # En vivo la caja sale del caballo anterior desplazado con la pelvis del jinete: nunca está centrada. El
        # modelo tiene que aguantar cajas desplazadas y de otro tamaño.
        "caja_desplazamiento": 0.15,
        "caja_escala": [0.8, 1.25],
        "prob_caja": 0.6,
        # Rectángulos que tapan partes: las piernas del jinete tapan el costado, la valla tapa los cascos.
        "oclusion": True,
        "desenfoque_movimiento": True,   # galope a 1/250 s o más lento en pista cubierta
        "ruido": 12.75,                  # ruido gaussiano (σ en niveles de gris): compresión de móvil
        "ecualizacion": False,
    },
    "evaluacion": {
        "pck_alfa": [0.05, 0.1],         # PCK con el umbral como fracción de la diagonal de la caja del caballo
        "conf_minima": 0.4,              # la que usa ROCA para dar un punto por bueno
        "margen_caja_px": 20,            # como en el entrenamiento de DeepLabCut (bbox_margin)
        # Criterios para dar el modelo por bueno (los comprueba `evaluar.py`; si no se cumplen, el paquete se hace
        # igual pero lleva `aceptado: false` y el motivo).
        "aceptacion": {"mediana_px_max": None, "pck_0.1_min": None, "no_peor_que_base": True},
    },
}


class ErrorReceta(ValueError):
    pass


def _mezclar(base: dict, encima: dict, ruta: str = "") -> dict:
    out = copy.deepcopy(base)
    for k, v in encima.items():
        if k not in base:
            raise ErrorReceta(f"clave desconocida en la receta: {ruta}{k}")
        if isinstance(base[k], dict) and isinstance(v, dict) and k != "aceptacion":
            out[k] = _mezclar(base[k], v, f"{ruta}{k}.")
        elif k == "aceptacion" and isinstance(v, dict):
            out[k] = {**base[k], **v}
        else:
            out[k] = v
    return out


def leer(ruta: str | Path) -> dict:
    """Lee y valida una receta (YAML o JSON). Las rutas relativas de las fuentes se resuelven desde la raíz del
    repositorio, no desde la carpeta de la receta: así una receta funciona igual en el Mac y en el PC."""
    ruta = Path(ruta)
    texto = ruta.read_text(encoding="utf-8")
    if ruta.suffix in (".yaml", ".yml"):
        try:
            import yaml
        except ImportError as e:  # pragma: no cover
            raise ErrorReceta("Falta PyYAML (pip install -e '.[dlc]')") from e
        crudo = yaml.safe_load(texto) or {}
    else:
        crudo = json.loads(texto)
    return validar(crudo, origen=str(ruta))


def validar(crudo: dict, origen: str = "<receta>") -> dict:
    if "nombre" not in crudo:
        raise ErrorReceta(f"{origen}: falta «nombre»")
    nombre, desc = crudo["nombre"], crudo.get("descripcion", "")
    resto = {k: v for k, v in crudo.items() if k not in ("nombre", "descripcion")}
    r = _mezclar(POR_DEFECTO, resto)
    r["nombre"], r["descripcion"] = str(nombre), str(desc)

    m = r["modelo"]
    if m["arquitectura"] not in ARQUITECTURAS:
        raise ErrorReceta(f"arquitectura desconocida: {m['arquitectura']} (válidas: {sorted(ARQUITECTURAS)})")
    if m["inicio"] not in (*INICIOS, "roca"):
        raise ErrorReceta(f"inicio desconocido: {m['inicio']} (válidos: {sorted(INICIOS)} o roca)")
    if m["inicio"] == "superanimal_quadruped" and m["arquitectura"] != "hrnet_w32":
        raise ErrorReceta("SuperAnimal-Quadruped solo trae pesos de hrnet_w32 en DeepLabCut 3.0")
    if m["inicio"] == "roca" and not m["paquete_inicio"]:
        raise ErrorReceta("con inicio: roca hay que dar modelo.paquete_inicio (paquete o carpeta del modelo anterior)")
    if m["detector"] not in DETECTORES:
        raise ErrorReceta(f"detector desconocido: {m['detector']} (válidos: {DETECTORES})")
    if len(m["entrada"]) != 2 or any(int(x) % 32 for x in m["entrada"]):
        raise ErrorReceta("modelo.entrada debe ser [ancho, alto], múltiplos de 32")

    d = r["datos"]
    if not d["fuentes"]:
        raise ErrorReceta("datos.fuentes está vacío")
    for f in d["fuentes"]:
        if "ruta" not in f:
            raise ErrorReceta("cada fuente necesita «ruta» (carpeta labeled-data/)")
        raras = set(f) - {"ruta", "repeticiones", "licencia", "motivo", "caballo", "nombre"}
        if raras:
            raise ErrorReceta(f"claves desconocidas en una fuente: {sorted(raras)}")
        if f.get("licencia"):
            from .linaje import LICENCIAS_DATOS

            if f["licencia"] not in LICENCIAS_DATOS:
                raise ErrorReceta(f"licencia desconocida «{f['licencia']}» (válidas: {sorted(LICENCIAS_DATOS)})")
        f.setdefault("repeticiones", 1)
        if int(f["repeticiones"]) < 1:
            raise ErrorReceta("repeticiones debe ser ≥ 1")
    div = d["division"]
    if not 0 <= float(div["validacion"]) < 0.5:
        raise ErrorReceta("datos.division.validacion debe estar en [0, 0,5)")
    if div["grupo"] not in ("toma", "bloque", "auto"):
        raise ErrorReceta("datos.division.grupo: toma | bloque | auto")

    e = r["entrenamiento"]
    if not all(0 < h < 1 for h in e["hitos"]) or sorted(e["hitos"]) != list(e["hitos"]):
        raise ErrorReceta("entrenamiento.hitos: fracciones crecientes entre 0 y 1")
    for k in ("epocas", "lote", "evaluar_cada", "guardar_cada"):
        if int(e[k]) < 1:
            raise ErrorReceta(f"entrenamiento.{k} debe ser ≥ 1")
    return r


def tipo_salida(receta: dict) -> str:
    return ARQUITECTURAS[receta["modelo"]["arquitectura"]][0]


def red_dlc(receta: dict) -> str:
    return ARQUITECTURAS[receta["modelo"]["arquitectura"]][1]


def hitos_en_epocas(epocas: int, hitos: list[float]) -> list[int]:
    """Épocas en las que baja el lr (fracciones de `hitos` sobre `epocas`): nunca la 0 ni repetidas, y ≤ épocas."""
    out = []
    for h in hitos:
        ep = min(int(epocas), max(1, round(h * int(epocas))))
        if not out or ep > out[-1]:
            out.append(ep)
    return out
