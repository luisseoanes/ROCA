"""Evaluación del modelo que se entrega (el ONNX), en imágenes que el entrenamiento no ha visto.

Métricas, y por qué cada una:
  * **error en píxeles** (mediana, media, p90) por punto y global: lo que entiende cualquiera;
  * **NME** (error / diagonal de la caja del caballo) y **PCK@α** (fracción de puntos a menos de α·diagonal):
    independientes del tamaño del caballo en la imagen, comparables entre PFERD (caballo lejos) y la pista;
  * **en el punto de trabajo de ROCA** (confianza ≥ `conf_minima`, la que usa la fusión para dar un punto por
    bueno): cuántos puntos se aceptan y cuántos de los aceptados están mal (**falsos confiados**). Un punto mal
    con confianza alta es lo peor para ROCA: entra en la triangulación y en los avisos;
  * **calibración** (AUROC de la confianza para separar puntos bien y mal): si la confianza no sirve para filtrar,
    la fusión no puede descartar los errores;
  * **intervalos de confianza** por bootstrap de imágenes, y comparación **pareada** con el modelo de referencia
    (SuperAnimal sin ajustar) en las mismas imágenes y los mismos puntos. Sin intervalo, «2 px mejor» con 40
    imágenes puede ser ruido.

La caja de cada imagen sale de sus puntos etiquetados más `margen_caja_px`, como en el entrenamiento de
DeepLabCut: se mide la pose, no el detector de cajas (en vivo la caja la da el seguimiento).
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from ..core.skeleton import HORSE_KP
from ..detectors.base import apply_mapping
from ..detectors.onnx_pose import ModeloPoseOnnx, caja_de_puntos
from .datos import Muestra


def _leer_rgb(path):
    import cv2

    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def predecir(modelo: ModeloPoseOnnx, muestras: list[Muestra], margen_px: float = 20.0) -> tuple[np.ndarray, np.ndarray]:
    """-> kp (N,26,2) y conf (N,26) en el orden de HORSE_KP (con el mapeo del modelo si lo tiene)."""
    nombres = modelo.nombres or list(HORSE_KP)
    mapping = modelo.meta.get("mapping") or {n: n for n in HORSE_KP if n in nombres}
    kp = np.full((len(muestras), len(HORSE_KP), 2), np.nan)
    cf = np.zeros((len(muestras), len(HORSE_KP)))
    for i, m in enumerate(muestras):
        img = _leer_rgb(m.ruta)
        caja = caja_de_puntos(m.kp, margen_px, img.shape[1], img.shape[0])
        if caja is None:
            continue
        r = modelo.predecir(img, caja)
        k, c = apply_mapping(nombres, r[None, :, :2], r[None, :, 2], mapping, HORSE_KP)
        kp[i], cf[i] = k[0], c[0]
    return kp, cf


def _auroc(puntuacion: np.ndarray, positivo: np.ndarray) -> float | None:
    """AUROC por rangos (Mann-Whitney). None si solo hay una clase."""
    pos, neg = puntuacion[positivo], puntuacion[~positivo]
    if len(pos) == 0 or len(neg) == 0:
        return None
    from scipy.stats import rankdata

    r = rankdata(np.concatenate([pos, neg]))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def _bootstrap(valores_por_imagen: list[np.ndarray], estad, n: int, rng) -> tuple[float, float]:
    if not valores_por_imagen:
        return (float("nan"), float("nan"))
    idx = np.arange(len(valores_por_imagen))
    res = []
    for _ in range(n):
        s = rng.choice(idx, len(idx))
        v = np.concatenate([valores_por_imagen[i] for i in s])
        if len(v):
            res.append(estad(v))
    return (float(np.percentile(res, 2.5)), float(np.percentile(res, 97.5))) if res else (float("nan"),) * 2


def metricas(muestras: list[Muestra], kp: np.ndarray, cf: np.ndarray, pck_alfa=(0.05, 0.1), conf_minima: float = 0.4,
             n_boot: int = 1000, semilla: int = 0) -> dict:
    gt = np.stack([m.kp for m in muestras]) if muestras else np.zeros((0, len(HORSE_KP), 2))
    etiq = np.isfinite(gt[..., 0])
    err = np.linalg.norm(kp - gt, axis=-1)                      # NaN si falta la predicción o la etiqueta
    diag = np.array([np.hypot(*np.ptp(m.kp[np.isfinite(m.kp[:, 0])], axis=0)) if m.n_puntos >= 2 else np.nan
                     for m in muestras])
    rel = err / diag[:, None]
    sin_pred = etiq & ~np.isfinite(err)
    rel_f = np.where(sin_pred, np.inf, rel)                     # sin predicción cuenta como fallo en el PCK
    e = err[etiq & np.isfinite(err)]
    out = {"imagenes": len(muestras), "puntos_etiquetados": int(etiq.sum()),
           "mediana_px": float(np.median(e)) if len(e) else None, "media_px": float(np.mean(e)) if len(e) else None,
           "p90_px": float(np.percentile(e, 90)) if len(e) else None,
           "nme": float(np.nanmean(rel[etiq])) if etiq.any() else None}
    for a in pck_alfa:
        out[f"pck_{a:g}"] = float(np.mean(rel_f[etiq] <= a)) if etiq.any() else None

    conf_ok = etiq & (cf >= conf_minima) & np.isfinite(err)
    bien = rel <= 0.1
    out["punto_de_trabajo"] = {
        "conf_minima": conf_minima,
        "aceptados": float(conf_ok.sum() / max(1, etiq.sum())),
        "mediana_px_aceptados": float(np.median(err[conf_ok])) if conf_ok.any() else None,
        "falsos_confiados": float(np.mean(~bien[conf_ok])) if conf_ok.any() else None,
    }
    val = etiq & np.isfinite(err)
    out["auroc_confianza"] = _auroc(cf[val], bien[val]) if val.any() else None

    rng = np.random.default_rng(semilla)
    por_img = [err[i][val[i]] for i in range(len(muestras))]
    out["ic95_mediana_px"] = _bootstrap(por_img, np.median, n_boot, rng)

    out["por_punto"] = {}
    for j, n in enumerate(HORSE_KP):
        v = val[:, j]
        out["por_punto"][n] = {"n": int(etiq[:, j].sum()),
                               "mediana_px": float(np.median(err[v, j])) if v.any() else None,
                               "pck_0.1": float(np.mean(rel_f[etiq[:, j], j] <= 0.1)) if etiq[:, j].any() else None}
    for clave in ("fuente", "caballo"):
        grupos = defaultdict(list)
        for i, m in enumerate(muestras):
            grupos[getattr(m, clave)].append(i)
        out[f"por_{clave}"] = {g: {"imagenes": len(ix),
                                   "mediana_px": float(np.median(np.concatenate([por_img[i] for i in ix])))
                                   if any(len(por_img[i]) for i in ix) else None,
                                   "pck_0.1": float(np.mean(rel_f[ix][etiq[ix]] <= 0.1)) if etiq[ix].any() else None}
                               for g, ix in sorted(grupos.items())}
    return out


def comparar(muestras: list[Muestra], kp_a: np.ndarray, kp_b: np.ndarray, n_boot: int = 2000, semilla: int = 0) -> dict:
    """Modelo A frente a B, pareado: por imagen, error medio de A menos el de B en los puntos que los dos predicen.
    Negativo = A mejor. Veredicto con el IC 95 %: `mejor` si todo el intervalo es < 0, `peor` si es > 0."""
    gt = np.stack([m.kp for m in muestras])
    ea, eb = np.linalg.norm(kp_a - gt, axis=-1), np.linalg.norm(kp_b - gt, axis=-1)
    comun = np.isfinite(ea) & np.isfinite(eb)
    dif = np.array([ea[i][comun[i]].mean() - eb[i][comun[i]].mean() for i in range(len(muestras)) if comun[i].any()])
    if len(dif) == 0:
        return {"imagenes": 0, "veredicto": "sin_datos"}
    rng = np.random.default_rng(semilla)
    boot = [rng.choice(dif, len(dif)).mean() for _ in range(n_boot)]
    lo, hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
    puntos = [HORSE_KP[j] for j in range(len(HORSE_KP)) if comun[:, j].any()]
    return {"imagenes": int(len(dif)), "puntos_comunes": puntos, "diferencia_media_px": float(dif.mean()),
            "ic95_px": [lo, hi], "veredicto": "mejor" if hi < 0 else ("peor" if lo > 0 else "empate")}


def evaluar(modelo: ModeloPoseOnnx, muestras: list[Muestra], cfg_eval: dict, base: ModeloPoseOnnx | None = None,
            n_boot: int = 1000, semilla: int = 0) -> dict:
    """Evaluación completa de un conjunto, con referencia opcional y veredicto de aceptación."""
    margen = float(cfg_eval.get("margen_caja_px", 20))
    kp, cf = predecir(modelo, muestras, margen)
    res = {"modelo": metricas(muestras, kp, cf, cfg_eval.get("pck_alfa", (0.05, 0.1)), cfg_eval.get("conf_minima", 0.4),
                              n_boot, semilla)}
    if base is not None:
        kb, cb = predecir(base, muestras, margen)
        res["base"] = metricas(muestras, kb, cb, cfg_eval.get("pck_alfa", (0.05, 0.1)), cfg_eval.get("conf_minima", 0.4),
                               n_boot, semilla)
        res["base"]["nombre"] = base.meta.get("nombre", base.path.name)
        res["comparacion"] = comparar(muestras, kp, kb, semilla=semilla)
    res["aceptacion"] = aceptar(res, cfg_eval.get("aceptacion", {}))
    return res


def aceptar(res: dict, criterios: dict) -> dict:
    motivos = []
    m = res["modelo"]
    tope = criterios.get("mediana_px_max")
    if tope is not None and (m["mediana_px"] is None or m["mediana_px"] > tope):
        motivos.append(f"mediana {m['mediana_px']} px > {tope} px")
    minimo = criterios.get("pck_0.1_min")
    if minimo is not None and (m.get("pck_0.1") is None or m["pck_0.1"] < minimo):
        motivos.append(f"PCK@0.1 {m.get('pck_0.1')} < {minimo}")
    if criterios.get("no_peor_que_base") and res.get("comparacion", {}).get("veredicto") == "peor":
        c = res["comparacion"]
        motivos.append(f"peor que la referencia: {c['diferencia_media_px']:+.2f} px (IC95 {c['ic95_px'][0]:+.2f} a "
                       f"{c['ic95_px'][1]:+.2f})")
    return {"aceptado": not motivos, "motivos": motivos}


# ----------------------------------------------------------------------------- informe legible

def _f(x, d=1, suf=""):
    return "—" if x is None else f"{x:.{d}f}{suf}"


def informe_md(titulo: str, resultados: dict[str, dict], licencia: dict | None = None) -> str:
    """Informe en Markdown para el usuario: lo que dice cada número y si el modelo se acepta."""
    L = [f"# {titulo}", ""]
    if licencia:
        L += [f"**Licencia del modelo: {licencia.get('estado')}**", ""]
        L += [f"- {m}" for m in licencia.get("motivos", [])] + [""]
    for conjunto, res in resultados.items():
        m = res["modelo"]
        L += [f"## {conjunto} ({m['imagenes']} imágenes, {m['puntos_etiquetados']} puntos)", ""]
        cab = "| | Modelo |" + (" Referencia |" if "base" in res else "")
        L += [cab, "|---|---|" + ("---|" if "base" in res else "")]
        filas = [("Error mediano (px)", "mediana_px", 1, ""), ("Error p90 (px)", "p90_px", 1, ""),
                 ("NME (error / diagonal)", "nme", 3, ""), ("PCK@0,05", "pck_0.05", 3, ""), ("PCK@0,1", "pck_0.1", 3, "")]
        for nom, k, d, s in filas:
            L.append(f"| {nom} | {_f(m.get(k), d, s)} |" + (f" {_f(res['base'].get(k), d, s)} |" if "base" in res else ""))
        pt = m["punto_de_trabajo"]
        L.append(f"| Puntos aceptados (conf ≥ {pt['conf_minima']}) | {_f(pt['aceptados'], 3)} |"
                 + (f" {_f(res['base']['punto_de_trabajo']['aceptados'], 3)} |" if "base" in res else ""))
        L.append(f"| Falsos confiados (aceptados a > 0,1·diag) | {_f(pt['falsos_confiados'], 3)} |"
                 + (f" {_f(res['base']['punto_de_trabajo']['falsos_confiados'], 3)} |" if "base" in res else ""))
        L.append(f"| AUROC de la confianza | {_f(m['auroc_confianza'], 3)} |"
                 + (f" {_f(res['base']['auroc_confianza'], 3)} |" if "base" in res else ""))
        lo, hi = m["ic95_mediana_px"]
        L += ["", f"IC 95 % del error mediano: {_f(lo)}–{_f(hi)} px."]
        if "comparacion" in res:
            c = res["comparacion"]
            if c.get("imagenes"):
                L += [f"Frente a la referencia ({res['base'].get('nombre')}), en {c['imagenes']} imágenes y "
                      f"{len(c['puntos_comunes'])} puntos comunes: {c['diferencia_media_px']:+.2f} px de media "
                      f"(IC 95 % {c['ic95_px'][0]:+.2f} a {c['ic95_px'][1]:+.2f}): **{c['veredicto']}**."]
        ac = res["aceptacion"]
        L += ["", "**Aceptado.**" if ac["aceptado"] else "**No aceptado:** " + "; ".join(ac["motivos"]), ""]
        L += ["| Punto | n | Mediana (px) | PCK@0,1 |", "|---|---|---|---|"]
        for n, v in m["por_punto"].items():
            L.append(f"| {n} | {v['n']} | {_f(v['mediana_px'])} | {_f(v['pck_0.1'], 3)} |")
        if len(m["por_caballo"]) > 1:
            L += ["", "| Caballo | Imágenes | Mediana (px) | PCK@0,1 |", "|---|---|---|---|"]
            for n, v in m["por_caballo"].items():
                L.append(f"| {n} | {v['imagenes']} | {_f(v['mediana_px'])} | {_f(v['pck_0.1'], 3)} |")
        L.append("")
    return "\n".join(L)
