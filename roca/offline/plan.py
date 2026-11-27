"""Plan de entrenamiento del informe (ESPEC_AMATEUR §4): qué trabajar después de la clase.

Las 3 prioridades de la sesión, por puntos recuperables (las oportunidades de `advice.opportunities`, que salen de la
misma nota que se muestra). En una sesión libre no hay nota ni puntos: las prioridades salen de los avisos dados en
vivo, por número de avisos. Para cada una:
  * qué se avisó en vivo (frases y cuántas veces) y cuántas veces se corrigió (refuerzos «Bien» que confirman esa
    corrección: `evidence["corrige"]` del refuerzo);
  * qué ejercicios hacer (`advice.CATS[...]["drills"]`);
  * la evolución frente a las sesiones anteriores del mismo binomio (mismo jinete y caballo en session.json), leída
    de los `resumen_sesion.json` que deja cada informe en su `work/`.

Los avisos se agrupan con las áreas del catálogo en vivo (`roca.live.catalog.AREAS`) y se llevan a las categorías
de `advice.CATS`, para que el aviso en la pista y el informe hablen de lo mismo.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

from .advice import CATS

ROOT = Path(__file__).resolve().parents[2]
SUMMARY_NAME = "resumen_sesion.json"
N_PRIORIDADES = 3
# Dónde se buscan los resúmenes, relativo a cada raíz (VERIFICACION V8): el `work*/` de cada sesión y la salida de
# run_live (`live_*/`, con su grabación y su `work/` en modo cámaras). Patrones fijos, sin rglob: sesiones/ tiene
# gigas de vídeo y no se recorre entero en cada informe.
HISTORY_GLOBS = (
    f"*/work*/{SUMMARY_NAME}",                  # sesiones/<sesión>/work*/
    f"*/live_*/{SUMMARY_NAME}",                 # sesiones/<sesión>/live_<fecha>/
    f"*/live_*/*/{SUMMARY_NAME}",               # sesiones/<sesión>/live_<fecha>/work/
    f"*/live_*/*/work*/{SUMMARY_NAME}",         # sesiones/<sesión>/live_<fecha>/grabacion/work/
    f"live_*/*/work*/{SUMMARY_NAME}",           # sesiones/live_<fecha>/grabacion/work/ (cámaras sin sesión)
)

# área del catálogo en vivo -> categoría de advice.CATS (None: no entra en el plan; la seguridad va aparte)
AREA_A_CAT = {
    "aire": "aires", "ritmo": "impulsion", "figura": "geometria", "rectitud": "geometria",
    "incurvacion": "geometria", "tronco": "jinete", "mirada": "jinete", "pierna": "jinete", "manos": "jinete",
    "asiento": "jinete", "contacto": "contacto", "seguridad": None, "refuerzo": None,
}


def _areas() -> dict[str, str]:
    try:
        from ..live.catalog import AREAS
        return AREAS
    except Exception:  # noqa: BLE001 - sin el catálogo en vivo el plan sigue saliendo, sin agrupar avisos
        return {}


def cue_category(key: str, category: str | None = None) -> str | None:
    """Categoría de `advice.CATS` de una frase del catálogo en vivo."""
    area = _areas().get(key)
    if area is not None:
        return AREA_A_CAT.get(area)
    return {"aire": "aires", "figura": "geometria", "jinete": "jinete", "caballo": "contacto"}.get(category or "")


def _norm(s) -> str:
    return " ".join(str(s or "").split()).casefold()


def session_summary(report: dict, cues: list[dict]) -> dict:
    """Resumen de una sesión para la evolución del binomio (se guarda como work/resumen_sesion.json)."""
    meta = report.get("meta", {})
    sc = report.get("score", {})
    pts = {o["cat"]: o["points"] for o in report.get("opportunities", [])}
    avisos, refuerzos = {}, {}
    for c in cues:
        if c.get("tipo") == "refuerzo":
            cat = cue_category(c.get("corrige") or "", None)
            if cat:
                refuerzos[cat] = refuerzos.get(cat, 0) + 1
            continue
        cat = cue_category(c.get("key", ""), c.get("category"))
        if cat:
            avisos[cat] = avisos.get(cat, 0) + 1
    return {"fecha": meta.get("fecha_sesion") or meta.get("generated"), "sesion": meta.get("session_path"),
            "rider": meta.get("rider"), "horse": meta.get("horse"), "categoria": meta.get("categoria"),
            "libre": bool(meta.get("free")), "percent": sc.get("percent"),
            "duracion_min": round((meta.get("duration_s") or 0) / 60, 2),
            "puntos_por_area": pts, "avisos_por_area": avisos, "refuerzos_por_area": refuerzos}


def find_history(rider: str | None, horse: str | None, roots: list[Path] | None = None,
                 exclude: Path | None = None) -> list[dict]:
    """Resúmenes de sesiones anteriores del mismo binomio (jinete y caballo iguales, sin mayúsculas ni espacios de
    más), ordenados por fecha. Sin nombres no se puede saber si es el mismo binomio: lista vacía."""
    if not _norm(rider) or not _norm(horse):
        return []
    roots = roots or [ROOT / "sesiones"]
    seen, out = set(), []
    for r in roots:
        r = Path(r)
        if not r.is_dir():
            continue
        for p in sorted({q for g in HISTORY_GLOBS for q in r.glob(g)}):
            p = p.resolve()
            if p in seen or (exclude is not None and p == Path(exclude).resolve()):
                continue
            seen.add(p)
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if _norm(d.get("rider")) == _norm(rider) and _norm(d.get("horse")) == _norm(horse):
                out.append({**d, "_path": str(p)})
    return sorted(out, key=lambda d: str(d.get("fecha") or ""))


def _trend(prev: list[float], now: float | None, lower_is_better: bool = True) -> str | None:
    if now is None or not prev:
        return None
    ref = sum(prev) / len(prev)
    tol = max(0.15 * abs(ref), 0.25)
    if abs(now - ref) <= tol:
        return "igual"
    better = now < ref if lower_is_better else now > ref
    return "mejora" if better else "empeora"


def training_plan(report: dict, cues: list[dict], history: list[dict] | None = None) -> dict:
    """Plan de entrenamiento: {"prioridades": [...], "fuente": "puntos"|"avisos"|None, "historial": n, "nota"}."""
    history = history or []
    opps = [o for o in report.get("opportunities", []) if o.get("points", 0) > 0 and o.get("cat") in CATS]
    by_cat: dict[str, dict] = {}
    for c in cues:
        if c.get("tipo") == "refuerzo":
            cat = cue_category(c.get("corrige") or "", None)
            if cat:
                by_cat.setdefault(cat, {"avisos": {}, "refuerzos": 0})["refuerzos"] += 1
            continue
        cat = cue_category(c.get("key", ""), c.get("category"))
        if not cat:
            continue
        a = by_cat.setdefault(cat, {"avisos": {}, "refuerzos": 0})["avisos"]
        e = a.setdefault(c.get("key"), {"key": c.get("key"), "text": c.get("text"), "n": 0, "t": []})
        e["n"] += 1
        e["t"].append(c.get("t"))
    if opps:
        ranked = [(o["cat"], o["points"], o) for o in opps]
        fuente = "puntos"
    else:
        ranked = sorted(((cat, None, None) for cat, v in by_cat.items() if v["avisos"] and cat in CATS),
                        key=lambda r: -sum(e["n"] for e in by_cat[r[0]]["avisos"].values()))
        fuente = "avisos" if ranked else None
    dur_min = max((report.get("meta", {}).get("duration_s") or 0) / 60, 1e-6)
    prios = []
    for cat, pts, opp in ranked[:N_PRIORIDADES]:
        info = CATS[cat]
        v = by_cat.get(cat, {"avisos": {}, "refuerzos": 0})
        n_av = sum(e["n"] for e in v["avisos"].values())
        evo = [{"fecha": h.get("fecha"), "puntos": (h.get("puntos_por_area") or {}).get(cat),
                "avisos_min": round((h.get("avisos_por_area") or {}).get(cat, 0) / max(h.get("duracion_min") or 0, 1e-6), 2)
                if h.get("duracion_min") else None, "percent": h.get("percent")} for h in history]
        if pts is not None:
            tend = _trend([e["puntos"] for e in evo if e["puntos"] is not None], pts)
        else:
            tend = _trend([e["avisos_min"] for e in evo if e["avisos_min"] is not None], round(n_av / dur_min, 2))
        prios.append({
            "cat": cat, "title": info["title"], "points": pts, "why": info["why"], "drills": info["drills"][:3],
            "items": (opp or {}).get("items", [])[:3],
            "avisos": sorted(v["avisos"].values(), key=lambda e: -e["n"]), "n_avisos": n_av,
            "n_refuerzos": v["refuerzos"], "avisos_min": round(n_av / dur_min, 2),
            "evolucion": evo, "tendencia": tend,
        })
    rider, horse = report.get("meta", {}).get("rider"), report.get("meta", {}).get("horse")
    if not (_norm(rider) and _norm(horse)):
        nota = "Sin nombre de jinete y caballo en session.json: no se puede comparar con sesiones anteriores."
    elif not history:
        nota = "Primera sesión registrada de este binomio: la evolución saldrá a partir de la próxima."
    else:
        nota = f"Comparado con {len(history)} sesión(es) anterior(es) del mismo binomio."
    return {"prioridades": prios, "fuente": fuente, "historial": len(history), "nota": nota}


def write_summary(work_dir: str | Path, report: dict, cues: list[dict]) -> Path | None:
    """Guarda work/resumen_sesion.json (para la evolución de las próximas sesiones). Es el único fichero que escribe,
    no crea carpetas y solo sustituye un resumen_sesion.json anterior suyo (con "guardado"): cualquier otro fichero
    con ese nombre se deja como está (VERIFICACION V8; sesiones/ son datos)."""
    if not work_dir or not Path(work_dir).is_dir():
        return None
    p = Path(work_dir) / SUMMARY_NAME
    if p.exists() or p.is_symlink():
        try:
            prev = json.loads(p.read_text(encoding="utf-8")) if p.is_file() and not p.is_symlink() else None
        except (OSError, ValueError):
            prev = None
        if not (isinstance(prev, dict) and "guardado" in prev):
            return None
    d = session_summary(report, cues)
    d["guardado"] = dt.datetime.now().isoformat(timespec="seconds")
    p.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    return p
