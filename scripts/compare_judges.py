"""Compara las notas de ROCA con las de los jueces en varias reprises (JSON exportados desde la pestaña
"Comparar con juez" del informe web, formato roca-judge-v1).

    python scripts/compare_judges.py datos/jueces/*.json [--out resumen.json]

Muestra:
  * acuerdo global ROCA-juez: diferencia media, sesgo, % de notas a ±0,5 y ±1, correlación;
  * sesgo por ejercicio (dónde ROCA puntúa sistemáticamente más alto o más bajo: lo que hay que recalibrar);
  * si una misma reprise tiene notas de varios jueces, el acuerdo ENTRE jueces, que es la referencia
    realista: ROCA no puede pedirse más acuerdo con un juez que el que tienen los jueces entre sí.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np


def load(paths: list[str]) -> list[dict]:
    out = []
    for p in paths:
        d = json.loads(Path(p).read_text(encoding="utf-8"))
        if d.get("format") != "roca-judge-v1":
            print(f"  (se ignora {p}: no es roca-judge-v1)")
            continue
        d["_file"] = Path(p).name
        out.append(d)
    return out


def pairs(d: dict) -> list[tuple[str, float, float]]:
    """[(clave, juez, roca)] de las notas que el juez rellenó."""
    res = []
    for kind in ("movements", "collective"):
        for k, j in (d.get(kind) or {}).items():
            r = (d.get("roca", {}).get(kind) or {}).get(k)
            if j is not None and r is not None:
                res.append((f"{'E' if kind == 'movements' else 'C'}{k}", float(j), float(r)))
    return res


def agreement(a: np.ndarray, b: np.ndarray) -> dict:
    d = b - a
    r = float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 and a.std() > 0 and b.std() > 0 else None
    return {"n": int(len(d)), "mae": round(float(np.abs(d).mean()), 2), "bias": round(float(d.mean()), 2),
            "within_05_pct": round(float((np.abs(d) <= 0.5).mean() * 100), 1),
            "within_1_pct": round(float((np.abs(d) <= 1).mean() * 100), 1), "r": None if r is None else round(r, 2)}


def session_id(d: dict) -> str:
    s = d.get("session", {})
    return f"{s.get('rider')} · {s.get('horse')} · {s.get('generated')}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", help="JSON con el resumen")
    a = ap.parse_args()
    data = load(a.files)
    if not data:
        raise SystemExit("No hay ficheros roca-judge-v1")

    allp = [(d, k, j, r) for d in data for k, j, r in pairs(d)]
    J = np.array([x[2] for x in allp])
    Rr = np.array([x[3] for x in allp])
    glob = agreement(J, Rr)
    print(f"\n{len(data)} hojas de juez, {len(allp)} notas")
    print(f"ROCA frente a juez: diferencia media {glob['mae']} · sesgo {glob['bias']:+} "
          f"({'ROCA más generoso' if glob['bias'] > 0 else 'ROCA más severo'}) · ±0,5: {glob['within_05_pct']}% · "
          f"±1: {glob['within_1_pct']}% · correlación {glob['r']}")

    pct = [(d.get("judge_percent"), d.get("roca", {}).get("percent")) for d in data]
    pct = [(j, r) for j, r in pct if j is not None and r is not None]
    if pct:
        dp = np.array([r - j for j, r in pct])
        print(f"Porcentaje final: diferencia media {np.abs(dp).mean():.2f} puntos, sesgo {dp.mean():+.2f} ({len(pct)} reprises completas)")

    by_key = defaultdict(list)
    for _, k, j, r in allp:
        by_key[k].append(r - j)
    rows = sorted(((k, float(np.mean(v)), len(v)) for k, v in by_key.items()), key=lambda x: -abs(x[1]))
    print("\nSesgo por ejercicio (ROCA − juez; E = ejercicio, C = nota de conjunto):")
    for k, b, n in rows:
        flag = "  <- recalibrar" if abs(b) >= 0.5 and n >= 3 else ""
        print(f"  {k:>4}  {b:+.2f}  (n={n}){flag}")

    # acuerdo entre jueces en las mismas reprises
    by_sess = defaultdict(list)
    for d in data:
        by_sess[session_id(d)].append(d)
    jj = []
    for ds in by_sess.values():
        for d1, d2 in combinations(ds, 2):
            m1 = {k: j for k, j, _ in pairs(d1)}
            m2 = {k: j for k, j, _ in pairs(d2)}
            jj += [(m1[k], m2[k]) for k in m1.keys() & m2.keys()]
    inter = None
    if jj:
        x = np.array(jj)
        inter = agreement(x[:, 0], x[:, 1])
        print(f"\nEntre jueces (misma reprise): diferencia media {inter['mae']} · ±0,5: {inter['within_05_pct']}% · "
              f"±1: {inter['within_1_pct']}% · correlación {inter['r']} ({inter['n']} pares de notas)")
        print("  Referencia: si ROCA se acerca a esta cifra, está al nivel de un juez más.")

    if a.out:
        res = {"global": glob, "by_key_bias": {k: {"bias": round(b, 2), "n": n} for k, b, n in rows},
               "inter_judge": inter, "files": [d["_file"] for d in data]}
        Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"\n-> {a.out}")


if __name__ == "__main__":
    main()
