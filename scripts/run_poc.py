"""Ejecuta el proof of concept completo y genera los datos de la web.

Uso:
    python scripts/run_poc.py                 # binomio de demostración (con errores)
    python scripts/run_poc.py --profile ideal # ejecución de referencia
    python scripts/run_poc.py --cams 8 --seed 3
    python scripts/run_poc.py --categoria alevines   # la reprise de alevines (antes, la única)
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from roca.offline.pipeline import run_poc  # noqa: E402
from roca.offline.protocol import DEMO_PROFILE, IDEAL_PROFILE  # noqa: E402
from roca.offline.report import write_web_data  # noqa: E402
from roca.reglas import CATEGORIA_POR_DEFECTO  # noqa: E402
from roca.reglas.hojas import senior_iniciados as SI  # noqa: E402


def avisos_en_vivo(out: dict, categoria: str) -> tuple[list[dict], dict]:
    """El recorrido simulado por el modo en vivo de verdad: detecciones 2D de cada cámara → `Fusion` (Kalman causal,
    sin mirar al futuro) → `Coach`. Son los avisos que habría oído el jinete, en el instante en que los habría oído;
    el informe los pinta en la línea de tiempo y la web puede decirlos («Escuchar avisos»)."""
    import time

    from roca.live.coach import Coach
    from roca.live.contracts import N_H, Detection2D
    from roca.live.fusion import Fusion

    uv, fps = out["uv"], out["fps"]
    C, F = uv.shape[:2]
    fusion = Fusion(out["rig"], [None] * C, fps)
    coach = Coach(fps, categoria=categoria)
    conf = np.where(np.isfinite(uv[..., 0]), 0.9, 0.0)
    emitidos, t_fusion, t_coach = [], [], []
    for f in range(F):
        t = f / fps
        dets = [Detection2D(cam=c, index=f, t=t, t_wall=0.0, horse_kp=uv[c, f, :N_H], horse_conf=conf[c, f, :N_H],
                            rider_kp=uv[c, f, N_H:], rider_conf=conf[c, f, N_H:]) for c in range(C)]
        t0 = time.perf_counter()
        st = fusion.update(dets)
        t1 = time.perf_counter()
        for cue in coach.update(st) or []:
            ev = cue.evidence or {}
            e = {"t": round(float(cue.t), 2), "key": cue.key, "text": cue.text, "category": cue.category,
                 "priority": int(cue.priority), "tipo": ev.get("tipo", "aviso")}
            if e["tipo"] == "refuerzo" and ev.get("corrige"):
                e["corrige"] = ev["corrige"]
            emitidos.append(e)
        t_coach.append(time.perf_counter() - t1)
        t_fusion.append(t1 - t0)
    n_ref = sum(e["tipo"] == "refuerzo" for e in emitidos)
    resumen = {"avisos": len(emitidos) - n_ref, "refuerzos": n_ref, "min": round(F / fps / 60, 1),
               "fusion_ms_p50": round(float(np.median(t_fusion)) * 1e3, 2),
               "coach_ms_p50": round(float(np.median(t_coach)) * 1e3, 2)}
    return emitidos, resumen


def main():
    ap = argparse.ArgumentParser(description="ROCA PoC: captura 3D sintética -> análisis -> puntuación -> web")
    ap.add_argument("--profile", choices=["demo", "ideal"], default="demo")
    ap.add_argument("--cams", type=int, default=6, choices=range(4, 9))
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--web", default=str(ROOT / "web"))
    ap.add_argument("--categoria", choices=["senior_iniciados", "alevines"], default=CATEGORIA_POR_DEFECTO,
                    help="hoja de la reprise simulada y analizada (por defecto, senior iniciados)")
    ap.add_argument("--sin-avisos", action="store_true",
                    help="no pasar el recorrido por el modo en vivo (Fusion + Coach) para los avisos del informe")
    args = ap.parse_args()

    if args.categoria == "alevines":
        perfiles = {"demo": DEMO_PROFILE, "ideal": IDEAL_PROFILE}
    else:
        perfiles = {"demo": SI.DEMO_PROFILE, "ideal": SI.IDEAL_PROFILE}
    profile = perfiles[args.profile]
    out = run_poc(profile, seed=args.seed, n_cams=args.cams, categoria=args.categoria)
    meta = {"rider": "Binomio de demostración" if args.profile == "demo" else "Binomio de referencia (ideal)",
            "profile": args.profile, "seed": args.seed, "categoria": args.categoria}
    cues = None
    if not args.sin_avisos:
        cues, res = avisos_en_vivo(out, args.categoria)
        meta["avisos_en_vivo"] = res
        print(f"[en vivo] {res['avisos']} avisos y {res['refuerzos']} refuerzos en {res['min']} min "
              f"(fusión {res['fusion_ms_p50']} ms, avisos {res['coach_ms_p50']} ms por instante)")
    p1, p2 = write_web_data(out, args.web, meta, cues)
    print(f"\nDatos web: {p1} ({p1.stat().st_size / 1e6:.1f} MB), {p2} ({p2.stat().st_size / 1e6:.1f} MB)")
    print(f"Abre {Path(args.web) / 'index.html'} en el navegador.")


if __name__ == "__main__":
    main()
