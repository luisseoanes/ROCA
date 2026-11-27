"""Elige qué frames de una sesión merece la pena etiquetar a mano (aprendizaje activo).

Puntúa cada frame por desacuerdo entre cámaras, puntos sin 3D, error de reproyección y saltos temporales
(roca/multiview.frame_scores) y elige un conjunto diverso: posturas distintas, separados en el tiempo y
una parte al azar (en la literatura, el muestreo aleatorio es una base difícil de batir).

    python scripts/select_frames.py sesion/session.json --n 40 --out sesion/seleccion.json
    python scripts/label_tool.py prepare sesion/session.json --selection sesion/seleccion.json --out etiquetado/sesion1

Con una sesión de PFERD, --eval comprueba que la puntuación apunta a donde el detector falla de verdad
(correlación con el error 2D real del detector) y cuánto peor es el detector en los frames elegidos.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np  # noqa: E402

from roca.data.multiview import frame_scores, pose_features, select_frames  # noqa: E402
from roca.offline.session import load_session, reconstruct  # noqa: E402
from roca.core.skeleton import HORSE_KP, RIDER_KP, hidx  # noqa: E402

NH = len(HORSE_KP)
JOINTS = {"horse": slice(0, NH), "rider": slice(NH, NH + len(RIDER_KP)), "all": slice(0, NH + len(RIDER_KP))}


def detector_error(recon: dict, gt: list[np.ndarray]) -> np.ndarray:
    """Error 2D real medio del detector por frame (px, sin distorsión), contando un punto no detectado como 50 px."""
    from roca.core.calibration import undistort_points

    errs = []
    for c, g in enumerate(gt):
        cam, D = recon["rig"][c], recon["dists"][c]
        gu = undistort_points(g, cam.K, D)
        det = recon["uv"][c][:, :NH]
        e = np.linalg.norm(det - gu, axis=-1)
        has_gt = np.isfinite(gu[..., 0])
        e = np.where(has_gt & np.isnan(det[..., 0]), 50.0, np.minimum(e, 50.0))
        e[~has_gt] = np.nan
        errs.append(e)
    with np.errstate(invalid="ignore"):
        return np.nanmean(np.concatenate(errs, axis=1), axis=1)


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    ra = np.argsort(np.argsort(a[ok]))
    rb = np.argsort(np.argsort(b[ok]))
    return float(np.corrcoef(ra, rb)[0, 1]) if ok.sum() > 2 else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session")
    ap.add_argument("--n", type=int, default=40, help="frames a elegir (cada uno se etiqueta en 2 vistas y se proyecta al resto)")
    ap.add_argument("--joints", choices=list(JOINTS), default="all")
    ap.add_argument("--min-gap-s", type=float, default=0.5, help="separación mínima entre frames elegidos")
    ap.add_argument("--diversity", type=float, default=0.5, help="0 = sólo dificultad, 1 = sólo variedad de posturas")
    ap.add_argument("--random-frac", type=float, default=0.2, help="fracción elegida al azar")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", help="JSON con la selección (lo usa label_tool.py prepare)")
    ap.add_argument("--eval", action="store_true", help="sesión de PFERD: comparar con el error real del detector")
    a = ap.parse_args()

    cfg = load_session(a.session)
    recon = reconstruct(cfg)
    thr = float(cfg.get("thr_px", 12.0))
    sc = frame_scores(recon, JOINTS[a.joints], thr)
    feats = pose_features(recon["rec"]["X"][:, :NH], hidx("withers"), hidx("croup"))
    valid = ~np.isnan(recon["rec"]["X"][:, hidx("withers"), 0])  # frames con caballo
    gap = max(1, int(a.min_gap_s * recon["fps"]))
    picks = select_frames(sc["score"], feats, a.n, gap, a.diversity, a.random_frac, valid, a.seed)

    s = sc["score"]
    print(f"\n{len(picks)} frames elegidos de {len(s)} · dificultad media {np.mean(s[picks]):.2f} frente a {np.nanmean(s):.2f} del total")
    for k in ("disagreement", "missing", "reproj", "jump", "uncertainty"):
        if k in sc:
            print(f"  {k:13s} elegidos {np.mean(sc[k][picks]):.2f} · total {np.nanmean(sc[k]):.2f}")

    res = {"session": str(Path(cfg["_path"]).resolve()), "joints": a.joints, "fps": recon["fps"],
           # frame de la línea de tiempo de la sesión (lo que espera label_tool.py), no la posición en el array:
           # sólo coinciden si la sesión empieza en el frame 0
           "frames": [int(recon["frames"][i]) for i in picks],
           "per_camera": {c["name"]: [int(recon["per_cam_frames"][k][i]) for i in picks] for k, c in enumerate(cfg["cameras"])},
           "scores": [round(float(s[i]), 3) for i in picks]}

    if a.eval:
        from roca.data.pferd import session_gt_2d
        gt = session_gt_2d(cfg["_path"], recon["per_cam_frames"])
        if gt is None:
            print("  --eval: la sesión no es de PFERD")
        else:
            err = detector_error(recon, gt)
            rho = spearman(s, err)
            rng = np.random.default_rng(a.seed)
            rand = rng.choice(np.where(valid)[0], size=min(len(picks), valid.sum()), replace=False)
            print(f"  Frente a PFERD: correlación (Spearman) dificultad-error real {rho:.2f}")
            print(f"  Error real del detector: elegidos {np.nanmean(err[picks]):.1f} px · al azar {np.nanmean(err[rand]):.1f} px · "
                  f"media {np.nanmean(err):.1f} px")
            res["eval"] = {"spearman": round(rho, 3), "err_selected_px": round(float(np.nanmean(err[picks])), 2),
                           "err_random_px": round(float(np.nanmean(err[rand])), 2), "err_mean_px": round(float(np.nanmean(err)), 2)}
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"-> {a.out}")


if __name__ == "__main__":
    main()
