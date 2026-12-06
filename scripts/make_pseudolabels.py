"""Pseudo-etiquetas multivista: convierte una sesión ya detectada en datos de entrenamiento sin etiquetar a mano.

    detecciones de las N cámaras -> triangulación RANSAC -> puntos en los que coinciden >= 3 cámaras
    -> proyección (con distorsión) a TODAS las cámaras -> labeled-data/ de DeepLabCut

Las cámaras que fallaron en un punto (no lo vieron o lo confundieron) reciben la etiqueta que les dan
las demás: son los ejemplos difíciles que más enseñan al reentrenar. Una ronda típica:

    python scripts/run_video.py sesion/session.json --solo-3d          # detecta (con caché) y reconstruye
    python scripts/make_pseudolabels.py sesion/session.json --out data/pseudo/labeled-data
    python training/train_horse.py --project-dir modelos --labeled data/pferd_dlc/labeled-data data/pseudo/labeled-data ...

Sin --out sólo muestra estadísticas. Con una sesión de PFERD (validate_pferd.py --session-dir ...) añade
--eval para medir el error de las pseudo-etiquetas frente a los keypoints reales de PFERD.

Jinete (--joints rider): exporta en formato COCO keypoints (rider_pseudo.json + imágenes), que es lo que
usan MMPose/RTMW para un ajuste fino.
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

from roca.data.dlc_io import export_video_labels, read_frames, write_coco_keypoints  # noqa: E402
from roca.data.multiview import pick_label_frames, pseudo_labels  # noqa: E402
from roca.offline.session import load_session, reconstruct  # noqa: E402
from roca.core.skeleton import HORSE_KP, RIDER_EDGES, RIDER_KP, edges_idx  # noqa: E402

NH = len(HORSE_KP)
JOINTS = {"horse": (slice(0, NH), HORSE_KP), "rider": (slice(NH, NH + len(RIDER_KP)), RIDER_KP)}
# Puntos del caballo que SuperAnimal-Quadruped sitúa donde los define ROCA (6-10 cm en PFERD). Cruz, dorso,
# grupa, hombros, caderas y pecho tienen un sesgo de definición de 37-57 cm (README): con ese detector no se
# deben usar como pseudo-etiquetas, o el modelo propio aprendería el sesgo.
RELIABLE_SUPERANIMAL = ["nose", "eye", "poll", "tail_base"] + [f"{leg}_{p}" for leg in ("LF", "RF") for p in ("knee", "hoof")] \
    + [f"{leg}_{p}" for leg in ("LH", "RH") for p in ("hock", "hoof")]


def evaluate(labels: list[dict], gt: list[np.ndarray], recon: dict, joints: slice) -> dict:
    """Error de las pseudo-etiquetas y del detector frente a PFERD, en los mismos puntos."""
    from roca.core.calibration import undistort_points

    e_all, e_hard, e_det_hard = [], [], []
    for c, lb in enumerate(labels):
        g = gt[c][lb["base_idx"]]
        e = np.linalg.norm(lb["kp"] - g, axis=-1)
        ok = np.isfinite(e)
        e_all.append(e[ok])
        e_hard.append(e[ok & lb["hard"]])
        # el detector en esos mismos puntos difíciles (uv de la sesión está sin distorsión)
        cam, D = recon["rig"][c], recon["dists"][c]
        det = recon["uv"][c][lb["base_idx"]][:, joints]
        gu = undistort_points(g, cam.K, D)
        ed = np.linalg.norm(det - gu, axis=-1)
        ed = np.where(np.isnan(det[..., 0]), np.inf, ed)  # sin detección = fallo total
        e_det_hard.append(ed[ok & lb["hard"]])
    a, h, dh = (np.concatenate(x) if x else np.zeros(0) for x in (e_all, e_hard, e_det_hard))

    def r(x, n=2):
        return None if not np.isfinite(x) else round(float(x), n)

    return {
        "labels": int(len(a)), "mean_px": r(np.mean(a)) if len(a) else None,
        "median_px": r(np.median(a)) if len(a) else None, "p95_px": r(np.percentile(a, 95)) if len(a) else None,
        "pct_under_5px": r(np.mean(a < 5) * 100, 1) if len(a) else None,
        "hard_labels": int(len(h)), "hard_mean_px": r(np.mean(h)) if len(h) else None,
        "detector_on_hard_pct_missing": r(np.mean(~np.isfinite(dh)) * 100, 1) if len(dh) else None,
        "detector_on_hard_median_px": r(np.median(dh[np.isfinite(dh)])) if np.isfinite(dh).any() else None,
    }


def export_rider(labels: list[dict], cfg: dict, picks: np.ndarray, out: Path, session_name: str) -> int:
    import cv2

    items = []
    img_dir = out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    for c, lb in enumerate(labels):
        vid = cfg["cameras"][c]["video"]
        by_frame = {int(lb["frames"][i]): lb["kp"][i] for i in picks}
        for f, img in read_frames(vid, by_frame):
            fn = f"{session_name}_{lb['name']}_{f:05d}.jpg"
            cv2.imwrite(str(img_dir / fn), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            items.append({"file_name": f"images/{fn}", "width": img.shape[1], "height": img.shape[0], "kp": by_frame[f]})
    write_coco_keypoints(out / "rider_pseudo.json", items, RIDER_KP, edges_idx(RIDER_KP, RIDER_EDGES))
    return len(items)


# Detectores del caballo cuyos pesos son no comerciales (roca/detectors/): sus pseudo-etiquetas también lo son.
DETECTORES_NO_COMERCIALES = ("superanimal", "rider_guided", "guided")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", help="session.json (las detecciones se toman de la caché si existen)")
    ap.add_argument("--joints", choices=["horse", "rider"], default="horse")
    ap.add_argument("--out", help="carpeta labeled-data/ (caballo) o de salida COCO (jinete). Sin ella: sólo estadísticas")
    ap.add_argument("--min-views", type=int, default=3, help="cámaras que deben coincidir en el punto")
    ap.add_argument("--max-reproj", type=float, default=8.0, help="error de reproyección máximo (px)")
    ap.add_argument("--max-dev", type=float, default=0.05, help="distancia máxima a la trayectoria suavizada (m)")
    ap.add_argument("--max-std", type=float, help="con suavizado Kalman: desviación típica posterior máxima (m)")
    ap.add_argument("--min-points", type=int, help="puntos aceptados mínimos por frame (por defecto 60 %% del esqueleto)")
    ap.add_argument("--every", type=int, default=10, help="1 de cada N frames (los vecinos son casi iguales)")
    ap.add_argument("--max-frames", type=int, help="tope de frames por cámara")
    ap.add_argument("--hard-frac", type=float, default=0.5, help="fracción de frames elegidos por tener vistas difíciles")
    ap.add_argument("--scorer", default="roca")
    ap.add_argument("--eval", action="store_true", help="sesión de PFERD: comparar con los keypoints reales")
    ap.add_argument("--only", help="exportar sólo estos puntos (separados por comas; el resto queda sin etiqueta). "
                                   "'fiables' = los que SuperAnimal define como ROCA (nariz, ojo, nuca, base de la cola, "
                                   "rodillas, corvejones y cascos)")
    ap.add_argument("--caballo", default=None, help="nombre del caballo (por defecto, el de la sesión)")
    ap.add_argument("--licencia", default=None, choices=("propia", "cc-by", "revisar", "no_comercial"),
                    help="por defecto: no_comercial si el detector de la sesión es SuperAnimal; si no, revisar")
    ap.add_argument("--fuente", default=None, help="nombre de la fuente en fuente.json")
    a = ap.parse_args()

    cfg = load_session(a.session)
    recon = reconstruct(cfg)
    joints, names = JOINTS[a.joints]
    thr = float(cfg.get("thr_px", 12.0))
    full_joints = joints
    if a.only:
        only = RELIABLE_SUPERANIMAL if a.only == "fiables" else [x.strip() for x in a.only.split(",") if x.strip()]
        bad = sorted(set(only) - set(names))
        if bad:
            ap.error(f"Puntos desconocidos en --only: {bad}")
        sub = [i for i, n in enumerate(names) if n in only]
        joints = [full_joints.start + i for i in sub]
        print(f"Sólo {len(sub)} puntos: {', '.join(names[i] for i in sub)}")
    labels = pseudo_labels(recon, joints, a.min_views, a.max_reproj, a.max_dev, a.max_std,
                           a.min_points or int(0.6 * (len(joints) if a.only else len(names))), thr_px=thr)
    if a.only:   # de vuelta al esqueleto completo, sin etiqueta en el resto
        for lb in labels:
            kp = np.full((len(lb["kp"]), len(names), 2), np.nan)
            hard = np.zeros((len(lb["kp"]), len(names)), bool)
            kp[:, sub], hard[:, sub] = lb["kp"], lb["hard"]
            lb["kp"], lb["hard"] = kp, hard
    n = len(labels[0]["base_idx"])
    print(f"\n{n} de {len(recon['frames'])} frames con >= {a.min_points or int(0.6 * (len(joints) if a.only else len(names)))} puntos fiables "
          f"({a.min_views}+ cámaras, reproyección <= {a.max_reproj} px)")
    for lb in labels:
        tot = int(np.isfinite(lb["kp"][..., 0]).sum())
        print(f"  {lb['name']}: {tot} etiquetas, {int(lb['hard'].sum())} difíciles (la cámara falló y la corrigen las demás)")

    picks = pick_label_frames(labels, a.every, a.max_frames, a.hard_frac)
    print(f"Se exportarían {len(picks)} frames por cámara ({len(picks) * len(labels)} imágenes)")

    if a.eval:
        from roca.data.pferd import session_gt_2d
        gt = session_gt_2d(cfg["_path"], recon["per_cam_frames"])
        if gt is None:
            print("  --eval: la sesión no es de PFERD")
        elif a.joints != "horse":
            print("  --eval: PFERD no tiene jinete")
        else:
            picked = [{**lb, "kp": lb["kp"][picks], "hard": lb["hard"][picks], "base_idx": lb["base_idx"][picks]} for lb in labels]
            ev = evaluate(picked, gt, recon, full_joints)
            print(f"  Frente a PFERD: {ev['labels']} etiquetas, error medio {ev['mean_px']} px, mediana {ev['median_px']} px, "
                  f"p95 {ev['p95_px']} px, {ev['pct_under_5px']}% < 5 px")
            print(f"  Difíciles: {ev['hard_labels']} con error medio {ev['hard_mean_px']} px; ahí el detector no daba el punto "
                  f"el {ev['detector_on_hard_pct_missing']}% de las veces y, cuando lo daba, con {ev['detector_on_hard_median_px']} px de mediana")
            if a.out:
                Path(a.out).mkdir(parents=True, exist_ok=True)
                (Path(a.out) / "pseudo_eval.json").write_text(json.dumps(ev, indent=1), encoding="utf-8")

    if not a.out:
        return
    out = Path(a.out)
    session_name = Path(cfg["_path"]).parent.name
    if a.joints == "rider":
        k = export_rider(labels, cfg, picks, out, session_name)
        print(f"-> {out / 'rider_pseudo.json'} ({k} imágenes)")
        return
    total = 0
    for c, lb in enumerate(labels):
        folder = out / f"{session_name}_{lb['name']}_pseudo"
        total += export_video_labels(cfg["cameras"][c]["video"], lb["frames"][picks], lb["kp"][picks], folder, names, a.scorer)
    tipo_det = str(cfg.get("detectors", {}).get("horse", {}).get("type", "superanimal"))
    licencia = a.licencia or ("no_comercial" if tipo_det in DETECTORES_NO_COMERCIALES else "revisar")
    from roca.entrenamiento.datos import escribir_manifiesto

    # Las pseudo-etiquetas salen de un detector: heredan su licencia. Las de SuperAnimal son no comerciales
    # (HOJA_DE_RUTA §1.5): un modelo entrenado con ellas es solo_prototipo aunque las imágenes sean propias.
    escribir_manifiesto(out, a.fuente or f"pseudo_{session_name}", licencia, "pseudo",
                        {f"{session_name}_{lb['name']}_pseudo": {"caballo": a.caballo or session_name,
                                                                 "toma": session_name, "camara": lb["name"]}
                         for lb in labels},
                        fps=float(cfg.get("fps", 30.0)), detector=tipo_det,
                        origen=f"pseudo-etiquetas multivista de {session_name} con el detector «{tipo_det}»")
    print(f"-> {out}: {total} imágenes etiquetadas (licencia {licencia}). Siguiente paso: training/entrenar_caballo.py")


if __name__ == "__main__":
    main()
