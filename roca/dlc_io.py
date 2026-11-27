"""Escritura de datos etiquetados en el formato de DeepLabCut (labeled-data/<carpeta>/CollectedData_<scorer>.csv).

Lo usan training/pferd_to_dlc.py (etiquetas de PFERD), scripts/make_pseudolabels.py (pseudo-etiquetas
multivista) y scripts/label_tool.py (etiquetado manual). training/train_horse.py combina varias
carpetas labeled-data/ y las convierte a .h5 con deeplabcut.convertcsv2h5.
"""
from __future__ import annotations

import csv
from collections.abc import Iterable
from pathlib import Path

import numpy as np


def read_frames(video: str | Path, wanted: Iterable[int]) -> Iterable[tuple[int, np.ndarray]]:
    """Lee secuencialmente los frames pedidos de un vídeo (más fiable que saltar con CAP_PROP_POS_FRAMES)."""
    import cv2

    want = sorted(set(int(x) for x in wanted))
    if not want:
        return
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f"No se puede abrir el vídeo: {video}")
    try:
        k, f, last = 0, 0, want[-1]
        while f <= last:
            if not cap.grab():
                break
            if f == want[k]:
                ok, img = cap.retrieve()
                if ok:
                    yield f, img
                k += 1
                if k == len(want):
                    break
            f += 1
    finally:
        cap.release()


def write_collected_data(folder: str | Path, rows: list[tuple[str, np.ndarray]], names: list[str],
                         scorer: str = "roca") -> Path:
    """rows: [(nombre_imagen, kp (J,2) con NaN = sin etiqueta)]. Las imágenes ya deben estar en `folder`."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / f"CollectedData_{scorer}.csv"
    with open(p, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["scorer", "", "", *[scorer] * (2 * len(names))])
        w.writerow(["bodyparts", "", "", *[n for n in names for _ in (0, 1)]])
        w.writerow(["coords", "", "", *["x", "y"] * len(names)])
        for fn, kp in rows:
            vals = []
            for x, y in np.asarray(kp, float):
                vals += ["", ""] if not (np.isfinite(x) and np.isfinite(y)) else [f"{x:.2f}", f"{y:.2f}"]
            w.writerow(["labeled-data", folder.name, fn, *vals])
    return p


def export_video_labels(video: str | Path, frames: np.ndarray, kp: np.ndarray, folder: str | Path,
                        names: list[str], scorer: str = "roca", ext: str = "png") -> int:
    """Extrae los frames de `video` y escribe sus etiquetas. kp (n,J,2) alineado con frames. Devuelve n escritos."""
    import cv2

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    by_frame = {int(f): k for f, k in zip(frames, kp)}
    rows = []
    for f, img in read_frames(video, by_frame):
        fn = f"img{f:05d}.{ext}"
        cv2.imwrite(str(folder / fn), img)
        rows.append((fn, by_frame[f]))
    if rows:
        write_collected_data(folder, rows, names, scorer)
    return len(rows)


def write_coco_keypoints(path: str | Path, items: list[dict], names: list[str], skeleton: list[list[int]],
                         category: str = "rider") -> Path:
    """Etiquetas en formato COCO keypoints (MMPose, rtmlib/RTMW y casi cualquier framework de pose humana).

    items: [{"file_name", "width", "height", "kp": (J,2) con NaN = sin etiqueta}]. Un individuo por imagen.
    La caja se calcula de los puntos con un 15 % de margen (los detectores top-down recortan por ella).
    """
    import json

    images, anns = [], []
    for i, it in enumerate(items, start=1):
        kp = np.asarray(it["kp"], float)
        ok = np.isfinite(kp).all(axis=1)
        if ok.sum() < 2:
            continue
        flat = []
        for (x, y), v in zip(kp, ok):
            flat += [round(float(x), 2), round(float(y), 2), 2] if v else [0, 0, 0]
        x0, y0 = kp[ok].min(0)
        x1, y1 = kp[ok].max(0)
        mx, my = 0.15 * (x1 - x0), 0.15 * (y1 - y0)
        x0, y0 = max(0.0, x0 - mx), max(0.0, y0 - my)
        w, h = min(it["width"], x1 + mx) - x0, min(it["height"], y1 + my) - y0
        images.append({"id": i, "file_name": it["file_name"], "width": int(it["width"]), "height": int(it["height"])})
        anns.append({"id": i, "image_id": i, "category_id": 1, "iscrowd": 0, "num_keypoints": int(ok.sum()),
                     "keypoints": flat, "bbox": [round(float(x0), 1), round(float(y0), 1), round(float(w), 1), round(float(h), 1)],
                     "area": round(float(w * h), 1)})
    data = {"images": images, "annotations": anns,
            "categories": [{"id": 1, "name": category, "keypoints": names, "skeleton": [[a + 1, b + 1] for a, b in skeleton]}]}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path
