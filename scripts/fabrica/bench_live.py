"""Benchmark del detector en vivo (roca/live/detect.py) sobre la sesión del 12-11 (ESPEC_TIEMPO_REAL §3).

Mide, sobre el tramo REAL_WINDOW de tests/live/conftest.py (2 cámaras, 1920×1080, 30 fps):
  * calidad frente a las detecciones completas del pipeline de después (caché de work/detections), con las mismas
    cuentas que tests/live/test_detect.py: frames con jinete (≥ 12 puntos), error mediano del jinete, frames con
    caballo (≥ 6 puntos, propagados incluidos) y error mediano del caballo;
  * velocidad con 1 cámara y con 2 cámaras en paralelo (un hilo por cámara, frames ya decodificados en memoria,
    como en el test): Hz por cámara, Hz de caballo detectado (no propagado) por cámara y ms de inferencia p50/p95;
  * tiempos por componente (pose RTMW, YOLOX, SuperAnimal) con cada proveedor.

    .venv-dlc/bin/python scripts/fabrica/bench_live.py                 # configuración elegida + alternativas
    .venv-dlc/bin/python scripts/fabrica/bench_live.py --solo-elegida  # solo la elegida (rápido)

Escribe docs/fabrica/bench.json. Memoria: la calidad se mide leyendo el vídeo frame a frame; para la velocidad
se cargan `--frames` frames por cámara (60 por defecto, ~750 MB las dos cámaras).
"""
from __future__ import annotations

import argparse
import gc
import glob
import json
import platform
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from roca.live import detect as det  # noqa: E402
from roca.live.contracts import Frame  # noqa: E402

SES = ROOT / "sesiones" / "pista_2026-11-12"
CAMS = ["CAM_IPHONE", "CAM_SAMSUNG"]
REAL_WINDOW = (8185, 8335)   # el mismo que tests/live/conftest.py
FPS = 30.0

# Configuración elegida (la de los valores por defecto de FastDetector)
CHOSEN = {"rider_mode": "balanced", "horse": "guided", "horse_every": 2, "device": "auto"}
ALTERNATIVES = [
    ("elegida: balanced + CoreML + SuperAnimal mps, caballo 1/2", CHOSEN),
    ("caballo 1/3", {**CHOSEN, "horse_every": 3}),
    ("caballo en cada frame", {**CHOSEN, "horse_every": 1}),
    ("todo en CPU (onnxruntime CPU, torch cpu), caballo 1/2", {**CHOSEN, "device": "cpu"}),
    ("todo en CPU con 4 hilos por sesión", {**CHOSEN, "device": "cpu", "threads": 4}),
    ("rtmlib lightweight (YOLOX-tiny 416 + RTMW-l-m)", {**CHOSEN, "rider_mode": "lightweight"}),
    ("rtmlib performance (RTMW-x-l 384×288)", {**CHOSEN, "rider_mode": "performance"}),
]


def equipo() -> dict:
    def sh(*a):
        try:
            return subprocess.run(a, capture_output=True, text=True).stdout.strip()
        except Exception:
            return ""
    import onnxruntime as ort
    import torch
    return {"cpu": sh("sysctl", "-n", "machdep.cpu.brand_string"), "modelo": sh("sysctl", "-n", "hw.model"),
            "nucleos": sh("sysctl", "-n", "hw.ncpu"),
            "nucleos_rendimiento": sh("sysctl", "-n", "hw.perflevel0.physicalcpu"),
            "nucleos_eficiencia": sh("sysctl", "-n", "hw.perflevel1.physicalcpu"),
            "memoria_gb": round(int(sh("sysctl", "-n", "hw.memsize") or 0) / 2 ** 30, 1),
            "macos": platform.mac_ver()[0], "python": platform.python_version(),
            "onnxruntime": ort.__version__, "proveedores": ort.get_available_providers(), "torch": torch.__version__,
            "carga_media_inicio": sh("sysctl", "-n", "vm.loadavg")}


def reference(cam: str, kind: str) -> dict:
    """{frame: (kp, conf)} de la caché completa. Los arrays se leen UNA vez (np.load de un npz descomprime en
    cada acceso a d["kp"])."""
    p = glob.glob(str(SES / "work" / "detections" / f"{cam}_{kind}_*.npz"))[0]
    with np.load(p) as d:
        kp, conf, frames = d["kp"], d["conf"], d["frames"]
    i0, i1 = np.searchsorted(frames, REAL_WINDOW[0]), np.searchsorted(frames, REAL_WINDOW[1])
    return {int(frames[i]): (kp[i], conf[i]) for i in range(i0, i1)}


def iter_frames(cam: str, f0: int, f1: int):
    import cv2
    cap = cv2.VideoCapture(str(SES / "videos" / f"{cam}.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    try:
        for f in range(f0, f1):
            ok, img = cap.read()
            if not ok:
                break
            yield Frame(cam=CAMS.index(cam), index=f, t=f / FPS, image=img, t_wall=time.monotonic())
    finally:
        cap.release()


def quality(cfg: dict, cam: str) -> dict:
    """Las mismas cuentas que test_calidad_frente_al_pipeline_completo."""
    ref_r, ref_h = reference(cam, "rider"), reference(cam, "horse")
    d = det.FastDetector(CAMS.index(cam), FPS, **cfg)
    e_r, e_h, n_r, n_h, F = [], [], 0, 0, 0
    for fr in iter_frames(cam, *REAL_WINDOW):
        out = d(fr)
        F += 1
        rk, rc = ref_r[fr.index]
        ok = (rc >= 0.4) & (out.rider_conf >= 0.3)
        n_r += int((out.rider_conf >= 0.3).sum() >= 12)
        e_r += list(np.linalg.norm(out.rider_kp[ok] - rk[ok], axis=1))
        hk, hc = ref_h[fr.index]
        okh = (hc >= 0.4) & (out.horse_conf >= 0.2)
        n_h += int(okh.sum() >= 6)
        e_h += list(np.linalg.norm(out.horse_kp[okh] - hk[okh], axis=1))
    med = lambda e: round(float(np.median(e)), 2) if e else None  # noqa: E731
    r = {"frames": F, "jinete_frames": n_r, "jinete_error_px_mediana": med(e_r),
         "caballo_frames": n_h, "caballo_error_px_mediana": med(e_h), "stats": dict(d.stats)}
    r["cumple"] = bool(n_r >= 0.9 * F and (med(e_r) or 99) <= 12 and n_h >= 0.8 * F and (med(e_h) or 99) <= 20)
    return r


def speed(cfg: dict, n_cams: int, n_frames: int, warm: int = 10) -> dict:
    """Hz por cámara con `n_cams` hilos a la vez (frames en memoria; no cuenta la decodificación)."""
    dets = det.build_detectors(n_cams, FPS, cfg)
    frames = [list(iter_frames(c, REAL_WINDOW[0], REAL_WINDOW[0] + n_frames)) for c in CAMS[:n_cams]]
    for c in range(n_cams):
        for fr in frames[c][:warm]:
            dets[c](fr)

    def run(c):
        infer, horse = [], 0
        t0 = time.perf_counter()
        for fr in frames[c][warm:]:
            o = dets[c](fr)
            infer.append(o.infer_s)
            horse += o.meta.get("horse") in ("pose", "detector")
        wall = time.perf_counter() - t0
        return {"hz": len(infer) / wall, "hz_caballo": horse / wall, "infer": infer}

    with ThreadPoolExecutor(n_cams) as ex:
        res = list(ex.map(run, range(n_cams)))
    infer = np.concatenate([r["infer"] for r in res]) * 1000
    out = {"hz_por_camara": [round(r["hz"], 1) for r in res],
           "hz_caballo_por_camara": [round(r["hz_caballo"], 1) for r in res],
           "infer_ms_p50": round(float(np.percentile(infer, 50)), 1),
           "infer_ms_p95": round(float(np.percentile(infer, 95)), 1)}
    del frames
    gc.collect()
    return out


def components() -> dict:
    """ms de cada pieza sobre un frame real, con cada proveedor (mediana de 8)."""
    from roca.detectors.guided import crop_square
    import cv2

    img = next(iter_frames("CAM_IPHONE", 8200, 8201)).image
    out = {}

    def tm(fn, n=8):
        fn(), fn()
        t = []
        for _ in range(n):
            t0 = time.perf_counter()
            fn()
            t.append(time.perf_counter() - t0)
        return round(1000 * float(np.median(t)), 1)

    base = det._rider_model("balanced", "onnxruntime", "cpu", 0, "wholebody")
    boxes = base._detect_people(img)[:1]
    kp0, sc0 = base._pose(img, boxes)
    for mode in ("balanced", "lightweight", "performance"):
        for prov in ("cpu", "coreml"):
            r = det._rider_model(mode, "onnxruntime", prov, 0, "wholebody")
            kp, sc = r._pose(img, boxes)
            fd = det.FastDetector.__new__(det.FastDetector)      # solo para usar _people_boxes con este modelo
            fd.rider, fd.config = r, {"threads": 0}
            out[f"rtmw_{mode}_{prov}"] = {
                "pose_ms": tm(lambda: r._pose(img, boxes)), "yolox_ms": tm(lambda: fd._people_boxes(img), 4),
                "personas_yolox": len(fd._people_boxes(img)),
                "dif_px_mediana_vs_balanced_cpu": round(float(np.nanmedian(np.linalg.norm(kp[0, :23] - kp0[0, :23], axis=1))), 2)}
    H, W = img.shape[:2]
    x0, y0, s = crop_square(kp0[0], sc0[0], W, H)
    crop = cv2.resize(cv2.cvtColor(img[y0:y0 + s, x0:x0 + s], cv2.COLOR_BGR2RGB), (640, 640), interpolation=cv2.INTER_CUBIC)
    fb = (0, 96, 640, 544)
    for dev in ("cpu", "mps"):
        h = det._horse_model("guided", dev, "cpu", 0)
        r = h.full(crop, fb)
        q = r[r[:, 2] > 0.3, :2]
        (a, b), (c, d) = q.min(0), q.max(0)
        box = (a, b, c - a, d - b)
        out[f"superanimal_{dev}"] = {"detector_mas_pose_ms": tm(lambda: h.full(crop, fb), 5),
                                     "solo_pose_ms": tm(lambda: h.pose(crop, box), 5)}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--solo-elegida", action="store_true", help="solo la configuración elegida")
    ap.add_argument("--frames", type=int, default=60, help="frames por cámara para medir la velocidad")
    ap.add_argument("--sin-componentes", action="store_true")
    ap.add_argument("--salida", default=str(ROOT / "docs" / "fabrica" / "bench.json"))
    a = ap.parse_args()

    eq = equipo()
    print("Equipo:", eq["cpu"], eq["modelo"], f"carga {eq['carga_media_inicio']}")
    alts = ALTERNATIVES[:1] if a.solo_elegida else ALTERNATIVES
    table = []
    for name, cfg in alts:
        print(f"\n== {name}: {cfg}", flush=True)
        row = {"nombre": name, "config": cfg}
        try:
            row["calidad"] = {c: quality(cfg, c) for c in CAMS}
            for c in CAMS:
                q = row["calidad"][c]
                print(f"  {c}: jinete {q['jinete_frames']}/{q['frames']} ({q['jinete_error_px_mediana']} px), "
                      f"caballo {q['caballo_frames']}/{q['frames']} ({q['caballo_error_px_mediana']} px)", flush=True)
            row["una_camara"] = speed(cfg, 1, a.frames)
            row["dos_camaras"] = speed(cfg, 2, a.frames)
            print(f"  1 cámara: {row['una_camara']}\n  2 cámaras: {row['dos_camaras']}", flush=True)
            row["cumple_calidad"] = all(q["cumple"] for q in row["calidad"].values())
            row["cumple_8hz"] = min(row["dos_camaras"]["hz_por_camara"]) >= 8.0
        except Exception as e:     # una alternativa que no funciona se anota, no para el resto
            row["error"] = f"{type(e).__name__}: {e}"
            print("  ERROR:", row["error"], flush=True)
        table.append(row)
        det._MODELS.clear()      # no acumular modelos de todas las alternativas en memoria
        gc.collect()

    best = table[0]
    best_cfg = {**best["config"], **det.FastDetector(0, FPS, **best["config"]).config}
    det._MODELS.clear()
    comp = {} if a.sin_componentes else components()
    eq["carga_media_fin"] = equipo()["carga_media_inicio"]
    res = {
        "fecha": time.strftime("%Y-%m-%d %H:%M"),
        "sesion": "sesiones/pista_2026-11-12", "tramo_frames": list(REAL_WINDOW),
        "equipo": eq,
        "config": best_cfg,
        "hz_por_camara": best["dos_camaras"]["hz_por_camara"],
        "hz_caballo_por_camara": best["dos_camaras"]["hz_caballo_por_camara"],
        "infer_ms_p50": best["dos_camaras"]["infer_ms_p50"],
        "infer_ms_p95": best["dos_camaras"]["infer_ms_p95"],
        "una_camara": best["una_camara"],
        "calidad": best["calidad"],
        "alternativas": table,
        "componentes_ms": comp,
        "comando": ".venv-dlc/bin/python scripts/fabrica/bench_live.py",
        "nota": "Velocidad con frames ya decodificados en memoria (como tests/live/test_detect.py). Otros agentes "
                "pueden estar usando la CPU/GPU a la vez: ver carga_media_inicio/fin en equipo.",
    }
    Path(a.salida).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(f"\nEscrito {a.salida}: {res['hz_por_camara']} Hz por cámara (2 en paralelo), "
          f"caballo {res['hz_caballo_por_camara']} Hz, inferencia p50 {res['infer_ms_p50']} ms / p95 {res['infer_ms_p95']} ms")


if __name__ == "__main__":
    main()
