"""Comprobación de los vídeos en la propia pista, antes de desmontar las cámaras (visita de campo).

    python scripts/check_field.py grabacion/toma1/*.mp4
    python scripts/check_field.py grabacion/toma1 --write-session grabacion/toma1/session.json

Para cada cámara: resolución, fps, duración, desfase por el flash de sincronización y su nitidez,
nitidez de la imagen (enfoque y desenfoque de movimiento), brillo y zonas quemadas. Avisa de lo que
obligaría a repetir la toma: fps o resoluciones distintas, flash no visto por alguna cámara,
una cámara mucho más borrosa que las demás, sobreexposición.

Con --write-session deja preparado el session.json (desfases por flash ya calculados; la calibración
de cada cámara se espera en calib/<cámara>.json).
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

from roca.core.video import _cv2, brightness_signal, estimate_offsets, iter_frames, probe  # noqa: E402

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".mts", ".m4v"}


def flash_strength(sig: np.ndarray) -> tuple[int, float]:
    """(frame del flash, intensidad en desviaciones típicas del salto de brillo). > 6: flash claro."""
    d = np.clip(np.diff(sig, prepend=sig[0]), 0, None)
    sd = d.std()
    if sd == 0:
        return 0, 0.0
    z = (d - d.mean()) / sd
    i = int(np.argmax(z))
    return i, float(z[i])


def image_stats(path: str, n_samples: int, n_frames: int) -> dict:
    """Nitidez (varianza del laplaciano, mediana de varios frames), brillo medio y % de píxeles quemados."""
    cv2 = _cv2()
    step = max(1, n_frames // max(1, n_samples))
    sharp, bright, clip = [], [], []
    for _, f in iter_frames(path, step=step):
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(g, (g.shape[1] // 2, g.shape[0] // 2))
        sharp.append(float(cv2.Laplacian(small, cv2.CV_64F).var()))
        bright.append(float(g.mean()))
        clip.append(float((g >= 250).mean() * 100))
        if len(sharp) >= n_samples:
            break
    return {"sharpness": float(np.median(sharp)) if sharp else 0.0, "brightness": float(np.mean(bright)) if bright else 0.0,
            "clipped_pct": float(np.mean(clip)) if clip else 0.0}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", nargs="+", help="vídeos o una carpeta (una cámara por vídeo; el nombre del fichero = cámara)")
    ap.add_argument("--search-s", type=float, default=20.0, help="segundos del inicio donde buscar el flash")
    ap.add_argument("--max-lag-s", type=float, default=3.0, help="desfase máximo entre cámaras")
    ap.add_argument("--samples", type=int, default=15, help="frames por vídeo para nitidez y brillo")
    ap.add_argument("--write-session", help="escribe un session.json con estos vídeos y los desfases calculados")
    a = ap.parse_args()

    paths = []
    for v in a.videos:
        p = Path(v)
        paths += sorted(x for x in p.iterdir() if x.suffix.lower() in VIDEO_EXT) if p.is_dir() else [p]
    if len(paths) < 2:
        raise SystemExit("Hacen falta al menos 2 vídeos")
    infos = [probe(p) for p in paths]
    fps0 = infos[0].fps
    print(f"\n{len(paths)} cámaras")
    print(f"{'cámara':<16}{'resolución':>12}{'fps':>8}{'duración':>10}{'flash':>8}{'nitidez':>9}{'brillo':>8}{'quemado':>9}")
    rows, sigs, warn = [], [], []
    for p, inf in zip(paths, infos):
        sig = brightness_signal(p, max_frames=int(a.search_s * inf.fps))
        sigs.append(sig)
        fl_i, fl_z = flash_strength(sig)
        st = image_stats(str(p), a.samples, inf.n_frames)
        rows.append({"name": p.stem, "path": p, "info": inf, "flash_frame": fl_i, "flash_z": fl_z, **st})
    sharp_med = float(np.median([r["sharpness"] for r in rows]))
    offsets = estimate_offsets(sigs, max_lag=int(a.max_lag_s * fps0))
    for r, off in zip(rows, offsets):
        inf = r["info"]
        r["offset"] = int(off)
        print(f"{r['name']:<16}{f'{inf.width}x{inf.height}':>12}{inf.fps:>8.2f}{inf.duration_s:>9.0f}s"
              f"{r['flash_z']:>8.1f}{r['sharpness']:>9.0f}{r['brightness']:>8.0f}{r['clipped_pct']:>8.1f}%")
        if abs(inf.fps - fps0) > 0.005 * fps0:
            warn.append(f"{r['name']}: graba a {inf.fps:.2f} fps y {rows[0]['name']} a {fps0:.2f} (deben ser iguales)")
        if (inf.width, inf.height) != (infos[0].width, infos[0].height):
            warn.append(f"{r['name']}: resolución {inf.width}x{inf.height} distinta de {infos[0].width}x{infos[0].height} "
                        "(posible, pero cada cámara necesita su calibración intrínseca con esa resolución)")
        if r["flash_z"] < 6:
            warn.append(f"{r['name']}: el flash apenas se ve (intensidad {r['flash_z']:.1f}; > 6 es claro). Repetir con el flash "
                        "más cerca o apuntando a esa cámara")
        if r["sharpness"] < 0.5 * sharp_med:
            warn.append(f"{r['name']}: bastante más borrosa que las demás ({r['sharpness']:.0f} frente a {sharp_med:.0f}). "
                        "Revisar enfoque y que la obturación sea 1/500 o más rápida")
        if r["clipped_pct"] > 3:
            warn.append(f"{r['name']}: {r['clipped_pct']:.1f}% de la imagen quemada. Bajar la exposición")
        if r["brightness"] < 50:
            warn.append(f"{r['name']}: imagen oscura (brillo {r['brightness']:.0f}/255). Subir ISO o abrir diafragma "
                        "sin bajar la velocidad de obturación")
    print("\nDesfases por flash (frames respecto a la primera cámara): "
          + ", ".join(f"{r['name']} {r['offset']:+d}" for r in rows))
    dur = [r["info"].duration_s for r in rows]
    if max(dur) - min(dur) > 5:
        warn.append(f"Las duraciones varían {max(dur) - min(dur):.0f} s: comprobar que ninguna cámara se cortó")
    if warn:
        print("\nAVISOS:")
        for w in warn:
            print("  - " + w)
    else:
        print("\nTodo correcto: se puede desmontar.")

    if a.write_session:
        out = Path(a.write_session).resolve()
        base = out.parent

        def rel(p: Path) -> str:
            try:
                return str(Path(p).resolve().relative_to(base))
            except ValueError:
                return str(Path(p).resolve())

        cfg = {
            "rider": "", "horse": "",
            "cameras": [{"name": r["name"], "video": rel(r["path"]), "calibration": f"calib/{r['name']}.json",
                         "offset_frames": r["offset"]} for r in rows],
            "sync": {"method": "offsets"},
            "start_frame": max(r["flash_frame"] for r in rows) + int(fps0),  # empezar 1 s después del flash
            "stop_frame": None, "stride": 1, "min_conf": 0.4, "thr_px": 12, "smoother": "butterworth",
            "detectors": {"horse": {"type": "superanimal"}, "rider": {"type": "rtmpose", "model": "wholebody"}},
            "work_dir": "work",
        }
        out.write_text(json.dumps(cfg, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"\n-> {out}  (falta: nombres de jinete y caballo, calib/<cámara>.json y, si hace falta, stop_frame)")


if __name__ == "__main__":
    main()
