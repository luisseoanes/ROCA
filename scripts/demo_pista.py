"""Datos de la pestaña «Pista real» de la web: el 3D reconstruido de una sesión grabada, sobre su vídeo real.

    python scripts/demo_pista.py                                   # sesión del 12-11, T = 90,3-120,3 s
    python scripts/demo_pista.py --sesion sesiones/pista_2026-11-12 --desde 90.3 --hasta 120.3 --live live_demo

La ventana por defecto es la de 30 s con más 3D (86 % de los frames con caballo). Antes, el modo en vivo sobre el
mismo tramo, para que la web muestre sus cifras:
    python scripts/run_live.py sesiones/pista_2026-11-12/session.json --replay --desde 90.3 --durante 30 \
        --voz none --sin-3d --salida sesiones/pista_2026-11-12/live_demo

Escribe:
- web/data/pista_local.js: 3D del tramo (caballo y jinete), su proyección en cada cámara con la calibración real
  (distorsión incluida), cámaras, letras de la pista, medidas del tramo y, si hay una ejecución del modo en vivo
  sobre el mismo tramo (--live), sus avisos y latencias;
- web/data/pista_video/<cámara>.mp4: el tramo de cada vídeo, recomprimido para la web, y <cámara>_sigue.mp4: un
  recorte de 640×360 px de la imagen original que sigue al binomio (en la pista del 12-11 el caballo está a 20-35 m
  de las cámaras y en el plano entero ocupa unos pocos píxeles).

El esqueleto que se dibuja sobre el vídeo es la reproyección del 3D, no la detección 2D. Si cuadra con el caballo y
el jinete en las dos cámaras, el 3D es correcto: es la misma prueba que el error de reproyección, pero a la vista.

Los dos ficheros son de uso local (vídeo de personas reales): están en .gitignore y solo viajan dentro de
dist/ROCA.html (scripts/build_standalone.py).
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from roca.core import arena  # noqa: E402
from roca.core.calibration import load_camera  # noqa: E402
from roca.core.skeleton import HORSE_EDGES, HORSE_KP, RIDER_EDGES, RIDER_KP  # noqa: E402

WEB = ROOT / "web"
NH = len(HORSE_KP)


def _r(a: np.ndarray, d: int) -> list:
    """Lista plana redondeada con None donde no hay dato (JSON compacto para la web)."""
    a = np.round(np.asarray(a, float), d).ravel()
    return [None if not np.isfinite(v) else (int(v) if d == 0 else float(v)) for v in a]


def proyectar(cam, D, X: np.ndarray) -> np.ndarray:
    """(n, J, 3) -> (n, J, 2) píxeles de la imagen original, con la distorsión de la calibración. NaN si no hay
    punto 3D o si queda detrás de la cámara."""
    import cv2

    n, J, _ = X.shape
    out = np.full((n, J, 2), np.nan)
    P = X.reshape(-1, 3)
    ok = np.isfinite(P).all(axis=1)
    if ok.any():
        z = (cam.R @ P[ok].T + cam.t.reshape(3, 1))[2]
        rvec, _ = cv2.Rodrigues(cam.R)
        uv, _ = cv2.projectPoints(P[ok].reshape(-1, 1, 3), rvec, cam.t.reshape(3, 1), cam.K,
                                  None if D is None else np.asarray(D, float))
        uv = uv.reshape(-1, 2)
        uv[z <= 0.1] = np.nan
        flat = out.reshape(-1, 2)
        flat[ok] = uv
    return out


def recortar_video(src: Path, dst: Path, t0_s: float, dur_s: float, ancho: int, crf: int) -> int:
    """Tramo del vídeo a `ancho` px, H.264, sin audio, 30 fps (los vídeos de la sesión ya están a 30 fps exactos)."""
    try:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        ffmpeg = "ffmpeg"
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([ffmpeg, "-loglevel", "error", "-y", "-ss", f"{t0_s:.3f}", "-i", str(src), "-t", f"{dur_s:.3f}",
                    "-vf", f"scale={ancho}:-2", "-r", "30", "-c:v", "libx264", "-crf", str(crf), "-preset", "slow",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", str(dst)], check=True)
    return dst.stat().st_size


def ventana_seguimiento(uv: np.ndarray, ancho: int, alto: int, tam=(640, 360), suavizado_s: float = 1.0,
                        fps: float = 30.0) -> np.ndarray:
    """Recorte que sigue al binomio en una cámara: (n, 4) = x0, y0, ancho, alto en píxeles de la imagen original.

    Centro = media de los puntos proyectados, con los huecos rellenados por interpolación (y los extremos con el
    primer/último valor) y suavizado con una media de `suavizado_s` para que la «cámara» no dé tirones."""
    n = len(uv)
    vale = np.isfinite(uv).all(axis=2)                                  # (n, J)
    cuantos = vale.sum(axis=1)
    suma = np.where(vale[..., None], uv, 0.0).sum(axis=1)
    c = np.full((n, 2), np.nan)
    c[cuantos > 0] = suma[cuantos > 0] / cuantos[cuantos > 0, None]    # frames sin puntos: NaN, se interpolan
    ok = np.isfinite(c).all(axis=1)
    if not ok.any():
        c = np.tile([ancho / 2, alto / 2], (n, 1))
    else:
        idx = np.arange(n)
        c = np.stack([np.interp(idx, idx[ok], c[ok, k]) for k in range(2)], axis=1)
    w = max(1, int(suavizado_s * fps))
    ker = np.ones(w) / w
    pad = np.pad(c, ((w // 2, w - 1 - w // 2), (0, 0)), mode="edge")
    c = np.stack([np.convolve(pad[:, k], ker, mode="valid") for k in range(2)], axis=1)
    cw, ch = tam
    x0 = np.clip(c[:, 0] - cw / 2, 0, ancho - cw)
    y0 = np.clip(c[:, 1] - ch / 2, 0, alto - ch)
    return np.stack([x0, y0, np.full(n, cw), np.full(n, ch)], axis=1).round().astype(int)


def video_seguimiento(src: Path, dst: Path, f0: int, caja: np.ndarray, salida=(960, 540), crf: int = 26) -> int:
    """Vídeo del recorte que sigue al binomio, desde la imagen original (nítido, no un zoom del vídeo reducido)."""
    import cv2
    try:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        ffmpeg = "ffmpeg"
    # leer con ffmpeg desde f0 (-ss salta por fotogramas clave): OpenCV decodifica desde el principio para llegar a
    # f0, y en los vídeos de 1 GB de la sesión eso eran ~15 min por cámara
    info = subprocess.run([ffmpeg, "-i", str(src)], capture_output=True, text=True).stderr
    m = re.search(r", (\d{3,5})x(\d{3,5})", info)
    W0, H0 = int(m.group(1)), int(m.group(2))
    lector = subprocess.Popen([ffmpeg, "-loglevel", "error", "-ss", f"{f0 / 30.0:.3f}", "-i", str(src), "-frames:v",
                               str(len(caja)), "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
    W, H = salida
    proc = subprocess.Popen([ffmpeg, "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s",
                             f"{W}x{H}", "-r", "30", "-i", "-", "-c:v", "libx264", "-crf", str(crf), "-preset",
                             "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", str(dst)],
                            stdin=subprocess.PIPE)
    for x0, y0, cw, ch in caja:
        buf = lector.stdout.read(W0 * H0 * 3)
        img = (np.frombuffer(buf, np.uint8).reshape(H0, W0, 3) if len(buf) == W0 * H0 * 3
               else np.zeros((H0, W0, 3), np.uint8))
        rec = img[y0:y0 + ch, x0:x0 + cw]
        proc.stdin.write(cv2.resize(rec, (W, H), interpolation=cv2.INTER_CUBIC).tobytes())
    proc.stdin.close()
    proc.wait()
    lector.stdout.close()
    lector.wait()
    if proc.returncode:
        raise RuntimeError(f"ffmpeg terminó con {proc.returncode}")
    return dst.stat().st_size


def medidas(X: np.ndarray, reproj: np.ndarray, fps: float) -> dict:
    """Lo que el tramo enseña con números: cobertura, reproyección, alturas y velocidad del caballo."""
    h = X[:, :NH]
    okh = np.isfinite(h[..., 0]).sum(1) >= 10
    okr = np.isfinite(X[:, NH:, 0]).sum(1) >= 8
    idx = {n: i for i, n in enumerate(HORSE_KP)}

    def alt(nombres):
        z = np.concatenate([h[:, idx[n], 2] for n in nombres])
        z = z[np.isfinite(z)]
        return None if len(z) < 10 else round(float(np.median(z)), 2)

    cruz = h[:, idx["withers"], :2]
    v = np.linalg.norm(np.diff(cruz, axis=0), axis=1) * fps
    v = v[np.isfinite(v)]
    rp = reproj[np.isfinite(reproj)]
    return {"frames": int(len(X)), "cobertura_caballo": round(float(okh.mean()), 3),
            "cobertura_jinete": round(float(okr.mean()), 3),
            "reproyeccion_px_mediana": None if not len(rp) else round(float(np.median(rp)), 2),
            "altura_cascos_m": alt(["LF_hoof", "RF_hoof", "LH_hoof", "RH_hoof"]),
            "altura_cruz_m": alt(["withers"]), "altura_nuca_m": alt(["poll"]),
            "velocidad_mediana_ms": None if len(v) < 10 else round(float(np.median(v)), 2)}


def suavizar_trayectoria(p: np.ndarray, fps: float, ventana_s: float = 0.5) -> np.ndarray:
    """Media móvil que ignora huecos: la estela del suelo no debe temblar con el ruido de profundidad."""
    w = max(1, int(round(ventana_s * fps)))
    out = np.full_like(p, np.nan)
    for i in range(len(p)):
        s = p[max(0, i - w // 2): i + w // 2 + 1]
        s = s[np.isfinite(s).all(axis=1)]
        if len(s):
            out[i] = s.mean(axis=0)
    return out


def avisos_live(carpeta: Path, t0_s: float, t1_s: float) -> dict | None:
    """Avisos y latencias de una ejecución de scripts/run_live.py sobre el mismo tramo (tiempo de sesión)."""
    cues = carpeta / "cues.json"
    if not cues.exists():
        return None
    c = json.loads(cues.read_text(encoding="utf-8"))
    out = []
    for a in c.get("emitidos", []):        # `t`: reloj de la sesión (roca/live/engine.py)
        t = a.get("t")
        if t is None or not (t0_s <= float(t) <= t1_s):
            continue
        out.append({"t": round(float(t) - t0_s, 2), "texto": a.get("text"), "tipo": a.get("tipo"),
                    "categoria": a.get("category"), "latencia_s": a.get("latencia_s")})
    lat = carpeta / "latencias.json"
    return {"avisos": out, "latencias": json.loads(lat.read_text(encoding="utf-8")) if lat.exists() else None,
            "descartados": len(c.get("descartados", [])), "carpeta": carpeta.name}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sesion", default=str(ROOT / "sesiones" / "pista_2026-11-12"))
    ap.add_argument("--session-json", default="session.json")
    ap.add_argument("--desde", type=float, default=90.3, help="segundo de la sesión (reloj común de los vídeos)")
    ap.add_argument("--hasta", type=float, default=120.3)
    ap.add_argument("--live", default="live_demo", help="carpeta de run_live.py dentro de la sesión ('' = ninguna)")
    ap.add_argument("--ancho", type=int, default=960, help="ancho de los vídeos de la web (px)")
    ap.add_argument("--crf", type=int, default=28)
    ap.add_argument("--web", default=str(WEB))
    a = ap.parse_args(argv)

    ses = Path(a.sesion)
    cfg = json.loads((ses / a.session_json).read_text(encoding="utf-8"))
    rec = np.load(ses / cfg.get("work_dir", "work") / "reconstruction.npz")
    fps = float(rec["fps"])
    frames = rec["frames"]
    f0, f1 = int(round(a.desde * fps)), int(round(a.hasta * fps))
    sel = (frames >= f0) & (frames < f1)
    if not sel.any():
        raise SystemExit(f"la reconstrucción no tiene frames entre {a.desde} y {a.hasta} s")
    X = rec["X"][sel]
    reproj = rec["reproj_px"][sel]
    fr = frames[sel]
    # tramo continuo: un frame por fotograma del vídeo, NaN donde la reconstrucción no tiene ese frame
    n = f1 - f0
    Xc = np.full((n, X.shape[1], 3), np.nan)
    Xc[fr - f0] = X

    web = Path(a.web)
    camaras, proy, tam_videos = [], {}, 0
    for c in cfg["cameras"]:
        cam, D = load_camera(ses / c["calibration"])
        off = int(c.get("offset_frames", 0))
        uv = proyectar(cam, D, Xc)
        proy[c["name"]] = _r(uv, 1)
        R = np.asarray(cam.R)
        mira = R.T @ np.array([0.0, 0.0, 1.0])
        caja = ventana_seguimiento(uv, int(cam.width), int(cam.height), fps=fps)
        camaras.append({"nombre": c["name"], "centro": _r(cam.center, 2), "mira": _r(mira, 3),
                        "ancho": int(cam.width), "alto": int(cam.height),
                        "video": f"data/pista_video/{c['name']}.mp4",
                        "video_sigue": f"data/pista_video/{c['name']}_sigue.mp4", "caja_sigue": caja.ravel().tolist()})
        tam_videos += recortar_video(ses / c["video"], web / "data" / "pista_video" / f"{c['name']}.mp4",
                                     (f0 + off) / fps, n / fps, a.ancho, a.crf)
        tam_videos += video_seguimiento(ses / c["video"], web / "data" / "pista_video" / f"{c['name']}_sigue.mp4",
                                        f0 + off, caja)

    cruz = suavizar_trayectoria(Xc[:, HORSE_KP.index("withers"), :2], fps)
    datos = {
        "sesion": ses.name, "fps": fps, "n": n, "desde_s": a.desde, "hasta_s": a.hasta,
        "nh": NH, "nombres": HORSE_KP + RIDER_KP,
        "aristas_caballo": [[HORSE_KP.index(p), HORSE_KP.index(q)] for p, q in HORSE_EDGES],
        "aristas_jinete": [[NH + RIDER_KP.index(p), NH + RIDER_KP.index(q)] for p, q in RIDER_EDGES],
        "X": _r(Xc, 3), "proy": proy, "estela": _r(cruz, 2), "camaras": camaras,
        "pista": {"largo": arena.LENGTH, "ancho": arena.WIDTH,
                  "letras": {k: [float(v[0]), float(v[1])] for k, v in arena.LETTERS.items()}},
        "medidas": medidas(Xc, reproj, fps),
        "detectores": cfg.get("detectors", {}),
        "live": avisos_live(ses / a.live, a.desde, a.hasta) if a.live else None,
    }
    out = web / "data" / "pista_local.js"
    out.write_text("window.ROCA_PISTA = " + json.dumps(datos, ensure_ascii=False, separators=(",", ":")) + ";",
                   encoding="utf-8")
    m = datos["medidas"]
    print(f"{out} ({out.stat().st_size / 1e6:.1f} MB) · vídeos {tam_videos / 1e6:.1f} MB · {n} frames · "
          f"caballo en 3D {m['cobertura_caballo']:.0%} · jinete {m['cobertura_jinete']:.0%} · reproyección "
          f"{m['reproyeccion_px_mediana']} px · cascos {m['altura_cascos_m']} m · cruz {m['altura_cruz_m']} m · "
          f"avisos en vivo {len(datos['live']['avisos']) if datos['live'] else '—'}")


if __name__ == "__main__":
    main()
