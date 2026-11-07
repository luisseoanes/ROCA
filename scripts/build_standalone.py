"""Genera un único HTML autónomo para enviar (dist/ROCA.html).

Incrusta en index.html: styles.css, app.js, los datos (data/report.js, data/motion.js y, si existe, data/pferd.js)
y Three.js (descargado de jsdelivr). El resultado se abre con doble clic, sin
servidor y sin conexión a internet.

Uso: python scripts/build_standalone.py
"""
from __future__ import annotations

import re
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
OUT = ROOT / "dist" / "ROCA.html"
CDN_RE = re.compile(r'<script src="(https://cdn\.jsdelivr\.net/npm/three@[^"]+)"></script>')


def js_tag(code: str) -> str:
    # evita cerrar la etiqueta <script> antes de tiempo si el código contiene "</script"
    return "<script>\n" + code.replace("</script", "<\\/script") + "\n</script>"


def local_with_videos(local: Path, width: int) -> str:
    """pferd_local.js con los vídeos recomprimidos e incrustados en base64 (archivo único)."""
    import base64
    import json
    import subprocess
    import tempfile

    code = local.read_text(encoding="utf-8")
    prefix = "window.ROCA_PFERD_LOCAL = "
    data = json.loads(code[len(prefix):].rstrip().rstrip(";"))
    try:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        ffmpeg = None
    total = 0
    for run, rel in list(data.get("videos", {}).items()):
        src = WEB / rel
        if not src.exists():
            del data["videos"][run]
            continue
        if ffmpeg:
            with tempfile.TemporaryDirectory() as td:
                dst = Path(td) / "v.mp4"
                subprocess.run([ffmpeg, "-loglevel", "error", "-y", "-i", str(src), "-vf", f"scale={width}:-2",
                                "-c:v", "libx264", "-crf", "30", "-preset", "slow", "-pix_fmt", "yuv420p",
                                "-movflags", "+faststart", "-an", str(dst)], check=True)
                raw = dst.read_bytes()
        else:
            print("Aviso: sin imageio-ffmpeg, los vídeos se incrustan sin recomprimir")
            raw = src.read_bytes()
        total += len(raw)
        data["videos"][run] = "data:video/mp4;base64," + base64.b64encode(raw).decode()
    print(f"Vídeos incrustados: {len(data.get('videos', {}))} ({total / 1e6:.1f} MB)")
    return prefix + json.dumps(data, separators=(",", ":")) + ";"


def main():
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--incluir-local", action="store_true",
                    help="incluye el visor 3D y los vídeos de PFERD (datos derivados: sólo uso interno, no redistribuir)")
    ap.add_argument("--video-ancho", type=int, default=720, help="ancho de los vídeos incrustados (px)")
    a = ap.parse_args()
    out = OUT.with_name("ROCA_completo.html") if a.incluir_local else OUT
    html = (WEB / "index.html").read_text(encoding="utf-8")
    local_tag = '<script src="data/pferd_local.js"></script>'
    local = WEB / "data" / "pferd_local.js"
    if a.incluir_local and local.exists():
        html = html.replace(local_tag, js_tag(local_with_videos(local, a.video_ancho)))
    else:
        html = html.replace(local_tag, "")

    css = (WEB / "styles.css").read_text(encoding="utf-8")
    html = html.replace('<link rel="stylesheet" href="styles.css">', "<style>\n" + css + "\n</style>")

    for name in ("data/report.js", "data/motion.js", "data/pferd.js", "app.js"):
        tag = f'<script src="{name}"></script>'
        assert tag in html, f"no se encontró {tag} en index.html"
        if not (WEB / name).exists():  # data/pferd.js es opcional (validación con PFERD)
            html = html.replace(tag, "")
            continue
        code = (WEB / name).read_text(encoding="utf-8")
        html = html.replace(tag, js_tag(code))

    offline = True
    for url in CDN_RE.findall(html):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                code = r.read().decode("utf-8")
            html = html.replace(f'<script src="{url}"></script>', js_tag(code))
        except Exception as exc:  # sin internet: se deja el enlace al CDN
            offline = False
            print(f"Aviso: no se pudo incrustar {url} ({exc}); el visor 3D necesitará conexión.")

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    print(f"{out} ({out.stat().st_size / 1e6:.1f} MB) · funciona sin conexión: {'sí' if offline else 'no'}")


if __name__ == "__main__":
    main()
