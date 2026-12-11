"""Genera un único HTML autónomo para enviar (dist/ROCA.html).

Incrusta en index.html: styles.css, app.js, demo.js, los datos (data/report.js, data/motion.js, si existen
data/pferd.js y la pista real de data/pista_local.js con sus vídeos)
y Three.js (copia local en web/vendor/, r147, licencia MIT). El resultado se abre con doble clic, sin
servidor y sin conexión a internet, y se genera también sin internet.

Uso: python scripts/build_standalone.py
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
OUT = ROOT / "dist" / "ROCA.html"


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


def pista_con_videos(local: Path) -> str:
    """pista_local.js (scripts/demo_pista.py) con sus vídeos incrustados en base64. Ya vienen recomprimidos para la
    web (~10 MB los cuatro), así que no se vuelven a comprimir."""
    import base64
    import json

    code = local.read_text(encoding="utf-8")
    prefix = "window.ROCA_PISTA = "
    data = json.loads(code[len(prefix):].rstrip().rstrip(";"))
    total = 0
    for c in data.get("camaras", []):
        for k in ("video", "video_sigue"):
            src = WEB / c[k]
            if src.exists():
                raw = src.read_bytes()
                total += len(raw)
                c[k] = "data:video/mp4;base64," + base64.b64encode(raw).decode()
    print(f"Pista real: vídeos incrustados ({total / 1e6:.1f} MB)")
    return prefix + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";"


def main():
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--incluir-local", action="store_true",
                    help="incluye el visor 3D y los vídeos de PFERD (datos derivados: sólo uso interno, no redistribuir)")
    ap.add_argument("--sin-pista", action="store_true", help="sin la grabación real de la pista (vídeo de personas)")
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

    # pista real (grabación propia, vídeo de personas reales): va en el archivo único, que se envía a mano; no se
    # sube a git (ver .gitignore)
    pista_tag = '<script src="data/pista_local.js"></script>'
    pista = WEB / "data" / "pista_local.js"
    html = html.replace(pista_tag, js_tag(pista_con_videos(pista)) if pista.exists() and not a.sin_pista else "")

    css = (WEB / "styles.css").read_text(encoding="utf-8")
    html = html.replace('<link rel="stylesheet" href="styles.css">', "<style>\n" + css + "\n</style>")

    for name in ("data/report.js", "data/motion.js", "data/pferd.js",
                 "vendor/three.min.js", "vendor/OrbitControls.js", "app.js", "demo.js"):
        tag = f'<script src="{name}"></script>'
        assert tag in html, f"no se encontró {tag} en index.html"
        if not (WEB / name).exists():  # data/pferd.js es opcional (validación con PFERD)
            html = html.replace(tag, "")
            continue
        code = (WEB / name).read_text(encoding="utf-8")
        html = html.replace(tag, js_tag(code))

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    sin_conexion = 'src="http' not in html  # ningún script ni estilo cargado de internet
    print(f"{out} ({out.stat().st_size / 1e6:.1f} MB) · funciona sin conexión: {'sí' if sin_conexion else 'no'}")


if __name__ == "__main__":
    main()
