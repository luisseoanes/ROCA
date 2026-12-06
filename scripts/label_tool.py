"""Etiquetado multivista: marcar cada punto en 1-2 cámaras y que el resto lo reciban proyectado.

1. Preparar un proyecto con los frames elegidos (scripts/select_frames.py), prellenado con la
   reconstrucción del detector para que sólo haya que corregir:
       python scripts/label_tool.py prepare sesion/session.json --selection sesion/seleccion.json --out etiquetado/sesion1
2. Etiquetar en el navegador (sólo en este equipo, http://127.0.0.1:8765):
       python scripts/label_tool.py serve etiquetado/sesion1
   Clic = poner el punto activo en esa vista · clic derecho = quitar ese clic · rueda = zoom · arrastrar = mover
   ←/→ frame · ↑/↓ punto · Espacio = frame revisado · X = punto no visible · F = ampliar la vista bajo el ratón
   C = encuadrar el caballo · R = imagen completa
3. Exportar a DeepLabCut (caballo) y COCO keypoints (jinete):
       python scripts/label_tool.py export etiquetado/sesion1 --horse data/etiquetado/labeled-data --rider data/etiquetado/rider

Sólo se exportan los frames marcados como revisados.
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np  # noqa: E402

from roca.data.labeling import Project, save_rig, write_json_atomic  # noqa: E402
from roca.core.skeleton import HORSE_EDGES, HORSE_KP, RIDER_EDGES, RIDER_KP, edges_idx  # noqa: E402

ALL_KP = HORSE_KP + RIDER_KP
WEB = ROOT / "web" / "label"


# ----------------------------------------------------------------------------- prepare

def cmd_prepare(a):
    import cv2

    from roca.data.dlc_io import read_frames
    from roca.offline.session import load_session, reconstruct

    cfg = load_session(a.session)
    if a.selection:
        sel = json.loads(Path(a.selection).read_text(encoding="utf-8"))
        frames = [int(f) for f in sel["frames"]]
    elif a.frames:
        frames = [int(x) for x in a.frames.split(",")]
    else:
        raise SystemExit("Indica --selection (de select_frames.py) o --frames 10,250,...")
    recon = reconstruct(cfg)
    out = Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    rig, dists = recon["rig"], recon["dists"]
    save_rig(out / "cameras.json", rig, dists)
    base = recon["frames"]
    pos = {int(b): k for k, b in enumerate(base)}
    missing = [f for f in frames if f not in pos]
    if missing:
        raise SystemExit(f"Frames fuera de la sesión: {missing[:5]}... (los índices son de la línea de tiempo de la sesión)")
    video_frames = {}
    for c, cam in enumerate(rig):
        vf = {int(recon["per_cam_frames"][c][pos[f]]): f for f in frames}
        video_frames[cam.name] = [int(recon["per_cam_frames"][c][pos[f]]) for f in frames]
        d = out / "images" / cam.name
        d.mkdir(parents=True, exist_ok=True)
        n = 0
        for vfi, img in read_frames(cfg["cameras"][c]["video"], vf):
            cv2.imwrite(str(d / f"{vf[vfi]}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, a.jpeg_quality])
            n += 1
        print(f"  {cam.name}: {n} imágenes")
    meta = {"session": str(Path(cfg["_path"]).resolve()), "cams": [c.name for c in rig],
            "sizes": {c.name: [c.width, c.height] for c in rig}, "frames": frames, "video_frames": video_frames,
            "joints": ALL_KP, "n_horse": len(HORSE_KP),
            "edges": edges_idx(HORSE_KP, HORSE_EDGES) + [[i + len(HORSE_KP), j + len(HORSE_KP)] for i, j in edges_idx(RIDER_KP, RIDER_EDGES)]}
    write_json_atomic(out / "project.json", meta)
    labels = {}
    if not a.no_prefill:
        X = recon["rec"]["X"]
        for f in frames:
            js = {}
            for k, name in enumerate(ALL_KP):
                x = X[pos[f], k]
                if np.isfinite(x).all():
                    js[name] = {"status": "auto", "X": x.round(4).tolist(), "X_auto": x.round(4).tolist(), "clicks": {}}
            labels[str(f)] = {"done": False, "joints": js}
    if (out / "labels.json").exists() and not a.overwrite:
        print(f"  {out / 'labels.json'} ya existe: se conserva (usa --overwrite para empezar de cero)")
    else:
        write_json_atomic(out / "labels.json", labels)
    print(f"-> {out} ({len(frames)} frames × {len(rig)} cámaras). Siguiente: python scripts/label_tool.py serve {out}")


# ----------------------------------------------------------------------------- serve

class Handler(BaseHTTPRequestHandler):
    project: Project = None
    lock = threading.Lock()

    def log_message(self, fmt, *args):  # silencioso
        pass

    def _send(self, code: int, body: bytes, ctype: str = "application/json"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, data, code: int = 200):
        self._send(code, json.dumps(data, ensure_ascii=False).encode("utf-8"))

    def _file(self, path: Path):
        if not path.is_file():
            return self._send(404, b"no encontrado", "text/plain")
        self._send(200, path.read_bytes(), mimetypes.guess_type(str(path))[0] or "application/octet-stream")

    def do_GET(self):
        p = unquote(urlparse(self.path).path)
        P = self.project
        if p in ("/", "/index.html"):
            return self._file(WEB / "index.html")
        if p in ("/label.js", "/label.css"):
            return self._file(WEB / p[1:])
        if p == "/api/project":
            return self._json({**P.meta, "progress": P.progress()})
        if p.startswith("/api/frame/"):
            with self.lock:
                return self._json(P.frame_view(p.rsplit("/", 1)[1]))
        if p.startswith("/img/"):
            parts = p.split("/")
            if len(parts) == 4 and parts[2] in P.cams and parts[3].endswith(".jpg") and parts[3][:-4].isdigit():
                return self._file(P.dir / "images" / parts[2] / parts[3])
        self._send(404, b"no encontrado", "text/plain")

    def do_POST(self):
        p = urlparse(self.path).path
        P = self.project
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            f = str(body["frame"])
            if f not in {str(x) for x in P.meta["frames"]}:
                return self._json({"error": "frame desconocido"}, 400)
            with self.lock:
                if p == "/api/point":
                    if body["joint"] not in P.joints or body["cam"] not in P.cams:
                        return self._json({"error": "punto o cámara desconocidos"}, 400)
                    P.set_click(f, body["joint"], body["cam"], body.get("uv"))
                elif p == "/api/absent":
                    P.set_absent(f, body["joint"], bool(body.get("absent", True)))
                elif p == "/api/done":
                    P.labels.setdefault(f, {"done": False, "joints": {}})["done"] = bool(body.get("done", True))
                else:
                    return self._json({"error": "ruta desconocida"}, 404)
                P.save()
                return self._json({**P.frame_view(f), "progress": P.progress()})
        except (KeyError, ValueError, TypeError) as e:
            return self._json({"error": str(e)}, 400)


def cmd_serve(a):
    Handler.project = Project(a.folder)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    pr = Handler.project.progress()
    print(f"Etiquetado: http://127.0.0.1:{a.port}  ({pr['done']}/{pr['total']} frames revisados). Ctrl+C para salir.")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nGuardado en", Path(a.folder) / "labels.json")


# ----------------------------------------------------------------------------- export

def cmd_export(a):
    import shutil

    from roca.data.dlc_io import write_coco_keypoints, write_collected_data

    P = Project(a.folder)
    pts = P.exported_points(a.include_unreviewed)
    if not pts:
        raise SystemExit("No hay frames revisados (marca cada frame con Espacio en la herramienta)")
    nh = P.meta["n_horse"]
    name = Path(P.meta["session"]).parent.name
    if a.horse:
        total = 0
        for c in P.cams:
            folder = Path(a.horse) / f"{name}_{c}_manual"
            folder.mkdir(parents=True, exist_ok=True)
            rows = []
            for f, per_cam in pts.items():
                kp = per_cam[c][:nh]
                if np.isfinite(kp[:, 0]).sum() < a.min_points:
                    continue
                vf = P.meta["video_frames"][c][P.meta["frames"].index(int(f))]
                fn = f"img{vf:05d}.jpg"
                shutil.copyfile(P.dir / "images" / c / f"{f}.jpg", folder / fn)
                rows.append((fn, kp))
            if rows:
                write_collected_data(folder, rows, HORSE_KP, a.scorer)
                total += len(rows)
            else:
                shutil.rmtree(folder, ignore_errors=True)
        hechas = {f"{name}_{c}_manual": {"caballo": a.caballo or name, "toma": name, "camara": c}
                  for c in P.cams if (Path(a.horse) / f"{name}_{c}_manual").exists()}
        if hechas:
            from roca.entrenamiento.datos import escribir_manifiesto

            # Caballo y licencia: el entrenamiento reserva caballos enteros para la prueba y lleva el linaje de
            # licencias hasta el modelo. Sin --caballo, cada sesión cuenta como un caballo distinto.
            escribir_manifiesto(a.horse, a.fuente or Path(a.horse).resolve().parent.name, a.licencia, "manual", hechas,
                                fps=float(P.meta.get("fps", 30.0)), origen=f"etiquetado manual de {name}")
        print(f"Caballo: {total} imágenes -> {a.horse}")
    if a.rider:
        out = Path(a.rider)
        (out / "images").mkdir(parents=True, exist_ok=True)
        items = []
        for f, per_cam in pts.items():
            for c in P.cams:
                kp = per_cam[c][nh:]
                if np.isfinite(kp[:, 0]).sum() < 6:
                    continue
                fn = f"{name}_{c}_{f}.jpg"
                shutil.copyfile(P.dir / "images" / c / f"{f}.jpg", out / "images" / fn)
                w, h = P.meta["sizes"][c]
                items.append({"file_name": f"images/{fn}", "width": w, "height": h, "kp": kp})
        write_coco_keypoints(out / "rider_manual.json", items, RIDER_KP, edges_idx(RIDER_KP, RIDER_EDGES))
        print(f"Jinete: {len(items)} imágenes -> {out / 'rider_manual.json'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("session")
    p.add_argument("--selection", help="JSON de scripts/select_frames.py")
    p.add_argument("--frames", help="alternativa: índices de la sesión separados por comas")
    p.add_argument("--out", required=True)
    p.add_argument("--no-prefill", action="store_true", help="no prellenar con la reconstrucción del detector")
    p.add_argument("--overwrite", action="store_true", help="descartar las etiquetas existentes")
    p.add_argument("--jpeg-quality", type=int, default=92)
    p = sub.add_parser("serve")
    p.add_argument("folder")
    p.add_argument("--port", type=int, default=8765)
    p = sub.add_parser("export")
    p.add_argument("folder")
    p.add_argument("--horse", help="carpeta labeled-data/ de DeepLabCut")
    p.add_argument("--rider", help="carpeta de salida COCO keypoints del jinete")
    p.add_argument("--min-points", type=int, default=8, help="puntos del caballo mínimos por imagen")
    p.add_argument("--scorer", default="roca")
    p.add_argument("--include-unreviewed", action="store_true", help="exportar también frames no revisados (sólo clics manuales)")
    p.add_argument("--caballo", default=None, help="nombre del caballo (para no mezclar caballos entre entrenamiento y "
                   "prueba); por defecto, el nombre de la sesión")
    p.add_argument("--licencia", default="propia", choices=("propia", "cc-by", "revisar", "no_comercial"),
                   help="propia: grabación propia con consentimiento firmado para uso comercial")
    p.add_argument("--fuente", default=None, help="nombre de la fuente en fuente.json (por defecto, la carpeta)")
    a = ap.parse_args()
    {"prepare": cmd_prepare, "serve": cmd_serve, "export": cmd_export}[a.cmd](a)


if __name__ == "__main__":
    main()
