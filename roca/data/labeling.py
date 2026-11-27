"""Proyecto de etiquetado multivista: estado y geometría (sin interfaz; la usa scripts/label_tool.py).

Idea: cada punto se fija en 3D, no en cada imagen. El etiquetador marca el punto en una o dos vistas y
el resto de cámaras lo reciben proyectado. Un punto de cada frame puede estar:
  auto     prellenado con la reconstrucción del detector (sin revisar)
  manual   el etiquetador ha hecho clic en >= 1 vista
  absent   no se puede saber dónde está (fuera de todas las vistas, totalmente tapado)
Con 1 clic: el punto se mueve sobre el rayo de ese clic hasta lo más cercano a su posición anterior
(corrige la vista sin perder la profundidad). Con >= 2 clics: triangulación de los clics.
Un frame marcado como "revisado" (done) da por buenos sus puntos auto al exportar.

Disco (carpeta del proyecto):
  project.json   cámaras, frames, puntos
  cameras.json   K, D, R, t, tamaño de cada cámara
  images/<cámara>/<frame>.jpg
  labels.json    {frame: {"done": bool, "joints": {nombre: {"status", "X", "clicks": {cámara: [u, v]}}}}}
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from ..core.camera import Camera
from .multiview import epipolar_curve, in_image, project_distorted, triangulate_clicks, undistort


def load_rig(path: str | Path) -> tuple[list[Camera], list]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    rig, dists = [], []
    for d in data:
        rig.append(Camera(d["name"], np.array(d["K"], float), np.array(d["R"], float), np.array(d["t"], float),
                          int(d["width"]), int(d["height"])))
        dists.append(np.array(d["D"], float) if d.get("D") else None)
    return rig, dists


def save_rig(path: str | Path, rig: list[Camera], dists: list) -> None:
    data = [{"name": c.name, "K": c.K.tolist(), "R": c.R.tolist(), "t": c.t.tolist(), "width": c.width,
             "height": c.height, "D": [] if D is None else np.asarray(D, float).ravel().tolist()} for c, D in zip(rig, dists)]
    Path(path).write_text(json.dumps(data, indent=1), encoding="utf-8")


def write_json_atomic(path: str | Path, data) -> None:
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def closest_on_ray(cam: Camera, D, uv, X0: np.ndarray) -> np.ndarray:
    """Punto del rayo del píxel uv (con distorsión) más cercano a X0."""
    u = undistort(cam, D, np.array(uv, float))
    d = cam.R.T @ np.linalg.solve(cam.K, np.array([u[0], u[1], 1.0]))
    d /= np.linalg.norm(d)
    C = cam.center
    s = max(0.1, float(np.dot(np.asarray(X0, float) - C, d)))
    return C + s * d


class Project:
    def __init__(self, folder: str | Path):
        self.dir = Path(folder)
        self.meta = json.loads((self.dir / "project.json").read_text(encoding="utf-8"))
        self.rig, self.dists = load_rig(self.dir / "cameras.json")
        self.cams = [c.name for c in self.rig]
        self.joints = self.meta["joints"]
        p = self.dir / "labels.json"
        self.labels = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

    def save(self) -> None:
        write_json_atomic(self.dir / "labels.json", self.labels)

    # ------------------------------------------------------------------ estado
    def joint(self, frame: str, joint: str) -> dict:
        fr = self.labels.setdefault(str(frame), {"done": False, "joints": {}})
        return fr["joints"].setdefault(joint, {"status": "auto", "X": None, "clicks": {}})

    def recompute(self, frame: str, joint: str) -> dict:
        j = self.joint(frame, joint)
        clicks = {self.cams.index(c): uv for c, uv in j["clicks"].items() if c in self.cams}
        j["err_px"] = None
        if len(clicks) >= 2:
            X, err = triangulate_clicks(self.rig, self.dists, clicks)
            if X is not None:
                j["X"], j["err_px"] = X.tolist(), round(err, 2)
            j["status"] = "manual"
        elif len(clicks) == 1:
            (c, uv), = clicks.items()
            X0 = j.get("X") if j.get("X") is not None else j.get("X_auto")
            # sin posición previa no hay profundidad: el clic se ve en su vista y las demás esperan al 2º clic
            j["X"] = None if X0 is None else closest_on_ray(self.rig[c], self.dists[c], uv, np.array(X0, float)).tolist()
            j["status"] = "manual"
        else:
            j["status"] = "absent" if j.get("status") == "absent" else "auto"
            j["X"] = j.get("X_auto")
        return j

    def set_click(self, frame: str, joint: str, cam: str, uv) -> dict:
        j = self.joint(frame, joint)
        if uv is None:
            j["clicks"].pop(cam, None)
        else:
            j["clicks"][cam] = [round(float(uv[0]), 2), round(float(uv[1]), 2)]
            if j.get("status") == "absent":
                j["status"] = "manual"
        return self.recompute(frame, joint)

    def set_absent(self, frame: str, joint: str, absent: bool) -> dict:
        j = self.joint(frame, joint)
        if absent:
            j.update({"status": "absent", "clicks": {}})
        else:
            j["status"] = "auto"
            self.recompute(frame, joint)
        return j

    # ------------------------------------------------------------------ vistas
    def projections(self, X, nd: int | None = 1) -> dict:
        """{cámara: [u, v] con distorsión o None si cae fuera}. nd: decimales (None = sin redondear, para exportar)."""
        out = {}
        if X is None:
            return {c: None for c in self.cams}
        for cam, D in zip(self.rig, self.dists):
            uv, front = project_distorted(cam, D, np.asarray(X, float)[None])
            ok = bool(front[0] and in_image(cam, uv[0], 0.0))
            u, v = float(uv[0, 0]), float(uv[0, 1])
            out[cam.name] = ([u, v] if nd is None else [round(u, nd), round(v, nd)]) if ok else None
        return out

    def frame_view(self, frame: str) -> dict:
        """Todo lo que la interfaz necesita para dibujar un frame."""
        fr = self.labels.get(str(frame), {"done": False, "joints": {}})
        joints = {}
        for name in self.joints:
            j = fr["joints"].get(name, {"status": "auto", "X": None, "clicks": {}})
            item = {"status": j.get("status", "auto"), "clicks": j.get("clicks", {}), "err_px": j.get("err_px"),
                    "proj": self.projections(j.get("X")) if j.get("status") != "absent" else {c: None for c in self.cams}}
            if len(j.get("clicks", {})) == 1:
                (c, uv), = j["clicks"].items()
                src = self.cams.index(c)
                item["epi"] = {d: epipolar_curve(self.rig, self.dists, src, uv, k).round(1).tolist()
                               for k, d in enumerate(self.cams) if k != src}
            joints[name] = item
        return {"frame": str(frame), "done": fr.get("done", False), "joints": joints}

    def progress(self) -> dict:
        frames = [str(f) for f in self.meta["frames"]]
        return {"done": sum(1 for f in frames if self.labels.get(f, {}).get("done")), "total": len(frames),
                "manual_points": sum(1 for f in frames for j in self.labels.get(f, {}).get("joints", {}).values()
                                     if j.get("status") == "manual")}

    # ------------------------------------------------------------------ exportación
    def exported_points(self, include_unreviewed: bool = False) -> dict[str, dict[str, np.ndarray]]:
        """{frame: {cámara: kp (J,2) con distorsión, NaN = sin etiqueta}} de los frames revisados.

        En las vistas donde el etiquetador hizo clic se usa el clic tal cual; en el resto, la proyección.
        Los puntos auto sólo cuentan en frames marcados como revisados (o con include_unreviewed).
        """
        out = {}
        for f in self.meta["frames"]:
            fr = self.labels.get(str(f))
            if not fr or not (fr.get("done") or include_unreviewed):
                continue
            per_cam = {c: np.full((len(self.joints), 2), np.nan) for c in self.cams}
            for k, name in enumerate(self.joints):
                j = fr["joints"].get(name)
                if not j or j.get("status") == "absent" or j.get("X") is None:
                    continue
                if j.get("status") == "auto" and not fr.get("done"):
                    continue
                proj = self.projections(j["X"], nd=None)
                for c in self.cams:
                    uv = j["clicks"].get(c) or proj.get(c)
                    if uv is not None:
                        per_cam[c][k] = uv
            out[str(f)] = per_cam
        return out
