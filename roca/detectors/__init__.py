"""Detectores 2D de keypoints (caballo y jinete) sobre vídeo real."""
from __future__ import annotations

from pathlib import Path

from .base import Detector, apply_mapping


def build(kind: str, cfg: dict, work_dir: str | Path) -> Detector:
    """Crea un detector a partir de la sección `detectors.<horse|rider>` del session.json."""
    t = cfg.get("type")
    if kind == "rider" and t == "none":
        return NoRider()
    if kind == "rider" and t == "rtmpose":
        from .rider import RTMPoseRider
        return RTMPoseRider(mode=cfg.get("mode", "balanced"), backend=cfg.get("backend", "onnxruntime"),
                            device=cfg.get("device", "cpu"), model=cfg.get("model", "wholebody"),
                            pose=cfg.get("pose"), pose_input_size=cfg.get("pose_input_size"),
                            track=cfg.get("track", True), start_frames=cfg.get("start_frames", 25),
                            recheck_s=cfg.get("recheck_s", 5.0), lost_full_s=cfg.get("lost_full_s", 2.0))
    if kind == "horse" and t == "superanimal":
        from .horse import SuperAnimalHorse
        return SuperAnimalHorse(Path(work_dir) / "dlc", model_name=cfg.get("model_name", "hrnet_w32"),
                                detector_name=cfg.get("detector_name", "fasterrcnn_resnet50_fpn_v2"),
                                device=cfg.get("device"), max_individuals=cfg.get("max_individuals", 2),
                                batch_size=cfg.get("batch_size", 8), bbox_threshold=cfg.get("bbox_threshold", 0.5))
    if kind == "horse" and t == "dlc_project":
        from .horse import DLCProjectHorse
        return DLCProjectHorse(cfg["config"], Path(work_dir) / "dlc", shuffle=cfg.get("shuffle", 1),
                               device=cfg.get("device"), batch_size=cfg.get("batch_size", 8))
    raise ValueError(f"Detector desconocido para {kind}: {cfg!r}. "
                     "Caballo: superanimal | dlc_project | rider_guided. Jinete: rtmpose | none.")


def build_guided(horse_cfg: dict, rider_cfg: dict):
    """Detector conjunto caballo+jinete con el caballo buscado bajo cada persona (ver detectors/guided.py)."""
    from .guided import RiderGuidedDetector, SuperAnimalCrops
    if rider_cfg.get("type", "rtmpose") != "rtmpose":
        raise ValueError("El modo rider_guided necesita el detector de jinete rtmpose")
    rider = build("rider", {**rider_cfg, "type": "rtmpose"}, ".")
    crops = SuperAnimalCrops(model_name=horse_cfg.get("model_name", "hrnet_w32"),
                             detector_name=horse_cfg.get("detector_name", "fasterrcnn_mobilenet_v3_large_fpn"),
                             device=horse_cfg.get("device") or "cpu", bbox_threshold=horse_cfg.get("bbox_threshold", 0.1))
    return RiderGuidedDetector(rider, crops, max_people=horse_cfg.get("max_people", 3),
                               crop_px=horse_cfg.get("crop_px", 640), lost_full_s=rider_cfg.get("lost_full_s", 2.0))


class NoRider:
    """Sesión sin jinete (caballo a la mano, datasets como PFERD): no devuelve ningún punto."""

    def __init__(self):
        from ..core.skeleton import RIDER_KP
        self.names = RIDER_KP

    def detect_video(self, path, frames, context=None):
        import numpy as np
        return np.full((len(frames), len(self.names), 2), np.nan), np.zeros((len(frames), len(self.names)))


__all__ = ["Detector", "NoRider", "apply_mapping", "build", "build_guided"]
