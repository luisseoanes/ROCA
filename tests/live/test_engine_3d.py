"""El 3D de después que lanza el modo en vivo (agente roca-integrador, VERIFICACION F2).

Una clase libre (o una reprise incompleta) no sigue la hoja: `segmentation` no encuentra los ejercicios. Antes eso
tumbaba `run_session` sin dejar ni la reconstrucción ni el informe. Ahora la reconstrucción se guarda antes de
analizar y el informe degrada a "sesión libre, sin nota", con los avisos dados en vivo en la línea de tiempo.
"""
import json

import numpy as np

from roca import session as S
from roca.core.camera import Camera
from roca.offline.protocol import DEMO_PROFILE
from roca.offline.report import build_report, write_web_data
from roca.data.synth import simulate_ride


def _fake_reconstruct(X, fps):
    F = X.shape[0]

    def rec(cfg, detectors=None, log=print):
        cam = Camera("CAM1", np.eye(3), np.eye(3), np.zeros(3), 64, 36, fps, {})
        return {"X": X, "fps": fps, "frames": np.arange(F), "offsets": [0, 0], "rig": [cam, cam],
                "rec": {"reproj_px": np.zeros((F, X.shape[1])), "n_inliers": np.full((F, X.shape[1]), 2)},
                "quality": {"real": True}}
    return rec


def test_sesion_libre_guarda_3d_e_informe_sin_nota(tmp_path, monkeypatch):
    gt = simulate_ride(DEMO_PROFILE)
    fps = gt["fps"]
    X = np.concatenate([gt["horse"], gt["rider"]], axis=1)[: int(40 * fps)]   # solo 40 s: reprise incompleta
    monkeypatch.setattr(S, "reconstruct", _fake_reconstruct(X, fps))
    work = tmp_path / "work"
    work.mkdir()
    (work / "cues.json").write_text(json.dumps({"emitidos": [
        {"t": 30.0, "t_informe": 12.5, "key": "talon_abajo", "text": "Talón abajo", "category": "jinete",
         "priority": 3}]}), encoding="utf-8")
    logs = []
    out = S.run_session({"work_dir": str(work)}, log=logs.append, save_npz=work / "reconstruction.npz")
    assert (work / "reconstruction.npz").exists()
    assert np.load(work / "reconstruction.npz")["X"].shape == X.shape
    assert any("sesión libre" in m for m in logs), logs
    assert out["analysis"]["free"] and out["score"]["percent"] is None and out["opportunities"] == []
    assert out["analysis"]["by_gait"], "los aires se analizan aunque no haya reprise"
    rep = build_report(out, {"synthetic": False})
    assert rep["meta"]["free"] and "libre" in rep["meta"]["test"].lower()
    assert rep["cues"] == [{"t": 12.5, "key": "talon_abajo", "text": "Talón abajo", "category": "jinete",
                            "priority": 3}], "cues.json junto a la reconstrucción"
    p1, p2 = write_web_data(out, tmp_path / "web", {"synthetic": False})
    assert p1.exists() and p2.exists()


def test_reprise_completa_sigue_con_nota(monkeypatch):
    """La reprise completa no cambia: nota normal, sin marca de sesión libre."""
    gt = simulate_ride(DEMO_PROFILE)
    X = np.concatenate([gt["horse"], gt["rider"]], axis=1)
    monkeypatch.setattr(S, "reconstruct", _fake_reconstruct(X, gt["fps"]))
    out = S.run_session({"work_dir": "/nonexistent"}, log=lambda m: None)
    assert out["score"]["percent"] is not None and not out["analysis"].get("free")
    assert "free" not in build_report(out)["meta"]
