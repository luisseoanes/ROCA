"""Los contratos y el mundo sintético de la fábrica funcionan (estos tests pasan desde el principio)."""
import numpy as np

from roca.live.contracts import N_ALL, N_H, N_R, Detection2D, empty_state
from tests.live.conftest import detections_at, gt_state, inject_lean, find_stable_segment


def test_dimensiones():
    assert (N_H, N_R, N_ALL) == (26, 18, 44)
    s = empty_state()
    assert s.X.shape == (44, 3) and s.horse.shape == (26, 3) and s.rider.shape == (18, 3)
    d = Detection2D.empty(0, 0, 0.0, 0.0)
    assert d.horse_kp.shape == (26, 2) and d.rider_kp.shape == (18, 2)


def test_mundo_sintetico(demo_world):
    w = demo_world
    F = w["X"].shape[0]
    assert F > 60 * w["fps"] and len(w["rig"]) == 6
    dets = detections_at(w, F // 2)
    assert len(dets) == 6 and sum(np.isfinite(d.horse_kp).any() for d in dets) >= 4
    st = gt_state(w, F // 2)
    assert np.isfinite(st.horse_xy).all()


def test_inyectar_inclinacion(demo_world):
    w = demo_world
    f0, f1 = find_stable_segment(w, "trot", 6.0)
    X = inject_lean(w, f0, f0 + 10, -15.0)
    assert np.allclose(X[f0 + 20], w["X"][f0 + 20])
    assert not np.allclose(X[f0 + 5], w["X"][f0 + 5])
