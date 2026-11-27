"""Caballo guiado por el jinete (roca/detectors/guided.py) con detectores simulados."""
from __future__ import annotations

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from roca.detectors.guided import RiderGuidedDetector, crop_square  # noqa: E402
from roca.detectors.horse import SA_TO_ROCA  # noqa: E402
from roca.core.skeleton import HORSE_KP, RIDER_KP  # noqa: E402

W, H = 640, 360


def _person(cx, top, height):
    """17 puntos COCO de una persona vertical (cabeza arriba), caderas en el índice 11-12."""
    ys = top + height * np.linspace(0, 1, 17)
    xs = cx + 0.15 * height * np.sin(np.arange(17))     # hombros, codos y rodillas a los lados
    kp = np.stack([xs, ys], axis=1)
    kp[11] = kp[12] = [cx, top + 0.55 * height]
    return kp, np.full(17, 0.9)


class FakeRider:
    """Dos personas: un jinete (caderas sobre el caballo) y alguien a pie lejos del caballo."""

    def __init__(self):
        self.people = [_person(150, 60, 120), _person(520, 150, 160)]   # [jinete, a pie]

    def _full(self, img):
        kp = np.stack([p[0] for p in self.people])
        sc = np.stack([p[1] for p in self.people])
        return kp, sc

    def _pose(self, img, boxes):
        b = boxes[0]
        c = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
        i = int(np.argmin([np.linalg.norm(p[0].mean(0) - c) for p in self.people]))
        return self.people[i][0][None], self.people[i][1][None]

    def _to_roca(self, kp, sc):
        out = np.full((len(RIDER_KP), 2), np.nan)
        out[RIDER_KP.index("L_hip")] = kp[11]
        conf = np.zeros(len(RIDER_KP))
        conf[RIDER_KP.index("L_hip")] = sc[11]
        return out, conf


class FakeHorse:
    """Devuelve un caballo sólo en el recorte del jinete (el caballo está en x≈150 de la imagen)."""

    def __init__(self, det):
        sa = sorted({v for v in SA_TO_ROCA.values() if isinstance(v, str)}
                    | {n for v in SA_TO_ROCA.values() if isinstance(v, dict) for n in v["mean"]})
        self.names = sa
        self.det = det
        self.calls = 0

    def __call__(self, crops, fallback):
        self.calls += len(crops)
        out = []
        for g in self.det._last_geo:
            x0, y0, s = g
            if x0 <= 150 <= x0 + s:   # recorte del jinete: caballo bajo sus caderas (y≈150-260 en la imagen)
                pts = np.zeros((len(self.names), 3))
                pts[:, 0] = (np.linspace(90, 210, len(self.names)) - x0) * 640 / s
                pts[:, 1] = (np.linspace(140, 260, len(self.names)) - y0) * 640 / s
                pts[:, 2] = 0.9
                wi = self.names.index("neck_base")
                pts[wi, :2] = [(150 - x0) * 640 / s, (140 - y0) * 640 / s]   # cruz bajo las caderas
                out.append(pts)
            else:
                out.append(None)
        return out


@pytest.fixture
def video(tmp_path):
    p = tmp_path / "v.avi"
    wr = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"MJPG"), 25.0, (W, H))
    for _ in range(6):
        wr.write(np.full((H, W, 3), 90, np.uint8))
    wr.release()
    return p


def test_crop_square_stays_inside_image():
    kp, sc = _person(620, 10, 100)          # persona pegada al borde derecho
    x0, y0, s = crop_square(kp, sc, W, H)
    assert s == 320 and 0 <= x0 and x0 + s <= W and 0 <= y0 and y0 + s <= H


def test_guided_picks_mounted_person_and_ignores_pedestrian(video):
    det = RiderGuidedDetector(FakeRider(), None)
    det.horse = FakeHorse(det)
    orig = det._horse_for

    def spy(img, people):
        det._last_geo = [crop_square(k, s, W, H) for k, s in people]
        return orig(img, people)

    det._horse_for = spy
    hk, hc, rk, rc = det.detect_video(str(video), list(range(6)))
    hip = RIDER_KP.index("L_hip")
    assert (rc[:, hip] > 0).all()
    assert np.allclose(rk[:, hip, 0], 150)                      # el jinete, no la persona a pie (x=520)
    assert (hc[:, HORSE_KP.index("withers")] > 0).all()
    assert det.stats["montado"] == 6 and det.stats["seguido"] >= 4  # tras el primer frame, seguimiento sin búsqueda


class EmptyRider(FakeRider):
    def __init__(self):
        self.people = []
        self.full_calls = 0

    def _full(self, img):
        self.full_calls += 1
        return np.zeros((0, 17, 2)), np.zeros((0, 17))


def test_guided_skips_full_search_when_nobody_in_view(tmp_path):
    p = tmp_path / "vacio.avi"
    wr = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"MJPG"), 25.0, (W, H))
    for _ in range(20):
        wr.write(np.full((H, W, 3), 90, np.uint8))
    wr.release()
    rider = EmptyRider()
    det = RiderGuidedDetector(rider, None, idle_s=0.2)   # 5 frames a 25 fps
    det.horse = lambda crops, fb: []
    hk, hc, rk, rc = det.detect_video(str(p), list(range(20)))
    assert rider.full_calls == 4 and det.stats["omitido"] == 16
    assert np.isnan(hk).all() and (rc == 0).all()
