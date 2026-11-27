"""Tests del reentrenamiento eficiente: suavizado Kalman, pseudo-etiquetas multivista, selección de
frames, etiquetado multivista, jinete de cuerpo completo y comparación con jueces.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from roca.detectors.base import apply_mapping  # noqa: E402
from roca.detectors.rider import WHOLEBODY133, WHOLEBODY_TO_ROCA  # noqa: E402
from roca.metrics.posture import rider_leg_and_hands  # noqa: E402
from roca.metrics.kinematics import horse_frame  # noqa: E402
from roca.data.multiview import (accepted_points, epipolar_curve, frame_scores, pick_label_frames,  # noqa: E402
                            pose_features, project_distorted, pseudo_labels, select_frames, triangulate_clicks)
from roca.offline.pipeline import triangulate_session  # noqa: E402
from roca.offline.protocol import IDEAL_PROFILE  # noqa: E402
from roca.core.skeleton import HORSE_KP, RIDER_KP, hidx  # noqa: E402
from roca.core.smoothing import kalman_smooth, q_for_names  # noqa: E402
from roca.data.synth import make_rig, simulate_ride  # noqa: E402

FPS = 50.0


def _traj(F=400, J=3, seed=0):
    t = np.arange(F) / FPS
    X = np.zeros((F, J, 3))
    for j in range(J):
        X[:, j, 0] = 3.0 * t + 0.3 * np.sin(2 * np.pi * (1.5 + j) * t)
        X[:, j, 1] = 0.2 * np.cos(2 * np.pi * 1.0 * t + j)
        X[:, j, 2] = 1.0 + 0.1 * np.sin(2 * np.pi * 2.0 * t)
    return X


# ----------------------------------------------------------------------------- Kalman

def test_kalman_beats_raw_and_rejects_outliers():
    rng = np.random.default_rng(1)
    G = _traj()
    Y = G + rng.normal(0, 0.02, G.shape)
    out_idx = (np.array([50, 120, 300]), np.array([0, 1, 2]))
    Y[out_idx] += 0.8  # saltos de 80 cm (confusión de patas)
    Y[200:210, 0] = np.nan  # hueco corto
    Y[250:300, 1] = np.nan  # hueco largo (1 s)
    sig = np.full(G.shape[:2], 0.02)
    k = kalman_smooth(Y, sig, FPS, np.full(3, 100.0), max_gap_s=0.6)
    e_raw = np.nanmean(np.linalg.norm(Y - G, axis=-1))
    e_k = np.nanmean(np.linalg.norm(k["X"] - G, axis=-1))
    assert e_k < 0.6 * e_raw
    assert all(k["rejected"][f, j] for f, j in zip(*out_idx))
    assert np.isfinite(k["X"][200:210, 0]).all()           # hueco corto relleno
    assert np.isnan(k["X"][260:290, 1]).all()               # hueco largo sin inventar
    assert np.nanmax(np.linalg.norm(k["X"][200:210, 0] - G[200:210, 0], axis=-1)) < 0.1
    # la varianza crece dentro del hueco
    assert k["var"][205, 0] > k["var"][100, 0]


def test_q_table():
    q = q_for_names(["LF_hoof", "withers", "L_hand"])
    assert q[0] > q[2] > q[1]


def test_triangulate_session_kalman_option():
    rng = np.random.default_rng(2)
    rig = make_rig(6)
    G = _traj(200, 2) + np.array([20.0, 0.0, 0.0])
    uv = np.stack([cam.project(G)[0] for cam in rig]) + rng.normal(0, 1.5, (6, 200, 2, 2))
    a = triangulate_session(rig, uv, FPS, smoother="butterworth", names=["withers", "LF_hoof"])
    b = triangulate_session(rig, uv, FPS, smoother={"type": "kalman"}, names=["withers", "LF_hoof"])
    assert "X_std" in b and np.isfinite(b["X_std"]).all()
    raw = np.nanmean(np.linalg.norm(a["X_raw"] - G, axis=-1))
    for r in (a, b):
        assert np.nanmean(np.linalg.norm(r["X"] - G, axis=-1)) < 0.6 * raw


# ----------------------------------------------------------------------------- geometría

def test_project_distorted_matches_opencv():
    cv2 = pytest.importorskip("cv2")
    cam = make_rig(6)[0]
    D = np.array([-0.12, 0.03, 0.0005, -0.0004, 0.01])
    X = np.random.default_rng(3).uniform([5, -8, 0], [35, 8, 2.5], (50, 3))
    ours, _ = project_distorted(cam, D, X)
    rvec, _ = cv2.Rodrigues(cam.R)
    ref, _ = cv2.projectPoints(X, rvec, cam.t, cam.K, D)
    assert np.abs(ours - ref.reshape(-1, 2)).max() < 1e-6


def test_triangulate_clicks_and_epipolar():
    pytest.importorskip("cv2")
    rig = make_rig(6)
    D = [np.array([-0.1, 0.02, 0, 0, 0])] * 6
    X = np.array([18.0, 2.0, 1.4])
    clicks = {c: project_distorted(rig[c], D[c], X[None])[0][0] for c in (0, 4)}
    Xt, err = triangulate_clicks(rig, D, clicks)
    assert np.linalg.norm(Xt - X) < 1e-3 and err < 1e-3
    curve = epipolar_curve(rig, D, 0, clicks[0], 5)
    true5 = project_distorted(rig[5], D[5], X[None])[0][0]
    assert np.min(np.linalg.norm(curve - true5, axis=1)) < 40  # la curva pasa cerca (muestreo discreto)


# ----------------------------------------------------------------------------- pseudo-etiquetas y selección

@pytest.fixture(scope="module")
def recon():
    """Reconstrucción sintética con una cámara que confunde un casco (outlier) en algunos frames."""
    rng = np.random.default_rng(4)
    gt = simulate_ride(IDEAL_PROFILE, fps=FPS, seed=3)
    G = gt["horse"][:300]
    rig = make_rig(6)
    uv = np.stack([cam.project(G)[0] for cam in rig]) + rng.normal(0, 1.0, (6, 300, len(HORSE_KP), 2))
    lf = [hidx(f"LF_{n}") for n in ("knee", "fetlock", "hoof")]
    rf = [hidx(f"RF_{n}") for n in ("knee", "fetlock", "hoof")]
    uv[2, 100:140, lf + rf] = uv[2, 100:140, rf + lf]  # cámara 2 intercambia las manos (confusión típica)
    uv[3, 150:170, hidx("RF_knee")] = np.nan  # cámara 3 no ve la rodilla
    rec = triangulate_session(rig, uv, FPS, thr_px=12.0, names=HORSE_KP)
    frames = np.arange(300)
    return {"rec": rec, "rig": rig, "dists": [None] * 6, "uv": uv, "per_cam_frames": [frames] * 6, "fps": FPS,
            "frames": frames, "G": G}


def test_pseudo_labels_fix_the_failing_camera(recon):
    labels = pseudo_labels(recon, slice(0, len(HORSE_KP)), min_points=12)
    lb = labels[2]
    h = hidx("LF_hoof")
    rows = np.where((lb["base_idx"] >= 100) & (lb["base_idx"] < 140))[0]
    assert len(rows) > 20
    true = recon["rig"][2].project(recon["G"][lb["base_idx"][rows], h])[0]
    wrong = np.linalg.norm(recon["uv"][2, lb["base_idx"][rows], h] - true, axis=-1) > 20  # el cambio de mano se nota (lejos del umbral de 12 px)
    assert wrong.sum() > 10
    assert lb["hard"][rows[wrong], h].mean() > 0.9  # la cámara 2 falló ahí: etiqueta difícil
    assert np.nanmean(np.linalg.norm(lb["kp"][rows, h] - true, axis=-1)) < 3.0  # y la corrigen las demás
    picks = pick_label_frames(labels, every=10, hard_frac=0.5)
    assert len(picks) >= 20 and len(set(picks)) == len(picks)
    assert accepted_points(recon["rec"]).mean() > 0.8


def test_frame_selection_prefers_hard_and_spreads(recon):
    sc = frame_scores(recon, slice(0, len(HORSE_KP)))
    assert sc["score"][100:140].mean() > sc["score"][200:300].mean()
    feats = pose_features(recon["rec"]["X"], hidx("withers"), hidx("croup"))
    picks = select_frames(sc["score"], feats, n=10, min_gap=15, random_frac=0.2)
    assert len(picks) == 10
    assert np.min(np.diff(picks)) >= 15
    assert any(100 <= p < 140 for p in picks)


# ----------------------------------------------------------------------------- etiquetado

def test_labeling_project_roundtrip(tmp_path):
    pytest.importorskip("cv2")
    from roca.data.labeling import Project, save_rig, write_json_atomic

    rig = make_rig(6)
    for c in rig:
        c.name = c.name.split()[0]
    dists = [None] * 6
    save_rig(tmp_path / "cameras.json", rig, dists)
    joints = HORSE_KP + RIDER_KP
    write_json_atomic(tmp_path / "project.json", {"session": "x/session.json", "cams": [c.name for c in rig],
                                                  "sizes": {c.name: [c.width, c.height] for c in rig}, "frames": [7],
                                                  "video_frames": {c.name: [7] for c in rig}, "joints": joints,
                                                  "n_horse": len(HORSE_KP), "edges": []})
    X = np.array([20.0, 1.0, 1.2])
    Xa = X + [0.3, 0, 0]  # el detector lo puso 30 cm desplazado
    write_json_atomic(tmp_path / "labels.json", {"7": {"done": False, "joints": {
        "withers": {"status": "auto", "X": Xa.tolist(), "X_auto": Xa.tolist(), "clicks": {}}}}})
    P = Project(tmp_path)
    c0, c4 = rig[0].name, rig[4].name
    j = P.set_click("7", "withers", c0, rig[0].project(X)[0])
    assert j["status"] == "manual" and np.linalg.norm(np.array(j["X"]) - X) < 0.35  # sobre el rayo del clic
    j = P.set_click("7", "withers", c4, rig[4].project(X)[0])
    assert np.linalg.norm(np.array(j["X"]) - X) < 1e-3
    view = P.frame_view("7")
    assert view["joints"]["withers"]["proj"][rig[2].name] is not None
    assert P.exported_points() == {}  # no revisado
    P.labels["7"]["done"] = True
    pts = P.exported_points()
    k = joints.index("withers")
    assert np.allclose(pts["7"][rig[2].name][k], rig[2].project(X)[0], atol=1e-2)
    j = P.set_click("7", "withers", c4, None)
    j = P.set_click("7", "withers", c0, None)
    assert j["status"] == "auto" and np.allclose(j["X"], Xa)  # sin clics vuelve a lo del detector


# ----------------------------------------------------------------------------- jinete

def test_wholebody_mapping_gives_feet_and_hands():
    kp = np.random.default_rng(5).uniform(0, 100, (133, 2))
    out, _ = apply_mapping(WHOLEBODY133, kp, np.ones(133), WHOLEBODY_TO_ROCA, RIDER_KP)
    assert not np.isnan(out).any()
    assert np.allclose(out[RIDER_KP.index("L_heel")], kp[19]) and np.allclose(out[RIDER_KP.index("R_toe")], kp[20])
    assert np.allclose(out[RIDER_KP.index("L_hand")], kp[[96, 108]].mean(0))


def test_rider_leg_metrics_on_synthetic_ride():
    prof = {**IDEAL_PROFILE, "heel_down_deg": 15.0}
    gt = simulate_ride(prof, fps=FPS, seed=1)
    H, R = gt["horse"], gt["rider"]
    fr = horse_frame(H, FPS)
    m = rider_leg_and_hands(R, H, fr["fwd"], FPS)
    assert abs(np.nanmean(m["heel_down_deg"]) - 15.0) < 3.0
    assert abs(np.nanmean(m["leg_offset_m"])) < 0.12
    # sin pies (detector COCO-17) las métricas del pie son NaN y no rompen nada
    R2 = R.copy()
    for n in ("L_heel", "R_heel", "L_toe", "R_toe"):
        R2[:, RIDER_KP.index(n)] = np.nan
    m2 = rider_leg_and_hands(R2, H, fr["fwd"], FPS)
    assert np.isnan(m2["heel_down_deg"]).all() and np.isfinite(m2["hands_level_m"]).any()


# ----------------------------------------------------------------------------- jueces

def test_compare_judges(tmp_path, capsys):
    import compare_judges

    base = {"format": "roca-judge-v1", "session": {"rider": "A", "horse": "B", "generated": "x"},
            "roca": {"movements": {"1": 7.0, "2": 6.0, "3": 8.0}, "collective": {"A": 7.0}, "percent": 70.0}}
    j1 = {**base, "judge": "J1", "movements": {"1": 6.5, "2": 6.0, "3": 7.0}, "collective": {"A": 7.0}}
    j2 = {**base, "judge": "J2", "movements": {"1": 7.0, "2": 6.5, "3": 7.5}, "collective": {"A": 6.5}}
    for k, d in (("1", j1), ("2", j2)):
        (tmp_path / f"j{k}.json").write_text(json.dumps(d))
    sys.argv = ["compare_judges.py", str(tmp_path / "j1.json"), str(tmp_path / "j2.json"), "--out", str(tmp_path / "r.json")]
    compare_judges.main()
    r = json.loads((tmp_path / "r.json").read_text())
    assert r["global"]["n"] == 8 and r["global"]["bias"] > 0
    assert r["inter_judge"]["n"] == 4


# ----------------------------------------------------------------------------- caída y sesión sin jinete

@pytest.fixture(scope="module")
def ride():
    from roca.offline.protocol import DEMO_PROFILE
    return simulate_ride(DEMO_PROFILE, fps=FPS, seed=7)


def _score(H, R):
    from roca.offline.analysis import analyze
    from roca.offline.scoring import score
    from roca.reglas import CATEGORIA_COMPAT
    an = analyze(H, R, FPS, categoria=CATEGORIA_COMPAT)   # sintético de alevines
    return an, score(an)


def test_fall_disqualifies_with_explanation(ride):
    """Caída del jinete: DESCALIFICACIÓN (Art. 19, pág. 24 y pág. 29 del Reglamento ET 2026). Antes este test pedía
    "eliminación" citando a la FEI; la eliminación es solo por maltrato y mal comportamiento (Art. 19, pág. 25)."""
    H, R = ride["horse"], ride["rider"].copy()
    f = int(60 * FPS)
    left = np.array([0.0, 1.5, 0.0])
    R[f:] = H[f:, [hidx("withers")]] + left - np.array([0, 0, 1.0])  # jinete en el suelo junto al caballo
    an, sc = _score(H, R)
    falls = [e for e in an["events"]["fall"] if e["kind"] == "fall"]
    assert falls and abs(falls[0]["f0"] - f) < FPS
    dq = [d for d in sc["disqualification_events"] if d["kind"] == "caida"]
    assert sc["disqualified"] and not sc["eliminated"]
    assert dq and "Caída" in dq[0]["reason"] and "descalificación" in dq[0]["rule"] and "Art. 19" in dq[0]["rule"]


def test_rider_lost_goes_to_review_not_elimination(ride):
    H, R = ride["horse"], ride["rider"].copy()
    R[int(50 * FPS):int(53 * FPS)] = np.nan  # 3 s sin jinete en 3D
    an, sc = _score(H, R)
    assert not sc["eliminated"] and len(sc["review"]) == 1


def test_clean_ride_and_horse_only_session(ride):
    an, sc = _score(ride["horse"], ride["rider"])
    assert not sc["eliminated"] and not sc["review"] and an["rider_present"]
    an, sc = _score(ride["horse"], np.full_like(ride["rider"], np.nan))
    assert not an["rider_present"] and not an["events"]["fall"]
    assert any("Jinete" in n["reason"] for n in sc["not_evaluable"])


# ----------------------------------------------------------------------------- seguimiento del jinete

class _FakeRTM:
    """Modelo simulado: el frame lleva su índice en el brillo; la persona está montada hasta `fall_at`."""

    def __init__(self, rider: bool, fall_at: int | None = None):
        self.rider, self.fall_at = rider, fall_at
        self.det_calls = self.pose_calls = 0
        outer = self

        class Det:
            def __call__(self, img):
                outer.det_calls += 1
                return np.array([[20, 5, 44, 47.0]]) if outer.rider else np.zeros((0, 4))

        class Pose:
            def __call__(self, img, bboxes):
                outer.pose_calls += 1
                f = int(round(float(img.mean()) / 3))
                hips = (32.0, 22.0) if outer.fall_at is None or f < outer.fall_at else (32.0, 44.0)
                kp = np.tile(np.array(hips), (len(bboxes), 17, 1)) + np.linspace(-6, 6, 17)[None, :, None]
                kp[:, [11, 12]] = hips
                return kp, np.full((len(bboxes), 17), 0.9)

        self.det_model, self.pose_model = Det(), Pose()


def _rider_detector(model):
    from roca.detectors.rider import COCO17, COCO_TO_ROCA, RTMPoseRider
    d = RTMPoseRider.__new__(RTMPoseRider)
    d.model, d.src_names, d.mapping, d.kind, d.pose = model, COCO17, COCO_TO_ROCA, "body", None
    d.min_conf, d.track, d.start_frames, d.recheck_s, d.lost_full_s, d.stats = 0.3, True, 10, 5.0, 2.0, {}
    return d


@pytest.fixture(scope="module")
def tiny_video(tmp_path_factory):
    cv2 = pytest.importorskip("cv2")
    p = tmp_path_factory.mktemp("vid") / "v.avi"
    w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"MJPG"), 25, (64, 48))
    for i in range(60):
        w.write(np.full((48, 64, 3), 3 * i, np.uint8))
    w.release()
    return p


def _horse_ctx(F=60):
    hk = np.zeros((F, len(HORSE_KP), 2))
    hk[..., 0] = np.linspace(10, 54, len(HORSE_KP))
    hk[..., 1] = np.linspace(20, 44, len(HORSE_KP))
    hk[:, hidx("withers")] = (32, 24)
    return {"horse_kp": hk, "horse_conf": np.ones((F, len(HORSE_KP)))}


def test_rider_tracking_uses_full_search_only_at_start(tiny_video):
    m = _FakeRTM(rider=True)
    d = _rider_detector(m)
    kp, conf = d.detect_video(str(tiny_video), list(range(60)), _horse_ctx())
    assert m.det_calls == 10                      # sólo los frames de inicio
    assert np.isfinite(kp[:, RIDER_KP.index("L_hip"), 0]).all()
    assert d.stats["mode"] == "seguimiento" and d.stats["tracked"] >= 45


def test_horse_only_skips_rider(tiny_video):
    m = _FakeRTM(rider=False)
    d = _rider_detector(m)
    kp, conf = d.detect_video(str(tiny_video), list(range(60)), _horse_ctx())
    assert m.det_calls == 10 and m.pose_calls == 0  # 60 frames a 25 fps: no llega a la comprobación de cada 5 s
    assert np.isnan(kp).all() and d.stats["mode"] == "sin jinete" and d.stats["skipped"] == 50


def test_rider_fall_is_followed_off_horse(tiny_video):
    m = _FakeRTM(rider=True, fall_at=30)
    d = _rider_detector(m)
    kp, conf = d.detect_video(str(tiny_video), list(range(60)), _horse_ctx())
    hip = kp[:, RIDER_KP.index("L_hip")]
    assert d.stats["off_horse"] > 0
    assert np.isfinite(hip[30:35, 1]).all() and hip[32, 1] > 40   # se sigue a la persona en el suelo
