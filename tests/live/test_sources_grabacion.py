"""Tests añadidos por roca-captura para F5 y F6 de docs/fabrica/VERIFICACION.md: fps reales del Recorder,
remuestreo por marca de tiempo a fps constantes y `set_recorder()`.

Las imágenes llevan su número de frame en un código de 8 bloques blanco/negro, que el códec mp4v no puede
confundir (un gris uniforme sí se desvía 3–4 niveles)."""
import csv
import time

import numpy as np
import pytest

from roca.live.contracts import Frame

cv2 = pytest.importorskip("cv2")
src = pytest.importorskip("roca.live.sources")

W, H = 160, 120
BITS = 8


def _img(i: int) -> np.ndarray:
    img = np.zeros((H, W, 3), np.uint8)
    bw = W // BITS
    for b in range(BITS):
        if (i >> b) & 1:
            img[:, b * bw:(b + 1) * bw] = 255
    return img


def _code(img: np.ndarray) -> int:
    bw = W // BITS
    return sum(1 << b for b in range(BITS) if img[H // 2, b * bw + bw // 2].mean() > 127)


def _record(rec, cam, times, indices=None):
    indices = list(range(len(times))) if indices is None else indices
    for i, t in zip(indices, times):
        rec.write(Frame(cam=cam, index=i, t=float(t), image=_img(i), t_wall=float(t)))
        time.sleep(0.001)     # no llenar la cola de 2 s del Recorder (60 frames a 30 fps)


def _read_all(path):
    cap = cv2.VideoCapture(path)
    out = []
    while True:
        ok, img = cap.read()
        if not ok:
            break
        out.append(img)
    cap.release()
    return out


def test_codigo_sobrevive_al_codec(tmp_path):
    rec = src.Recorder(str(tmp_path), ["a"], 30.0, [(W, H)])
    _record(rec, 0, np.arange(40) / 30.0)
    out = rec.close()
    assert [_code(x) for x in _read_all(out["videos"][0])] == list(range(40))


def test_fps_nominales_no_piden_remuestreo(tmp_path):
    rec = src.Recorder(str(tmp_path), ["a", "b"], 30.0, [(W, H)] * 2)
    _record(rec, 0, np.arange(60) / 30.0)
    _record(rec, 1, 0.01 + np.arange(60) / 30.0)
    out = rec.close(resample=None)
    assert out["fps_measured"] == pytest.approx([30.0, 30.0], rel=1e-6)
    assert out["needs_resample"] == [False, False] and out["dropped"] == [0, 0]
    assert abs(out["drift_s"][0]) < 1e-6
    assert "videos_cfr" not in out, "resample=None no remuestrea si ninguna cámara lo necesita"
    assert rec.close()["written"] == [60, 60], "close() idempotente"


def test_camara_lenta_y_con_huecos_se_remuestrea_sin_deriva(tmp_path):
    """Cámara 0 a 25 fps reales (pedidos 30); cámara 1 a 30 fps pero le faltan frames sueltos y un hueco de 0,3 s.
    Emparejando por número de frame la 0 derivaría 10 s por minuto; tras remuestrear, el frame k de las dos es
    el mismo instante con un error ≤ medio periodo de la cámara más lenta."""
    fps = 30.0
    t_a = np.arange(75) / 25.0                                  # 3 s a 25 fps
    keep = [i for i in range(90) if i % 7 != 3 and not (40 <= i < 49)]
    t_b = 0.02 + np.array(keep) / fps
    rec = src.Recorder(str(tmp_path), ["a", "b"], fps, [(W, H)] * 2)
    _record(rec, 0, t_a)
    _record(rec, 1, t_b, indices=keep)
    out = rec.close(resample=True)

    assert out["fps_measured"][0] == pytest.approx(25.0, rel=1e-6)
    assert out["drift_s"][0] == pytest.approx(74 / 25 - 74 / 30, abs=1e-6)
    assert out["needs_resample"] == [True, True]
    assert out["stats"][1]["max_gap_s"] == pytest.approx(10 / fps, abs=1e-6)

    t0 = out["t0_cfr"]
    assert t0 == pytest.approx(0.02)
    va, vb = (_read_all(v) for v in out["videos_cfr"])
    assert len(va) == len(vb) == out["resample"][0]["n_out"] == out["resample"][1]["n_out"]
    n = len(va)
    assert n == int(np.floor((min(t_a[-1], t_b[-1]) - t0) * fps + 1e-6)) + 1
    src_t = {0: dict(zip(range(75), t_a)), 1: dict(zip(keep, t_b))}
    for c, frames in ((0, va), (1, vb)):
        rows = list(csv.DictReader(open(out["timestamps_cfr"][c])))
        assert len(rows) == n
        for k, (img, row) in enumerate(zip(frames, rows)):
            i = _code(img)
            assert i == int(row["src_frame"]), "la imagen es la que dice el csv"
            grid = t0 + k / fps
            assert float(row["t"]) == pytest.approx(grid, abs=1e-5)
            assert abs(src_t[c][i] - grid) <= (0.5 / 25.0 if c == 0 else 5.5 / fps) + 1e-6
            # vecino más próximo: ningún frame grabado está más cerca de la rejilla
            assert abs(src_t[c][i] - grid) <= min(abs(t - grid) for t in src_t[c].values()) + 1e-9
    r1 = out["resample"][1]
    assert r1["repeated"] > 0 and r1["max_err_s"] <= 5.5 / fps
    assert out["resample"][0]["skipped"] == 0 and out["resample"][0]["repeated"] > 0


def test_resample_cuenta_los_descartados_del_csv(tmp_path):
    """Las filas `descartado=1` no están en el mp4: el remuestreo debe saltarlas al mapear filas → frames."""
    fps = 30.0
    vid = str(tmp_path / "v.mp4")
    vw = cv2.VideoWriter(vid, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    rows = []
    for i in range(30):
        dropped = i in (10, 11, 12)
        if not dropped:
            vw.write(_img(i))
        rows.append([i, f"{i / fps:.6f}", f"{i / fps:.6f}", int(dropped)])
    vw.release()
    ts = str(tmp_path / "v.csv")
    with open(ts, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "t", "t_wall", "descartado"])
        w.writerows(rows)
    r = src.resample_to_constant_fps(vid, ts, str(tmp_path / "o.mp4"), fps)
    got = [_code(x) for x in _read_all(r["video"])]
    assert r["n_out"] == 30 and len(got) == 30
    assert got[:10] == list(range(10)) and got[13:] == list(range(13, 30))
    assert got[10] == 9 and got[11] in (9, 13) and got[12] == 13
    assert r["repeated"] == 3 and r["skipped"] == 0 and r["max_err_s"] == pytest.approx(2 / fps, abs=1e-5)


def _video(path, n=30, fps=30.0):
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    for i in range(n):
        vw.write(_img(i))
    vw.release()
    return str(path)


def test_set_recorder_file_source(tmp_path):
    v = [_video(tmp_path / "a.mp4"), _video(tmp_path / "b.mp4")]
    s = src.FileSource(v, speed=None)
    assert s.recorder is None
    rec = src.Recorder(str(tmp_path / "g"), s.names, s.fps, s.sizes)
    s.set_recorder(rec)
    assert s.recorder is rec
    s.start()
    with pytest.raises(RuntimeError):
        s.set_recorder(None)
    t0 = time.time()
    while not s.finished and time.time() - t0 < 10:
        for c in range(2):
            s.latest(c)
    s.stop()
    out = rec.close()
    assert out["written"] == [30, 30] and out["needs_resample"] == [False, False]
    assert [_code(x) for x in _read_all(out["videos"][1])] == list(range(30))


def test_set_recorder_camera_source(tmp_path):
    """CameraSource con un fichero como 'cámara': se abre, se mira el tamaño y luego se engancha el Recorder."""
    s = src.CameraSource([_video(tmp_path / "a.mp4", n=20)], fps=30.0)
    rec = src.Recorder(str(tmp_path / "g"), s.names, s.fps, s.sizes)
    s.set_recorder(rec)
    s.start()
    t0 = time.time()
    while not s.finished and time.time() - t0 < 5:
        s.latest(0)
        time.sleep(0.005)
    s.stop()
    out = rec.close(resample=None)
    assert out["written"] == [20]
    # t sale del reloj de pared: los fps medidos rondan los pedidos (fichero leído a 30 fps)
    assert out["fps_measured"][0] == pytest.approx(30.0, rel=0.2)
