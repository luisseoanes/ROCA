"""Ajuste fino del caballo (roca/entrenamiento/, roca/detectors/onnx_pose.py): recetas, linaje de licencias,
revisión de etiquetas, división sin fugas, y recorte y decodificación idénticos a los de DeepLabCut.

Rápidos (sin entrenar). La cadena entera con DeepLabCut está en test_entrenamiento_dlc.py.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

cv2 = pytest.importorskip("cv2")

from roca.core.skeleton import HORSE_KP  # noqa: E402
from roca.data.dlc_io import write_collected_data  # noqa: E402
from roca.detectors.onnx_pose import caja_de_puntos, decodificar_heatmap, decodificar_simcc, recorte_top_down  # noqa: E402
from roca.entrenamiento import datos as D  # noqa: E402
from roca.entrenamiento import linaje as L  # noqa: E402
from roca.entrenamiento import receta as R  # noqa: E402

J = len(HORSE_KP)


# ----------------------------------------------------------------------------- utilidades

def _caballo(rng, cx=80.0, cy=60.0, escala=1.0):
    """26 puntos con forma de caballo de perfil (patas verticales), para que la revisión de huesos tenga sentido."""
    base = rng.uniform([-30, -25], [30, 0], (J, 2))
    for i, n in enumerate(HORSE_KP):
        if n[:2] in ("LF", "RF", "LH", "RH"):
            x0 = -20 if n[1] == "F" else 20
            parte = ["shoulder", "knee", "fetlock", "hoof", "hip", "hock"]
            k = next(j for j, p in enumerate(parte) if n.endswith(p)) % 4
            base[i] = [x0 + (3 if n[0] == "R" else 0), -10 + 10 * k]
    return base * escala + [cx, cy]


def fuente_sintetica(raiz: Path, caballos: dict, licencia="propia", nombre="sint", con_manifiesto=True, fps=30.0):
    """caballos: {caballo: [(toma, n_instantes)]}. Dos cámaras por toma, mismos instantes en las dos."""
    rng = np.random.default_rng(0)
    carpetas = {}
    for cab, tomas in caballos.items():
        for toma, n in tomas:
            for cam in ("c1", "c2"):
                nombre_c = f"{cab}_{toma}_{cam}"
                d = raiz / nombre_c
                d.mkdir(parents=True)
                filas = []
                for f in range(n):
                    inst = f * 150          # 5 s entre instantes a 30 fps
                    img = np.full((120, 160, 3), 60, np.uint8)
                    kp = _caballo(rng)
                    fn = f"img{inst:05d}.png"
                    cv2.imwrite(str(d / fn), img)
                    filas.append((fn, kp))
                write_collected_data(d, filas, HORSE_KP, "x")
                carpetas[nombre_c] = {"caballo": cab, "toma": toma, "camara": cam}
    if con_manifiesto:
        D.escribir_manifiesto(raiz, nombre, licencia, "manual", carpetas, fps=fps)
    return raiz


def receta_min(rutas, **div):
    return R.validar({"nombre": "t", "datos": {"fuentes": [{"ruta": str(r)} for r in rutas],
                                               "division": {"prueba_caballos": [], **div}}})


# ----------------------------------------------------------------------------- recetas

def test_recetas_del_repositorio_son_validas():
    recetas = sorted((ROOT / "training" / "recetas").glob("*.yaml"))
    assert len(recetas) >= 4
    pytest.importorskip("yaml")
    for p in recetas:
        r = R.leer(p)
        assert r["nombre"] and r["datos"]["fuentes"]


@pytest.mark.parametrize("cambio, mensaje", [
    ({"modelo": {"arquitectura": "yolo"}}, "arquitectura"),
    ({"modelo": {"arquitectura": "rtmpose_m", "inicio": "superanimal_quadruped"}}, "hrnet_w32"),
    ({"modelo": {"inicio": "roca"}}, "paquete_inicio"),
    ({"modelo": {"entrada": [250, 256]}}, "múltiplos de 32"),
    ({"entrenamiento": {"hitos": [0.9, 0.5]}}, "hitos"),
    ({"clave_rara": 1}, "clave desconocida"),
    ({"datos": {"fuentes": [{"ruta": "x", "licencia": "gratis"}]}}, "licencia desconocida"),
])
def test_receta_rechaza_errores(cambio, mensaje):
    crudo = {"nombre": "t", "datos": {"fuentes": [{"ruta": "x"}]}}
    for k, v in cambio.items():
        crudo[k] = {**crudo.get(k, {}), **v} if isinstance(v, dict) else v
    with pytest.raises(R.ErrorReceta, match=mensaje):
        R.validar(crudo)


def test_hitos_en_epocas():
    assert R.hitos_en_epocas(60, [0.75, 0.9]) == [45, 54]
    assert R.hitos_en_epocas(2, [0.75, 0.9]) == [2]          # sin repetidas
    assert R.hitos_en_epocas(10, [0.01]) == [1]              # nunca la 0


# ----------------------------------------------------------------------------- linaje

def test_linaje_toma_lo_mas_restrictivo():
    assert L.linaje_de("imagenet", [{"nombre": "pista", "licencia": "propia"}]).estado == L.REVISAR
    lin = L.linaje_de("superanimal_quadruped", [{"nombre": "pista", "licencia": "propia"}])
    assert lin.estado == L.SOLO_PROTOTIPO and any("SuperAnimal" in m for m in lin.motivos)
    lin = L.linaje_de("imagenet", [{"nombre": "pista", "licencia": "propia"}, {"nombre": "pferd", "licencia": "no_comercial"}])
    assert lin.estado == L.SOLO_PROTOTIPO and any("pferd" in m for m in lin.motivos)


def test_linaje_se_hereda_del_modelo_anterior():
    prev = L.linaje_de("superanimal_quadruped", []).a_dict()
    lin = L.linaje_de("roca", [{"nombre": "pista", "licencia": "propia"}], prev)
    assert lin.estado == L.SOLO_PROTOTIPO, "una ronda nueva con datos propios no limpia la licencia de SuperAnimal"
    with pytest.raises(ValueError):
        L.linaje_de("roca", [])
    with pytest.raises(ValueError):
        L.linaje_de("imagenet", [{"nombre": "x", "licencia": "gratis"}])


def test_simetrias_izquierda_derecha():
    assert len(D.SIMETRIAS) == 8
    for a, b in D.SIMETRIAS:
        na, nb = HORSE_KP[a], HORSE_KP[b]
        assert na[0] == "L" and nb[0] == "R" and na[1:] == nb[1:]


# ----------------------------------------------------------------------------- fuentes y manifiesto

def test_fuente_sin_manifiesto_es_no_comercial(tmp_path):
    raiz = fuente_sintetica(tmp_path / "f", {"A": [("t1", 2)]}, con_manifiesto=False)
    info, ms = D.cargar_fuente(raiz)
    assert info["licencia"] == "no_comercial" and not info["con_manifiesto"]
    # la receta puede declararla para fuentes antiguas...
    _, ms2 = D.cargar(receta_min([raiz]), ROOT)
    r = receta_min([raiz])
    r["datos"]["fuentes"][0]["licencia"] = "propia"
    fuentes, _ = D.cargar(r, ROOT)
    assert fuentes[0]["licencia"] == "propia"


def test_receta_no_contradice_al_manifiesto(tmp_path):
    raiz = fuente_sintetica(tmp_path / "f", {"A": [("t1", 2)]}, licencia="no_comercial")
    r = receta_min([raiz])
    r["datos"]["fuentes"][0]["licencia"] = "propia"
    with pytest.raises(ValueError, match="fuente.json"):
        D.cargar(r, ROOT)


def test_manifiesto_no_mezcla_licencias(tmp_path):
    D.escribir_manifiesto(tmp_path, "x", "propia", "manual", {"a": {"caballo": "A"}})
    D.escribir_manifiesto(tmp_path, "x", "propia", "manual", {"b": {"caballo": "B"}})
    assert set(D.leer_manifiesto(tmp_path)["carpetas"]) == {"a", "b"}
    with pytest.raises(ValueError, match="una licencia"):
        D.escribir_manifiesto(tmp_path, "x", "no_comercial", "pseudo", {"c": {}})


def test_nombres_de_pferd_sin_manifiesto():
    m = D._meta_carpeta("ID_3_20201128_ID_3_0001_Miqus_46_23350", None)
    assert m == {"caballo": "ID_3", "toma": "20201128_ID_3_0001", "camara": "Miqus_46_23350"}


# ----------------------------------------------------------------------------- revisión

def test_revision(tmp_path):
    raiz = fuente_sintetica(tmp_path / "f", {"A": [("t1", 6)]})
    _, ms = D.cargar_fuente(raiz)
    ms[0].kp = ms[0].kp.copy()
    ms[0].kp[0] = [500, 500]                   # fuera de la imagen (160×120)
    ms[1].kp = ms[1].kp.copy()
    ms[1].kp[5:] = np.nan                      # 5 puntos: menos del mínimo
    i = HORSE_KP.index("LF_hoof")
    ms[2].kp = ms[2].kp.copy()
    ms[2].kp[i] = ms[2].kp[HORSE_KP.index("LF_fetlock")] + [0, 45]   # casco a 4,5 veces su sitio
    (ms[3].ruta).unlink()                      # imagen borrada
    utiles, inf = D.revisar(ms, min_puntos=8)
    assert inf["puntos_fuera"] == 1 and np.isnan(ms[0].kp[0, 0])
    assert inf["pocos_puntos"] == 1 and len(inf["sin_imagen"]) == 1
    assert len(utiles) == len(ms) - 2
    assert any("LF_fetlock-LF_hoof" in s["huesos"] for s in inf["sospechosas"])


# ----------------------------------------------------------------------------- división

def test_division_sin_fugas_y_por_caballo(tmp_path):
    raiz = fuente_sintetica(tmp_path / "f", {"A": [(f"t{i}", 4) for i in range(4)],
                                             "B": [(f"t{i}", 4) for i in range(3)],
                                             "C": [("t0", 4), ("t1", 4)]})
    r = receta_min([raiz], prueba_caballos=["C"], validacion=0.25, grupo="toma")
    _, ms = D.cargar(r, ROOT)
    div, inf = D.dividir(ms, r)
    assert {m.caballo for m in div[D.PRUEBA]} == {"C"}
    assert "C" not in {m.caballo for m in div[D.ENTRENAMIENTO] + div[D.VALIDACION]}
    for cab in ("A", "B"):
        assert any(m.caballo == cab for m in div[D.VALIDACION]), "cada caballo de entrenamiento tiene validación"
        assert any(m.caballo == cab for m in div[D.ENTRENAMIENTO])
    tomas = lambda p: {(m.caballo, m.toma) for m in div[p]}  # noqa: E731
    assert not tomas(D.ENTRENAMIENTO) & tomas(D.VALIDACION), "ninguna toma en dos partes"
    # determinista
    div2, _ = D.dividir(ms, r)
    assert [m.imagen for m in div2[D.VALIDACION]] == [m.imagen for m in div[D.VALIDACION]]


def test_division_por_bloques_junta_las_camaras(tmp_path):
    """Un caballo con una sola toma: se divide por bloques de tiempo, y las dos cámaras de un instante van juntas."""
    raiz = fuente_sintetica(tmp_path / "f", {"A": [("t0", 20)]})
    r = receta_min([raiz], validacion=0.2, grupo="auto", bloque_s=10)
    _, ms = D.cargar(r, ROOT)
    div, inf = D.dividir(ms, r)
    assert inf["modo_grupo"]["A"].startswith("bloque")
    assert div[D.VALIDACION] and div[D.ENTRENAMIENTO]
    ent = {m.instante for m in div[D.ENTRENAMIENTO]}
    assert not ent & {m.instante for m in div[D.VALIDACION]}


def test_division_se_guarda_y_se_recupera(tmp_path):
    raiz = fuente_sintetica(tmp_path / "f", {"A": [(f"t{i}", 3) for i in range(3)]})
    r = receta_min([raiz], validacion=0.3)
    _, ms = D.cargar(r, ROOT)
    div, _ = D.dividir(ms, r)
    D.guardar_division(tmp_path / "d.json", div)
    div2 = D.cargar_division(tmp_path / "d.json", ms)
    assert {p: len(v) for p, v in div2.items()} == {p: len(v) for p, v in div.items()}


# ----------------------------------------------------------------------------- recorte y decodificación = DeepLabCut

def test_decodificar_heatmap_con_locref():
    hm = np.zeros((2, 8, 8), np.float32)
    hm[0, 3, 5], hm[1, 6, 1] = 0.9, 0.4
    lr = np.zeros((4, 8, 8), np.float32)
    lr[0, 3, 5], lr[1, 3, 5] = 1.5, -0.75      # punto 0: dx, dy (ya en píxeles)
    r = decodificar_heatmap(hm, lr, 4.0)
    assert np.allclose(r[0], [5 * 4 + 2 + 1.5, 3 * 4 + 2 - 0.75, 0.9])
    assert np.allclose(r[1], [1 * 4 + 2, 6 * 4 + 2, 0.4])


def test_recorte_y_decodificacion_igual_que_deeplabcut():
    pytest.importorskip("deeplabcut")
    torch = pytest.importorskip("torch")
    from deeplabcut.pose_estimation_pytorch.data.image import top_down_crop
    from deeplabcut.pose_estimation_pytorch.models.predictors.sim_cc import get_simcc_maximum
    from deeplabcut.pose_estimation_pytorch.models.predictors.single_predictor import HeatmapPredictor

    rng = np.random.default_rng(1)
    img = rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)
    for caja in [(100, 80, 200, 150), (-40, -30, 160, 300), (500, 400, 300, 200), (10.5, 20.25, 90.7, 33.3)]:
        a, oa, sa = recorte_top_down(img, caja, (256, 192))
        b, ob, sb = top_down_crop(img, np.asarray(caja, float), (256, 192))
        assert np.array_equal(a, b) and np.allclose(oa, ob) and np.allclose(sa, sb), caja

    hm = rng.random((1, J, 64, 64)).astype(np.float32)
    lr = rng.normal(0, 0.3, (1, 2 * J, 64, 64)).astype(np.float32)
    ref = HeatmapPredictor(apply_sigmoid=False, clip_scores=True, location_refinement=True, locref_std=7.2801)(
        4.0, {"heatmap": torch.from_numpy(hm), "locref": torch.from_numpy(lr)})["poses"][0, 0].numpy()
    got = decodificar_heatmap(hm[0], lr[0] * 7.2801, 4.0)
    assert np.allclose(ref, got, atol=1e-4)

    sx = rng.normal(0, 0.01, (J, 512)).astype(np.float32) * 850
    sy = rng.normal(0, 0.01, (J, 512)).astype(np.float32) * 850
    locs, vals = get_simcc_maximum(sx[None], sy[None], apply_softmax=True)
    got = decodificar_simcc(sx, sy, 2.0, softmax=True)
    assert np.allclose(locs[0] / 2.0, got[:, :2]) and np.allclose(vals[0], got[:, 2], atol=1e-6)


def test_caja_de_puntos():
    kp = np.full((J, 2), np.nan)
    assert caja_de_puntos(kp) is None
    kp[0], kp[1] = [10, 20], [110, 70]
    assert caja_de_puntos(kp, 20) == (-10.0, 0.0, 140.0, 90.0)
    assert caja_de_puntos(kp, 20, 100, 80) == (0.0, 0.0, 100.0, 80.0)
