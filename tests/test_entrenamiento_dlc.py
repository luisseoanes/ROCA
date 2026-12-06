"""La cadena de ajuste fino entera, con DeepLabCut de verdad y un caballo sintético dibujado (≈1-2 min en CPU).

Es lo que se lanza en el PC con GPU, a escala de juguete: si pasa aquí, en el PC solo cambian los datos y las
épocas. Necesita .venv-dlc (DeepLabCut, torch, onnx, onnxruntime) y los pesos de SuperAnimal en la caché local
de DeepLabCut (sin red).
"""
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

pytest.importorskip("deeplabcut")
pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
cv2 = pytest.importorskip("cv2")
yaml = pytest.importorskip("yaml")

from roca.core.skeleton import HORSE_EDGES, HORSE_KP  # noqa: E402
from roca.data.dlc_io import write_collected_data  # noqa: E402
from roca.entrenamiento import datos as D  # noqa: E402


def _pesos_superanimal():
    from deeplabcut.pose_estimation_pytorch.modelzoo.utils import get_super_animal_snapshot_path

    p = get_super_animal_snapshot_path("superanimal_quadruped", "hrnet_w32")
    if not Path(p).exists():
        pytest.skip("faltan los pesos de SuperAnimal en la caché de DeepLabCut (y aquí no se descarga nada)")


def _datos(raiz: Path) -> Path:
    """Tres caballos dibujados (A y B para entrenar, C para la prueba), dos tomas y dos cámaras cada uno."""
    rng = np.random.default_rng(0)
    aristas = [(HORSE_KP.index(a), HORSE_KP.index(b)) for a, b in HORSE_EDGES]
    base = rng.uniform([220, 160], [420, 320], (len(HORSE_KP), 2))
    carpetas = {}
    for c, cab in enumerate("ABC"):
        for toma in ("t0", "t1"):
            for cam in ("c1", "c2"):
                nombre = f"{cab}_{toma}_{cam}"
                d = raiz / nombre
                d.mkdir(parents=True)
                filas = []
                for f in range(3):
                    img = np.full((480, 640, 3), 70 + 30 * c, np.uint8)
                    kp = base + rng.normal(0, 6, base.shape) + [15 * c, 0]
                    for a, b in aristas:
                        cv2.line(img, tuple(map(int, kp[a])), tuple(map(int, kp[b])), (200, 160, 120), 7)
                    fn = f"img{f * 300:05d}.png"
                    cv2.imwrite(str(d / fn), img)
                    filas.append((fn, kp))
                write_collected_data(d, filas, HORSE_KP, "x")
                carpetas[nombre] = {"caballo": cab, "toma": toma, "camara": cam}
    D.escribir_manifiesto(raiz, "dibujos", "propia", "manual", carpetas)
    return raiz


@pytest.fixture(scope="module")
def entreno(tmp_path_factory):
    _pesos_superanimal()
    from training.entrenar_caballo import main

    tmp = tmp_path_factory.mktemp("entreno")
    fuente = _datos(tmp / "labeled-data")
    receta = {"nombre": "juguete", "modelo": {"arquitectura": "hrnet_w32", "inicio": "superanimal_quadruped"},
              "datos": {"fuentes": [{"ruta": str(fuente)}],
                        "division": {"prueba_caballos": ["C"], "validacion": 0.3, "grupo": "toma"}},
              "entrenamiento": {"epocas": 2, "lote": 4, "trabajadores": 0, "evaluar_cada": 1, "guardar_cada": 1,
                                "detector": {"epocas": 0, "lote": 1}},
              "evaluacion": {"aceptacion": {"pck_0.1_min": 0.0}}}
    rp = tmp / "receta.yaml"
    rp.write_text(yaml.safe_dump(receta, allow_unicode=True), encoding="utf-8")
    salida = tmp / "salida"
    main(["todo", "--receta", str(rp), "--salida", str(salida), "--dispositivo", "cpu", "--proveedor-onnx", "cpu"])
    return {"tmp": tmp, "receta": rp, "salida": salida}


def test_todos_los_pasos(entreno):
    estado = json.loads((entreno["salida"] / "estado.json").read_text())
    assert set(estado) >= {"datos", "preparar", "entrenar", "exportar", "evaluar", "empaquetar"}
    assert estado["datos"] == {**estado["datos"], "entrenamiento": 12, "validacion": 12, "prueba": 12}


def test_el_proyecto_lleva_la_receta(entreno):
    reg = json.loads((entreno["salida"] / "proyecto" / "roca_entrenamiento.json").read_text())
    from roca.entrenamiento.exportar import carpeta_entrenamiento

    cfg = yaml.safe_load((carpeta_entrenamiento(reg["config"]) / "pytorch_config.yaml").read_text())
    tr = cfg["data"]["train"]
    assert tr["hflip"]["symmetries"] == [list(p) for p in D.SIMETRIAS]
    assert tr["affine"]["scaling"] == [0.75, 1.25] and tr["covering"] and tr["random_bbox_transform"]
    assert cfg["runner"]["key_metric"] == "test.rmse" and cfg["runner"]["key_metric_asc"] is False
    assert cfg["runner"]["snapshots"]["save_optimizer_state"] is True
    assert cfg["train_settings"]["epochs"] == 2 and cfg["train_settings"]["seed"] == 42
    assert reg["indices"] == {"entrenamiento": 12, "validacion": 12, "fraccion": 0.5}
    assert reg["linaje"]["estado"] == "solo_prototipo"     # pesos de SuperAnimal, aunque los datos sean propios


def test_onnx_reproduce_el_modelo(entreno):
    meta = json.loads((entreno["salida"] / "roca" / "caballo.json").read_text())
    c = meta["comprobacion"]
    assert c["max_rel_salidas"] <= 1e-4 and c["max_px_entrada"] <= 0.5 and c["puntos_comprobados"]
    assert meta["bodyparts"] == HORSE_KP and meta["licencia"]["estado"] == "solo_prototipo"
    assert meta["origen"]["snapshot"].startswith("snapshot-best-")


def test_evaluacion_en_caballo_no_visto_y_frente_a_la_referencia(entreno):
    ev = json.loads((entreno["salida"] / "roca" / "evaluacion.json").read_text())
    assert set(ev) == {"validacion", "prueba"}
    p = ev["prueba"]
    assert list(p["modelo"]["por_caballo"]) == ["C"] and p["modelo"]["imagenes"] == 12
    assert p["comparacion"]["veredicto"] in ("mejor", "peor", "empate")
    assert "aceptado" in p["aceptacion"]
    assert (entreno["salida"] / "roca" / "evaluacion.md").read_text().startswith("# Evaluación")


def test_reanudar_no_repite_epocas(entreno):
    from roca.entrenamiento import dlc, receta as R

    reg = json.loads((entreno["salida"] / "proyecto" / "roca_entrenamiento.json").read_text())
    info = dlc.entrenar(reg["config"], R.leer(entreno["receta"]), "cpu")
    assert info["pose_hechas"] == 2 and info["pose_faltan"] == 0


def test_paquete_instalar_activar_y_manipulado(entreno, tmp_path):
    from roca.entrenamiento import paquete as P
    from roca.live.detect import OnnxHorse

    zp = next((entreno["salida"] / "paquete").glob("*.zip"))
    with zipfile.ZipFile(zp) as z:
        nombres = z.namelist()
        snap = next(n for n in nombres if n.endswith(".pt"))
        import io

        import torch

        assert set(torch.load(io.BytesIO(z.read(snap)), weights_only=False)) <= {"model", "metadata"}, \
            "el paquete no debe llevar el estado del optimizador"
    assert "config.yaml" in nombres and "roca/caballo.onnx" in nombres and "manifiesto.json" in nombres
    assert not any(n.endswith((".png", ".jpg", ".mp4")) for n in nombres), "sin imágenes ni vídeos"

    dest = P.instalar(zp, tmp_path / "modelos")
    assert yaml.safe_load((dest / "config.yaml").read_text())["project_path"] == str(dest)
    P.activar(dest, tmp_path / "modelos")
    onnx = P.modelo_activo(tmp_path / "modelos")
    assert onnx == dest / "roca" / "caballo.onnx"
    with pytest.warns(UserWarning, match="solo_prototipo"):
        h = OnnxHorse(str(onnx), provider="cpu")
    r = h.pose(np.zeros((640, 640, 3), np.uint8), (100, 100, 300, 200))
    assert r.shape == (len(HORSE_KP), 3)

    # un fichero cambiado dentro del paquete: no se instala
    malo = tmp_path / "malo.zip"
    with zipfile.ZipFile(zp) as zin, zipfile.ZipFile(malo, "w") as zout:
        for n in zin.namelist():
            datos = zin.read(n)
            zout.writestr(n, datos + b"x" if n == "roca/caballo.json" else datos)
    with pytest.raises(ValueError, match="huellas"):
        P.instalar(malo, tmp_path / "modelos2")


def test_receta_cambiada_no_reutiliza_la_salida(entreno):
    from training.entrenar_caballo import main

    r = yaml.safe_load(entreno["receta"].read_text())
    r["entrenamiento"]["epocas"] = 3
    otra = entreno["tmp"] / "otra.yaml"
    otra.write_text(yaml.safe_dump(r, allow_unicode=True))
    with pytest.raises(SystemExit, match="otra receta"):
        main(["datos", "--receta", str(otra), "--salida", str(entreno["salida"])])


def test_exporta_rtmpose(entreno, tmp_path):
    """La vía comercial (RTMPose, SimCC): proyecto preparado y exportación comprobada, sin entrenar (pesos
    aleatorios: la comprobación de las salidas crudas no depende del entrenamiento)."""
    import torch
    from deeplabcut.pose_estimation_pytorch.config import read_config_as_dict
    from deeplabcut.pose_estimation_pytorch.models import PoseModel

    from roca.detectors.onnx_pose import ModeloPoseOnnx
    from roca.entrenamiento import dlc, receta as R
    from roca.entrenamiento.exportar import carpeta_entrenamiento, exportar_modelo

    r = R.validar({"nombre": "rtm", "modelo": {"arquitectura": "rtmpose_s", "inicio": "imagenet"},
                   "datos": {"fuentes": [{"ruta": str(entreno["tmp"] / "labeled-data")}],
                             "division": {"prueba_caballos": ["C"], "validacion": 0.3, "grupo": "toma"}}})
    fuentes, ms = D.cargar(r, ROOT)
    ms, _ = D.revisar(ms)
    div, _ = D.dividir(ms, r)
    cfg_p = dlc.preparar(r, fuentes, div, tmp_path / "proyecto", ROOT)
    cfg = read_config_as_dict(carpeta_entrenamiento(cfg_p) / "pytorch_config.yaml")
    assert cfg["model"]["heads"]["bodypart"]["type"] == "RTMCCHead"
    torch.manual_seed(0)
    m = PoseModel.build(cfg["model"], pretrained_backbone=False)
    meta = exportar_modelo(m, cfg, cfg["metadata"]["bodyparts"], tmp_path / "rtm.onnx")
    assert meta["tipo"] == "simcc" and meta["comprobacion"]["max_rel_salidas"] <= 1e-4
    out = ModeloPoseOnnx(tmp_path / "rtm.onnx").predecir(np.zeros((480, 640, 3), np.uint8), (100, 100, 300, 200))
    assert out.shape == (len(HORSE_KP), 3)
