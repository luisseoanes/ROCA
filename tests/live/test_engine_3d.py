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
    out = S.run_session({"work_dir": str(work), "categoria": "alevines"}, log=logs.append,
                        save_npz=work / "reconstruction.npz")
    assert (work / "reconstruction.npz").exists()
    assert np.load(work / "reconstruction.npz")["X"].shape == X.shape
    assert any("sesión libre" in m for m in logs), logs
    assert out["analysis"]["free"] and out["score"]["percent"] is None and out["opportunities"] == []
    assert out["analysis"]["by_gait"], "los aires se analizan aunque no haya reprise"
    rep = build_report(out, {"synthetic": False})
    assert rep["meta"]["free"] and "libre" in rep["meta"]["test"].lower()
    assert rep["cues"] == [{"t": 12.5, "key": "talon_abajo", "text": "Talón abajo", "category": "jinete",
                            "priority": 3, "tipo": "aviso"}], "cues.json junto a la reconstrucción"
    p1, p2 = write_web_data(out, tmp_path / "web", {"synthetic": False})
    assert p1.exists() and p2.exists()


def test_reprise_completa_sigue_con_nota(monkeypatch):
    """La reprise completa no cambia: nota normal, sin marca de sesión libre."""
    gt = simulate_ride(DEMO_PROFILE)
    X = np.concatenate([gt["horse"], gt["rider"]], axis=1)
    monkeypatch.setattr(S, "reconstruct", _fake_reconstruct(X, gt["fps"]))
    out = S.run_session({"work_dir": "/nonexistent", "categoria": "alevines"}, log=lambda m: None)
    assert out["score"]["percent"] is not None and not out["analysis"].get("free")
    assert "free" not in build_report(out)["meta"]


# ----------------------------------------------------------------------------- F11: sin datos 3D

def test_sin_datos_3d_da_informe_minimo(tmp_path, monkeypatch):
    """Reconstrucción casi vacía (grabación corta, cámaras mal orientadas): informe mínimo, no excepción."""
    gt = simulate_ride(DEMO_PROFILE)
    X = np.concatenate([gt["horse"], gt["rider"]], axis=1)[: int(12 * gt["fps"])].copy()
    X[5:] = np.nan                                   # el caballo solo aparece en 5 frames
    monkeypatch.setattr(S, "reconstruct", _fake_reconstruct(X, gt["fps"]))
    logs = []
    out = S.run_session({"work_dir": str(tmp_path)}, log=logs.append)
    assert out["analysis"].get("empty") and out["score"]["empty"] and out["score"]["percent"] is None
    assert any("sin datos 3D suficientes" in m for m in logs), logs
    rep = build_report(out, {"synthetic": False})
    assert rep["meta"]["free"] and rep["score"]["not_evaluable"][0]["reason"] == "Sin datos 3D suficientes"
    p1, _ = write_web_data(out, tmp_path / "web", {"synthetic": False})
    assert p1.exists()


def test_categoria_por_defecto_senior_iniciados(monkeypatch):
    """Sin "categoria" en session.json, la sesión se analiza como senior iniciados (ESPEC_AMATEUR §2.1)."""
    from roca.reglas import CATEGORIA_POR_DEFECTO
    from roca.reglas.hojas import senior_iniciados as SI
    gt = simulate_ride(SI.IDEAL_PROFILE, hoja="senior_iniciados")
    X = np.concatenate([gt["horse"], gt["rider"]], axis=1)
    monkeypatch.setattr(S, "reconstruct", _fake_reconstruct(X, gt["fps"]))
    out = S.run_session({"work_dir": "/nonexistent"}, log=lambda m: None)
    assert CATEGORIA_POR_DEFECTO == "senior_iniciados"
    assert out["categoria"] == "senior_iniciados" and out["analysis"]["categoria"] == "senior_iniciados"
    assert out["score"]["percent"] is not None, "la ruta de iniciados se reconoce con su hoja"
    rep = build_report(out, {"synthetic": False})
    assert rep["meta"]["categoria"] == "senior_iniciados" and "iniciados" in rep["meta"]["test"].lower()


# ----------------------------------------------------------------------------- avisos, refuerzos y plan

def test_cues_con_tipo_refuerzo(tmp_path):
    from roca.offline.report import load_cues
    p = tmp_path / "cues.json"
    p.write_text(json.dumps({"emitidos": [
        {"t": 10.0, "key": "tronco_atras", "text": "Hombros sobre la cadera", "category": "jinete", "priority": 3,
         "tipo": "aviso", "evidence": {}},
        {"t": 14.0, "key": "bien", "text": "Bien", "category": "jinete", "priority": 3, "tipo": "refuerzo",
         "evidence": {"tipo": "refuerzo", "corrige": "tronco_atras"}}]}), encoding="utf-8")
    c = load_cues(p)
    assert [x["tipo"] for x in c] == ["aviso", "refuerzo"] and c[1]["corrige"] == "tronco_atras"


def test_plan_de_entrenamiento_y_evolucion(tmp_path):
    from roca.offline.plan import find_history, training_plan, write_summary
    opp = [{"cat": "jinete", "title": "Posición", "points": 6.0, "items": []},
           {"cat": "geometria", "title": "Figuras", "points": 4.0, "items": []},
           {"cat": "aires", "title": "Aires", "points": 2.0, "items": []},
           {"cat": "contacto", "title": "Nuca", "points": 1.0, "items": []}]
    cues = [{"t": 10, "key": "tronco_atras", "text": "Hombros sobre la cadera", "category": "jinete", "tipo": "aviso"},
            {"t": 30, "key": "tronco_atras", "text": "Hombros sobre la cadera", "category": "jinete", "tipo": "aviso"},
            {"t": 34, "key": "bien", "text": "Bien", "category": "jinete", "tipo": "refuerzo", "corrige": "tronco_atras"},
            {"t": 50, "key": "circulo_grande", "text": "Agranda el círculo", "category": "figura", "tipo": "aviso"}]
    # sesión anterior del mismo binomio (y otra de otro caballo, que no cuenta)
    for name, horse, pts in (("s1", "Lucero", 9.0), ("s2", "Otro", 1.0)):
        w = tmp_path / name / "work"
        w.mkdir(parents=True)
        rep_prev = {"meta": {"rider": "Ana", "horse": horse, "generated": f"2026-11-{20 if name == 's1' else 21}",
                             "duration_s": 600}, "score": {"percent": 60.0},
                    "opportunities": [{"cat": "jinete", "points": pts}]}
        write_summary(w, rep_prev, cues[:1])
    hist = find_history("ana ", "LUCERO", [tmp_path])
    assert len(hist) == 1 and hist[0]["puntos_por_area"]["jinete"] == 9.0
    rep = {"meta": {"rider": "Ana", "horse": "Lucero", "duration_s": 600}, "score": {"percent": 65.0},
           "opportunities": opp}
    plan = training_plan(rep, cues, hist)
    assert plan["fuente"] == "puntos" and [p["cat"] for p in plan["prioridades"]] == ["jinete", "geometria", "aires"]
    j = plan["prioridades"][0]
    assert j["n_avisos"] == 2 and j["n_refuerzos"] == 1 and j["avisos"][0]["n"] == 2 and j["drills"]
    assert j["tendencia"] == "mejora" and j["evolucion"][0]["puntos"] == 9.0
    # sin nota (sesión libre): las prioridades salen de los avisos
    plan2 = training_plan({"meta": {"duration_s": 600}, "opportunities": []}, cues, [])
    assert plan2["fuente"] == "avisos" and plan2["prioridades"][0]["cat"] == "jinete"
    assert "Sin nombre" in plan2["nota"]


def test_informe_lleva_plan(monkeypatch):
    gt = simulate_ride(DEMO_PROFILE)
    X = np.concatenate([gt["horse"], gt["rider"]], axis=1)
    monkeypatch.setattr(S, "reconstruct", _fake_reconstruct(X, gt["fps"]))
    out = S.run_session({"work_dir": "/nonexistent", "categoria": "alevines"}, log=lambda m: None)
    rep = build_report(out, {"synthetic": False}, cues=[])
    assert rep["plan"]["fuente"] == "puntos" and 1 <= len(rep["plan"]["prioridades"]) <= 3
    assert rep["plan"]["prioridades"][0]["points"] == max(o["points"] for o in out["opportunities"])


# ----------------------------------------------------------------------------- VERIFICACION V2 y V8

def test_categoria_sin_hoja_da_sesion_libre(monkeypatch):
    """V2: infantiles (y juveniles, jóvenes jinetes, potros) no tienen hoja digitalizada. Antes `analyze` lanzaba
    KeyError y no quedaba informe; ahora run_session lo analiza como sesión libre, sin nota, y el informe sale."""
    import pytest
    from roca.offline.analysis import analyze, tiene_hoja
    from roca.reglas import CATEGORIAS
    sin_hoja = [c for c in CATEGORIAS if not tiene_hoja(c)]
    assert "infantiles" in sin_hoja and "senior_iniciados" not in sin_hoja
    gt = simulate_ride(DEMO_PROFILE)
    with pytest.raises(RuntimeError, match="^Ejercicio"):
        analyze(gt["horse"], gt["rider"], gt["fps"], categoria="infantiles")
    X = np.concatenate([gt["horse"], gt["rider"]], axis=1)
    monkeypatch.setattr(S, "reconstruct", _fake_reconstruct(X, gt["fps"]))
    logs = []
    out = S.run_session({"work_dir": "/nonexistent", "categoria": "infantiles"}, log=logs.append)
    assert out["analysis"]["free"] and out["score"]["percent"] is None and out["opportunities"] == []
    assert out["analysis"]["by_gait"] and out["categoria"] == "infantiles"
    assert any("no tiene hoja" in m for m in logs), logs
    rep = build_report(out, {"synthetic": False}, cues=[])
    assert rep["meta"]["free"] and rep["meta"]["categoria"] == "infantiles"


def test_run_live_solo_ofrece_categorias_con_hoja(capsys):
    """V2: --categoria no ofrece las categorías sin hoja (y las dice en la ayuda)."""
    import pytest
    RL = _run_live_module()
    assert "infantiles" not in RL.CATEGORIAS_CON_HOJA and "senior_iniciados" in RL.CATEGORIAS_CON_HOJA
    with pytest.raises(SystemExit):
        RL.parse_args(["x.json", "--replay", "--categoria", "infantiles"])
    assert "infantiles" in capsys.readouterr().err
    assert RL.parse_args(["x.json", "--replay", "--categoria", "senior_domados"]).categoria == "senior_domados"


def test_historial_sin_recorrer_videos(tmp_path, monkeypatch):
    """V8: find_history mira solo sesiones/*/work*/ y las salidas de run_live, sin recorrer sesiones/ entero;
    write_summary solo escribe resumen_sesion.json y no pisa un fichero ajeno con ese nombre."""
    from pathlib import Path
    from roca.offline import plan as P
    rep = {"meta": {"rider": "Ana", "horse": "Lucero", "generated": "2026-11-20", "duration_s": 60},
           "score": {"percent": 60.0}, "opportunities": []}
    sitios = [tmp_path / "s1" / "work", tmp_path / "s1" / "work_guiado", tmp_path / "s1" / "live_20261120" / "work",
              tmp_path / "s1" / "live_20261121", tmp_path / "live_20261122" / "grabacion" / "work"]
    for w in sitios:
        w.mkdir(parents=True)
        assert P.write_summary(w, rep, []) == w / P.SUMMARY_NAME
        assert [f.name for f in w.iterdir()] == [P.SUMMARY_NAME]
    hondo = tmp_path / "s1" / "videos" / "a" / "b"            # no es un sitio de resúmenes: no se mira
    hondo.mkdir(parents=True)
    (hondo / P.SUMMARY_NAME).write_text((sitios[0] / P.SUMMARY_NAME).read_text(encoding="utf-8"), encoding="utf-8")
    vistos = []
    real_glob = Path.glob
    monkeypatch.setattr(Path, "rglob", lambda *a, **k: (_ for _ in ()).throw(AssertionError("rglob")))
    monkeypatch.setattr(Path, "glob", lambda self, g, *a, **k: vistos.append(g) or real_glob(self, g, *a, **k))
    hist = P.find_history("Ana", "Lucero", [tmp_path])
    assert sorted(Path(h["_path"]).parent for h in hist) == sorted(w.resolve() for w in sitios)
    assert vistos and all("**" not in g for g in vistos)
    # un fichero ajeno con el mismo nombre no se sobrescribe; el resumen propio sí se actualiza
    ajeno = tmp_path / "s2" / "work"
    ajeno.mkdir(parents=True)
    (ajeno / P.SUMMARY_NAME).write_text('{"datos": 1}', encoding="utf-8")
    assert P.write_summary(ajeno, rep, []) is None
    assert (ajeno / P.SUMMARY_NAME).read_text(encoding="utf-8") == '{"datos": 1}'
    assert P.write_summary(sitios[0], rep, []) == sitios[0] / P.SUMMARY_NAME
    assert P.write_summary(tmp_path / "no_existe", rep, []) is None and not (tmp_path / "no_existe").exists()


# ----------------------------------------------------------------------------- run_live.py: línea base y deriva

def _run_live_module():
    import importlib.util
    from tests.live.conftest import ROOT
    spec = importlib.util.spec_from_file_location("run_live_mod", ROOT / "scripts" / "run_live.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_linea_base_se_guarda_y_se_reutiliza_con_el_mismo_caballo(tmp_path):
    RL = _run_live_module()

    class FakeCoach:
        def linea_base(self):
            return {"trot": {"freq_hz": 2.4, "speed_ms": 3.1, "n": 200, "origen": "sesion"}}
    RL.save_linea_base(FakeCoach(), "Lucero", [tmp_path / "s1" / RL.LINEA_BASE])
    lb, origen = RL.load_linea_base(None, " lucero", [tmp_path])
    assert lb["trot"]["freq_hz"] == 2.4 and lb["trot"]["origen"].startswith("anterior:") and origen
    assert RL.load_linea_base(None, "Otro", [tmp_path])[0] is None
    assert RL.load_linea_base(None, None, [tmp_path])[0] is None


def test_deriva_por_ajuste_ignora_el_jitter(tmp_path):
    """F13: 12 s con 18 ms de jitter en el último frame no es deriva; 30,1 fps reales durante 60 s sí."""
    RL = _run_live_module()
    rng = np.random.default_rng(0)

    def csv_(name, n, fps_real, jitter):
        p = tmp_path / name
        t = np.arange(n) / fps_real + rng.normal(0, jitter, n)
        t[-1] += 0.018
        p.write_text("frame,t,t_wall,descartado\n" + "".join(f"{i},{x:.6f},0,0\n" for i, x in enumerate(t)))
        return str(p)
    d1 = RL.fit_drift_s(csv_("a.csv", 360, 30.0, 0.003), 30.0)
    d2 = RL.fit_drift_s(csv_("b.csv", 1806, 30.1, 0.003), 30.0)
    assert abs(d1) < RL.DRIFT_RESAMPLE_FRAMES / 30.0
    assert abs(d2) > RL.DRIFT_RESAMPLE_FRAMES / 30.0
