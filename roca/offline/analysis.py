"""Análisis completo de un recorrido a partir de la reconstrucción 3D.

Entrada: H (F,26,3) caballo, R (F,18,3) jinete, fps y la categoría (Art. 17), que decide la hoja y las reglas que
dependen de las riendas. Sin categoría, `CATEGORIA_POR_DEFECTO` (senior iniciados, ESPEC_AMATEUR §2.1). Los datos
sintéticos de la reprise de alevines (`protocol.DEMO_PROFILE`, `synth.simulate_ride` sin `hoja`) se analizan con
`categoria=CATEGORIA_COMPAT` ("alevines"), explícito.
Salida: dict serializable con series temporales, eventos y métricas por ejercicio.
"""
from __future__ import annotations

import numpy as np

from ..metrics import events as EV
from ..metrics import gait as G
from ..metrics import geometry as GEO
from ..metrics import kinematics as KIN
from ..metrics import lateral as LAT
from ..metrics import posture as POS
from ..reglas import CATEGORIA_POR_DEFECTO, UNA_MANO_IZQUIERDA, categoria as _categoria, hoja as _hoja
from ..reglas.hojas.comun import TP
from .segmentation import segment
from ..core.skeleton import RIDER_KP, hidx


def _r(x, n=2):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), n)


def _nm(x, scale=1.0, n=1):
    """Media ignorando NaN, escalada y redondeada; None si no hay datos (p. ej. sin pies detectados)."""
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    return round(float(x[ok].mean() * scale), n) if ok.any() else None


def _nsd(x, scale=1.0, n=1):
    """Desviación típica ignorando NaN, escalada y redondeada; None si no hay datos."""
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    return round(float(x[ok].std() * scale), n) if ok.any() else None


def _leg(rider: dict, sel) -> dict:
    """Pierna, pie y manos del jinete en una ventana (ver metrics.posture.rider_leg_and_hands)."""
    return {"heel_down_deg": _nm(rider["heel_down_deg"][sel]), "leg_offset_cm": _nm(rider["leg_offset_m"][sel], 100),
            "alignment_cm": _nm(rider["alignment_m"][sel], 100), "hands_level_cm": _nm(rider["hands_level_m"][sel], 100),
            "leg_jitter_cm": _nm(rider["leg_jitter_m"][sel], 100)}


def _fam(g: str) -> str:
    return "canter" if g.startswith("canter") else g


def tiene_hoja(clave: str | None) -> bool:
    """¿La categoría tiene su hoja digitalizada en roca/reglas/hojas/? Las que no (infantiles, juveniles, jóvenes
    jinetes, potros de 4 años) solo se pueden analizar como sesión libre (VERIFICACION V2). Usa
    `roca.reglas.tiene_hoja` si existe; si no, el campo `digitalizada` de la categoría."""
    from .. import reglas
    if hasattr(reglas, "tiene_hoja"):
        return bool(reglas.tiene_hoja(clave or CATEGORIA_POR_DEFECTO))
    cat = _categoria(clave or CATEGORIA_POR_DEFECTO)
    return bool(cat.digitalizada) and cat.hoja in reglas.HOJAS


def analyze(H: np.ndarray, R: np.ndarray, fps: float, categoria: str | None = None, audio=None,
            t_campana_s: float | None = None) -> dict:
    """`audio`: (señal, frecuencia) o (señal, frecuencia, desfase_s) para el detector experimental de chasquidos.
    `t_campana_s`: instante de la campana en la escala de tiempo del vídeo, si el operador lo ha marcado."""
    cat = _categoria(categoria or CATEGORIA_POR_DEFECTO)
    if not tiene_hoja(cat.clave):
        # mismo texto que segmentation ("Ejercicio ..."): session.py lo analiza como sesión libre
        raise RuntimeError(f"Ejercicio 1: la categoría '{cat.clave}' ({cat.nombre}) no tiene hoja digitalizada; "
                           "todavía no se puede seguir su reprise")
    hj = _hoja(cat.hoja)
    if not hj.tiene_ruta:
        # mismo texto que segmentation ("Ejercicio ..."): session.py lo analiza como sesión libre
        raise RuntimeError(f"Ejercicio 1: la hoja '{hj.clave}' es de diseño libre (sin letras); todavía no se puede "
                           "seguir la reprise")
    MOVEMENTS = hj.movimientos
    fr = KIN.horse_frame(H, fps)
    xy, speed, fwd = fr["center"], fr["speed"], fr["fwd"]
    contacts = G.detect_contacts(H, fps)
    strides = G.classify_strides(contacts, speed, fps)
    labels = G.frame_labels(strides, speed, fps)
    halts = G.detect_halts(speed, fps)
    runs = G.gait_runs(strides, halts)
    trans = G.transitions(runs, fps, speed)
    hnp = POS.hnp_angle(H, fwd)
    rider = POS.rider_posture(R, H, fwd, fps)
    caress = EV.detect_caress(R, H, fwd, fps)
    una_mano = cat.riendas == UNA_MANO_IZQUIERDA
    two_hands = EV.detect_two_hands(R, fps, fwd=fwd, una_mano=una_mano)
    one_hand = EV.detect_one_hand(R, H, fwd, fps) if cat.una_mano_descalifica else []
    segs = segment(xy, fps, hj.limites)
    seg_of = {s["mov"]: s for s in segs}
    hips_seen = np.isfinite(R[:, [RIDER_KP.index("L_hip"), RIDER_KP.index("R_hip")], 0]).any(axis=1)
    rider_present = bool(hips_seen.mean() > 0.05)
    # caída: sólo dentro de la prueba (de la entrada al saludo final), no al desmontar después
    falls = EV.detect_fall(R, H, fps, segs[0]["f0"], segs[-1]["f1"]) if rider_present else []
    falls += [{**e, "kind": "horse_fall" if not e["revisar"] else "horse_fall_review", "tipo": e["kind"]}
              for e in EV.detect_horse_fall(H, fps, segs[0]["f0"], segs[-1]["f1"])]
    withers = fr["withers"]
    E = LAT.ejes(H, fps)
    v_axis = np.sum(E["vel"] * fwd[:, :2], axis=1)
    # descalificaciones del Art. 19 medibles en 3D, dentro de la prueba (de la entrada al inicio de la parada final)
    f_ini = segs[0]["f0"]
    fin_halts = [a for a, b in halts if a >= segs[-1]["f0"]]
    f_fin = fin_halts[0] if fin_halts else segs[-1]["f1"]
    visible = np.isfinite(H[:, [hidx(n) for n in ("withers", "mid_back", "croup")], 0]).any(axis=1)
    fuera = EV.detect_out_of_arena(H, fps, f_ini, segs[-1]["f1"])
    resist = EV.detect_resistance(xy, visible, fps, f_ini, f_fin)
    inicio = EV.start_delay(t_campana_s, f_ini / fps)
    clicks = None
    if audio is not None:
        from ..metrics.audio import detect_clicks
        x_a, sr_a, *off = audio
        t0_a = off[0] if off else 0.0
        clicks = [c for c in detect_clicks(x_a, sr_a, t0_s=t0_a) if f_ini / fps <= c["t"] <= segs[-1]["f1"] / fps]

    movs = []
    for mv in MOVEMENTS:
        sg = seg_of[mv.n]
        f0, f1 = sg["f0"], sg["f1"]
        res = {"n": mv.n, "f0": f0, "f1": f1, "t0": _r(f0 / fps, 1), "t1": _r(f1 / fps, 1), "checks": [],
               "evidencia_3d": _evidencia_3d(visible[f0:f1], fps)}
        win_strides = [s for s in strides if s["f0"] >= f0 and s["f1"] <= f1]
        # Regularidad: coeficiente de variación de la duración del tranco por aire
        reg = {}
        for g in ("walk", "trot", "canter_L", "canter_R"):
            # sólo trancos "estables": mismo aire que sus vecinos y velocidad cercana a la mediana
            ws = [s for k, s in enumerate(win_strides) if s["gait"] == g
                  and 0 < k < len(win_strides) - 1
                  and win_strides[k - 1]["gait"] == g and win_strides[k + 1]["gait"] == g]
            if len(ws) >= 3:
                vmed = np.median([s["speed"] for s in ws])
                ws = [s for s in ws if abs(s["speed"] - vmed) < 0.2 * vmed]
            T = np.array([s["T"] for s in ws])
            if len(T) >= 3:
                med = np.median(T)
                cv_robust = 100 * 1.4826 * np.median(np.abs(T - med)) / med  # CV robusto (MAD)
                reg[g] = {"n": int(len(T)), "T_mean_s": _r(T.mean(), 3), "cv_pct": _r(cv_robust, 1),
                          "length_m": _r(np.mean([s["length"] for s in ws]), 2)}
        res["regularity"] = reg
        # Conformidad del aire (ruptura de aire / galope a mano contraria)
        if mv.gaits:
            margin = int(1.2 * fps)
            # el paso atrás (velocidad negativa sobre el eje) no es "romper el aire" aunque sus trancos parezcan trote
            bad = [{"f0": r_["f0"], "f1": r_["f1"], "gait": r_["gait"], "strides": r_["n"],
                    "t0": _r(r_["f0"] / fps, 1), "t1": _r(r_["f1"] / fps, 1)}
                   for r_ in runs if r_["gait"] not in mv.gaits
                   and r_["f0"] > f0 + margin and r_["f1"] < f1 - margin
                   and not np.median(v_axis[r_["f0"]:r_["f1"]]) < -0.1]
            if bad:
                res["gait_faults"] = bad
        # HNP y jinete en la ventana
        res["hnp"] = POS.hnp_summary(hnp["nasal_deg"][f0:f1])
        res["rider"] = {"lean_mean_deg": _nm(rider["lean_deg"][f0:f1]),
                        "bounce_std_cm": _nsd(rider["bounce_m"][f0:f1], 100),
                        "hand_jitter_cm": _nm(rider["hand_jitter_m"][f0:f1], 100),
                        **_leg(rider, slice(f0, f1))}
        res["speed_mean"] = _r(np.mean(speed[f0:f1]), 2)

        prev_end = 0
        for ck in mv.checks:
            c = {"type": ck["type"]}
            if ck["type"] == "circle":
                o = prev_end if ck.get("after_prev") else 0
                m = GEO.circle_metrics(xy[f0 + o:f1], ck["center"], ck["diameter"], TP[ck["at"]], ck["dir"])
                if m:
                    m["i0"] += o
                    m["i1"] += o
                    prev_end = m["i1"]
                c.update(m or {"missing": True})
                c["giro_deg"] = _giro(xy[f0:f1], ck["center"])
            elif ck["type"] == "line":
                m = GEO.line_metrics(xy[f0:f1], TP[ck["from"]], TP[ck["to"]])
                c.update({"from": ck["from"], "to": ck["to"], **(m or {"missing": True})})
            elif ck["type"] == "halt":
                c.update(_halt_check(H, fr, hnp, halts, f0, f1, TP[ck["at"]], fps))
                c.update({"at": ck["at"], "min_s": ck["min_s"]})
            elif ck["type"] == "transition":
                c.update(_transition_check(trans, withers, fwd, f0, f1, ck, fps))
            elif ck["type"] == "transition_zone":
                c.update(_zone_check(trans, withers, f0, f1, ck, fps))
            elif ck["type"] == "lengthening":
                c.update(_lengthening(withers, speed, strides, seg_of, f0, f1, ck, fps))
            elif ck["type"] == "hnp":
                c.update(res["hnp"])
            elif ck["type"] == "cesion":
                m = LAT.cesion(E, f0, f1, TP[ck["from"]], TP[ck["to"]], ck["pierna"])
                c.update({"from": ck["from"], "to": ck["to"], **(m or {"missing": True})})
                c["pierna"] = ck["pierna"]
            elif ck["type"] == "travers":
                c.update(LAT.travers(E, f0, f1, ck["center"], ck["radio"], ck["dentro"]) or {"missing": True})
            elif ck["type"] == "paso_atras":
                c.update(LAT.paso_atras(H, E, fps, f0, f1, contacts) or {"missing": True})
                c["pedidos"] = ck["pasos"]
            elif ck["type"] == "cambio_pie":
                c.update(_cambio_check(runs, strides, withers, f0, f1, ck, fps))
            elif ck["type"] == "trocado":
                c.update(LAT.galope_trocado(labels, xy, f0, f1, ck["lead"]))
            elif ck["type"] == "circulos_decrecientes":
                m = LAT.circulos_decrecientes(E, f0, f1, TP[ck["at"]], ck["radios"], ck["dir"])
                c.update(m or {"missing": True})
                c["giro_deg"] = _giro_rumbo(E, f0, f1)
            res["checks"].append(c)
        movs.append(res)

    # Resúmenes globales por aire
    fam = np.array([_fam(g) for g in labels])
    by_gait = {}
    for g in ("walk", "trot", "canter"):
        m = fam == g
        if m.sum() < fps:
            continue
        by_gait[g] = {
            "seconds": _r(m.sum() / fps, 1),
            "speed_mean": _r(speed[m].mean(), 2),
            "hnp": POS.hnp_summary(hnp["nasal_deg"][m]),
            "rider_lean_deg": _nm(rider["lean_deg"][m]),
            "rider_bounce_cm": _nsd(rider["bounce_m"][m], 100),
            "hand_jitter_cm": _nm(rider["hand_jitter_m"][m], 100),
            **{f"rider_{k}": v for k, v in _leg(rider, m).items()},
        }
    tt = lambda evs: [{**e, "t": _r(e["f0"] / fps, 1)} for e in evs]  # noqa: E731
    return {
        "fps": fps, "n_frames": int(len(xy)), "duration_s": _r(len(xy) / fps, 1),
        "categoria": cat.clave, "riendas": cat.riendas, "hoja": hj.clave,
        "duracion_prueba_s": _r((f_fin - f_ini) / fps, 1), "tiempo_limite_s": hj.tiempo_limite_s,
        "movements": movs, "by_gait": by_gait,
        "events": {"caress": tt(caress), "two_hands": tt(two_hands), "fall": tt(falls), "one_hand": tt(one_hand),
                   "out_of_arena": tt(fuera), "resistance": tt(resist), "start": inicio, "clicks": clicks},
        "rider_present": rider_present,
        "transitions": [{**t, "t": _r(t["f"] / fps, 1)} for t in trans],
        "strides": strides,
        "series": {"labels": labels, "speed": speed, "hnp": hnp["nasal_deg"], "lean": rider["lean_deg"],
                   "bounce": rider["bounce_m"], "hand": rider["hand_jitter_m"], "heel": rider["heel_down_deg"],
                   "leg_offset": rider["leg_offset_m"], "xy": xy},
        "segments": segs,
    }


def _halt_check(H, fr, hnp, halts, f0, f1, letter_pt, fps):
    cands = [(a, b) for a, b in halts if b > f0 and a < f1]
    if not cands:
        return {"missing": True}
    a, b = min(cands, key=lambda h: np.linalg.norm(fr["center"][(h[0] + h[1]) // 2] - letter_pt))
    mid = slice(a + int(0.3 * fps), max(a + int(0.3 * fps) + 1, b - int(0.3 * fps)))
    fwd = fr["fwd"][mid]
    def lon(leg):
        return np.nanmean(np.sum(H[mid, hidx(f"{leg}_hoof")] * fwd, axis=1))
    front = abs(lon("LF") - lon("RF"))
    hind = abs(lon("LH") - lon("RH"))
    wpos = H[mid, hidx("withers")]
    immob = float(np.nanmean(np.nanstd(wpos, axis=0)))
    pos = fr["withers"][(a + b) // 2]
    return {
        "t0": _r(a / fps, 1), "t1": _r(b / fps, 1), "duration_s": _r((b - a) / fps, 1),
        "dist_letter_m": _r(np.linalg.norm(pos - letter_pt), 2),
        "front_offset_cm": _r(100 * front, 1), "hind_offset_cm": _r(100 * hind, 1),
        "immobility_cm": _r(100 * immob, 1),
        "hnp_mean_deg": _r(np.nanmean(hnp["nasal_deg"][a:b]), 1),
    }


def _transition_check(trans, withers, fwd, f0, f1, ck, fps):
    target = ck["to"]
    lo = f0 - int(2 * fps)
    cands = [t for t in trans if lo <= t["f"] <= f1 and t["to"] == target]
    letter_pt = np.asarray(TP[ck["at"]])
    out = {"at": ck["at"], "to": target}
    if not cands:
        out["missing"] = True
        return out
    t = min(cands, key=lambda t: np.linalg.norm(withers[t["f"]] - letter_pt))
    rel = withers[t["f"]] - letter_pt
    along = float(np.dot(rel, fwd[t["f"], :2]))
    out.update({"t": _r(t["f"] / fps, 1), "from": t["from"], "dist_m": _r(np.linalg.norm(rel), 2),
                "late_m": _r(along, 2)})
    return out


def _zone_check(trans, withers, f0, f1, ck, fps):
    cands = [t for t in trans if f0 <= t["f"] <= f1 and t["to"] == ck["to"]]
    if not cands:
        return {"missing": True, "to": ck["to"]}
    t = cands[0]
    x = float(withers[t["f"], 0])
    lo, hi = sorted([TP[ck["to_letter"]][0], TP[ck["from"]][0]])
    outside = max(lo - x, x - hi, 0.0)
    return {"t": _r(t["f"] / fps, 1), "x_m": _r(x, 1), "zone": [lo, hi], "outside_m": _r(outside, 2), "to": ck["to"]}


def _evidencia_3d(vis: np.ndarray, fps: float) -> dict:
    """Calidad del 3D del caballo en la ventana de un ejercicio: fracción de fotogramas con el tronco triangulado y el
    hueco más largo sin él. `scoring` solo resta un error de recorrido con evidencia sólida (VERIFICACION V7): en los
    huecos la trayectoria se rellena con rectas y una figura bien hecha puede parecer no hecha."""
    vis = np.asarray(vis, bool)
    if not len(vis):
        return {"cobertura": 0.0, "hueco_max_s": None}
    d = np.diff(np.r_[0, (~vis).astype(int), 0])
    huecos = np.where(d == -1)[0] - np.where(d == 1)[0]
    return {"cobertura": _r(vis.mean(), 3), "hueco_max_s": _r((huecos.max() if len(huecos) else 0) / fps, 2)}


def _giro(xy, center) -> float:
    """Giro acumulado (°) de la trayectoria alrededor de un centro: sin ~360° no se ha hecho el círculo."""
    a = np.unwrap(np.arctan2(xy[:, 1] - center[1], xy[:, 0] - center[0]))
    return _r(np.degrees(np.ptp(a)) if len(a) else 0.0, 0)


def _giro_rumbo(E, f0, f1) -> float:
    h = np.unwrap(np.radians(E["travel_deg"][f0:f1]))
    return _r(np.degrees(np.ptp(h)) if len(h) else 0.0, 0)


def _cambio_check(runs, strides, withers, f0, f1, ck, fps):
    """Cambio de pie pedido: a la mano `to`, en la letra `at` o en el tramo `zone` (de letra a letra)."""
    lo = f0 - int(1.0 * fps)
    ch = [c for c in LAT.cambios_pie(runs, fps, max(0, lo), f1, strides=strides) if c["to"] == ck["to"]]
    out = {"to": ck["to"], "at": ck.get("at"), "zone": ck.get("zone")}
    if not ch:
        out["missing"] = True
        return out
    c = ch[0]
    p = withers[c["f"]]
    if ck.get("at"):
        dist = float(np.linalg.norm(p - np.asarray(TP[ck["at"]])))
    else:
        a, b = (np.asarray(TP[k], float) for k in ck["zone"])
        u = (b - a) / np.linalg.norm(b - a)
        s = float((p - a) @ u)
        dist = max(0.0, -s, s - float(np.linalg.norm(b - a)))
    out.update({"t": c["t"], "from": c["from"], "tipo": c["tipo"], "via": c["via"], "dist_m": _r(dist, 2)})
    return out


def _lengthening(withers, speed, strides, seg_of, f0, f1, ck, fps):
    """Alargamiento entre dos letras frente al aire de trabajo del ejercicio `ref_mov` (11 en alevines). Se usan los
    fotogramas cuya cruz se proyecta en el tramo de letra a letra, a 2 m de cada extremo y a menos de 2,5 m de la
    recta (en la hoja de alevines, K-E-H, es lo mismo que antes: x entre K+2 y H-2 y |y - y_K| < 2,5)."""
    a, b = np.asarray(TP[ck["from"]], float), np.asarray(TP[ck["to"]], float)
    L = float(np.linalg.norm(b - a))
    u = (b - a) / L
    idx = np.arange(f0, f1)
    rel = withers[idx] - a
    s_ = rel @ u
    lat = rel @ np.array([-u[1], u[0]])
    sel = idx[(s_ > 2) & (s_ < L - 2) & (np.abs(lat) < 2.5)]
    ref = seg_of[ck.get("ref_mov", 11)]
    v_ext = float(np.mean(speed[sel])) if len(sel) else float("nan")
    v_ref = float(np.mean(speed[ref["f0"]:ref["f1"]]))
    fam = ck.get("gait", "canter")

    def stride_len(a, b):
        L = [s["length"] for s in strides if s["f0"] >= a and s["f1"] <= b and s["gait"].startswith(fam)]
        return float(np.mean(L)) if L else float("nan")
    L_ext = stride_len(sel[0], sel[-1]) if len(sel) else float("nan")
    L_ref = stride_len(ref["f0"], ref["f1"])
    return {"speed_ext": _r(v_ext), "speed_ref": _r(v_ref), "ratio": _r(v_ext / v_ref, 2),
            "stride_ext_m": _r(L_ext), "stride_ref_m": _r(L_ref), "stride_ratio": _r(L_ext / L_ref, 2),
            "min_ratio": ck["min_ratio"]}
