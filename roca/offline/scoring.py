"""Puntuación orientativa basada en reglas trazables a la documentación (`docs/reglas/TRAZABILIDAD.md`).

* Escala 0-10 con medios puntos (Reglamento ET 2026, Anexo I, pág. 50).
* Coeficientes de la hoja de la categoría (Anexo II; `roca/reglas/hojas/`).
* Tope de 5 por un error grave (romper el aire, galope a mano contraria): es un CRITERIO DE JUICIO FEI (Manual de
  jueces FEI 2025, p. 25, "firewall"), no un artículo del reglamento de ET.
* Penalizaciones y descalificaciones del Art. 19 (pág. 23-25): `roca/reglas/penalizaciones.py`.
* Un error de recorrido solo resta (y el 3.º solo descalifica) con evidencia 3D sólida; si no, va a "revisar"
  (VERIFICACION V7, `_err_recorrido`).
* Todos los umbrales, con su fuente o su justificación: `roca/reglas/umbrales.py`.

La nota base de un ejercicio sin defectos medibles es BASE (9.0): la visión artificial no puede acreditar la
"expresión" que justifica un 10. Cada deducción indica la métrica y el umbral usados, para que un juez la revise.
"""
from __future__ import annotations

import numpy as np

from ..reglas import CATEGORIA_COMPAT, categoria as _categoria, hoja as _hoja
from ..reglas import penalizaciones as PEN
from ..reglas import umbrales as U
from ..reglas.fuentes import manual_fei, reglamento
from ..reglas.hojas.comun import GAIT_ES

BASE = U.BASE
FIREWALL = U.FIREWALL
FIREWALL_RULE = ("criterio de juicio FEI (" + manual_fei("p. 25") + "): un error grave limita la nota del ejercicio "
                 f"a {U.FIREWALL:g}; no es un artículo del reglamento de ET")
FALL_RULE = (reglamento("Art. 19, pág. 24 y 'Caída de jinete o caballo', pág. 29") + ": la caída del jinete o del "
             "caballo acarrea la descalificación.")


def _ded(reason: str, pts: float, cat: str, evidence: str) -> dict:
    return {"reason": reason, "pts": pts, "cat": cat, "evidence": evidence}


def _round_half(x: float) -> float:
    """Al medio punto más cercano, entre 0 y 10 (Anexo I, pág. 50)."""
    k = 1.0 / U.PASO_NOTA
    return float(np.clip(np.floor(x * k + 0.5) / k, 0, U.NOTA_MAX))


def _err_recorrido(mv, what: str, evidence: str, margen_ok: bool, ev3d: dict | None) -> dict:
    """Error de recorrido con su calidad de evidencia (VERIFICACION V7, "mejor callar que equivocarse"). Es sólido si
    el 3D del caballo cubre el ejercicio (`RECORRIDO_COBERTURA_MIN`), la trayectoria no tiene huecos largos
    (`RECORRIDO_HUECO_MAX_S`) y la medida pasa el umbral con margen claro (`margen_ok`). Solo los sólidos restan -5 y
    cuentan para la descalificación del 3.º; los demás van a "revisar". Sin datos de evidencia (análisis guardados
    antes de este cambio), no es sólido."""
    dudas = []
    cob = (ev3d or {}).get("cobertura")
    hueco = (ev3d or {}).get("hueco_max_s")
    if cob is None or cob < U.RECORRIDO_COBERTURA_MIN:
        dudas.append("caballo triangulado el " + ("?" if cob is None else f"{100 * cob:.0f}") + " % del ejercicio "
                     f"(mínimo {100 * U.RECORRIDO_COBERTURA_MIN:.0f} %)")
    if hueco is None or hueco > U.RECORRIDO_HUECO_MAX_S:
        dudas.append("trayectoria incompleta (hueco de " + ("?" if hueco is None else f"{hueco:g}") + " s; máximo "
                     f"{U.RECORRIDO_HUECO_MAX_S:g} s)")
    if not margen_ok:
        dudas.append("medida cerca del umbral")
    return {"mov": mv.n, "reason": f"Error de recorrido en el ejercicio {mv.n}: {what}", "evidence": evidence,
            "solido": not dudas, "dudas": dudas}


def score_movement(mv, res: dict) -> dict:
    deds: list[dict] = []
    errores: list[dict] = []          # errores de recorrido (penalización del total, no deducción de la nota)
    ev3d = res.get("evidencia_3d")
    cap = 10.0
    for c in res["checks"]:
        t = c["type"]
        if c.get("missing"):
            giro = c.get("giro_deg")
            if t in ("circle", "circulos_decrecientes") and giro is not None and giro < U.RECORRIDO_GIRO_MIN_DEG:
                errores.append(_err_recorrido(mv, "figura no realizada",
                                              f"En la ventana del ejercicio la trayectoria solo gira {giro:g}° (un círculo "
                                              f"son 360°; umbral {U.RECORRIDO_GIRO_MIN_DEG:g}°).",
                                              giro <= U.RECORRIDO_GIRO_MIN_DEG - U.RECORRIDO_GIRO_MARGEN_DEG, ev3d))
            else:
                deds.append(_ded(f"No se detectó: {t}", U.FALTA_ELEMENTO, "recorrido",
                                 "El sistema no encontró el elemento en la ventana del ejercicio."))
            continue
        if t == "circle":
            if not c["direction_ok"]:
                # margen claro: al menos media vuelta en el sentido contrario (alrededor del centro teórico o del
                # ajustado, si gira hacia el mismo lado), no un arranque dudoso
                gs = [g for g in (c.get("turned_deg"), c.get("turned_fit_deg")) if g is not None]
                gs = [g for g in gs if np.sign(g) == np.sign(gs[0])]
                giro_c = max(gs, key=abs) if gs else None
                errores.append(_err_recorrido(mv, "círculo a la mano contraria",
                                              "Sentido de giro opuesto al de la hoja" + (
                                                  f" ({abs(giro_c):g}° desde la letra)." if giro_c is not None else "."),
                                              giro_c is not None and abs(giro_c) >= U.RECORRIDO_CONTRARIA_MIN_DEG, ev3d))
            if c["center_offset_m"] > U.RECORRIDO_CENTRO_OTRA_LETRA_M:
                errores.append(_err_recorrido(mv, "figura en otro sitio",
                                              f"Centro del círculo a {c['center_offset_m']} m del teórico (umbral "
                                              f"{U.RECORRIDO_CENTRO_OTRA_LETRA_M:g} m).",
                                              c["center_offset_m"] > U.RECORRIDO_CENTRO_OTRA_LETRA_M
                                              + U.RECORRIDO_CENTRO_MARGEN_M, ev3d))
                continue
            e = abs(c["diam_err_pct"])
            if e > U.CIRCULO_TOL_PCT:
                deds.append(_ded(f"Círculo de {c['diameter_m']} m (debe ser {c['expected_m']:g} m)",
                                 U.escalon(e, U.CIRCULO_ESCALA), "geometria",
                                 f"Diámetro ajustado {c['diameter_m']} m, error {c['diam_err_pct']:+.1f}% "
                                 f"(tolerancia ±{U.CIRCULO_TOL_PCT:g}%)."))
            if c["center_offset_m"] > U.CIRCULO_CENTRO_TOL_M:
                deds.append(_ded("Círculo descentrado respecto a la línea central / letra",
                                 U.escalon(c["center_offset_m"], U.CIRCULO_CENTRO_ESCALA),
                                 "geometria", f"Centro desplazado {c['center_offset_m']} m del teórico."))
            if c["roundness_rms_m"] > U.CIRCULO_RMS_TOL_M:
                deds.append(_ded("Círculo poco redondo", U.escalon(c["roundness_rms_m"], U.CIRCULO_RMS_ESCALA), "geometria",
                                 f"Desviación radial RMS {c['roundness_rms_m']} m (tolerancia {U.CIRCULO_RMS_TOL_M:g} m)."))
        elif t == "line":
            if c["rms_dev_m"] > U.LINEA_RMS_TOL_M:
                deds.append(_ded(f"Falta de rectitud {c['from']}→{c['to']}", U.escalon(c["rms_dev_m"], U.LINEA_ESCALA),
                                 "geometria", f"Desviación lateral RMS {c['rms_dev_m']} m, máx. {c['max_dev_m']} m."))
        elif t == "halt":
            if c["min_s"] and c["duration_s"] < c["min_s"]:
                deficit = c["min_s"] - c["duration_s"]
                deds.append(_ded(f"Inmovilidad insuficiente en {c['at']} ({c['duration_s']} s de {c['min_s']:g} s)",
                                 U.escalon(deficit, U.PARADA_DEFICIT_ESCALA), "paradas",
                                 f"Velocidad < 0.15 m/s durante {c['duration_s']} s."))
            sq = max(c["front_offset_cm"], c["hind_offset_cm"])
            if sq > U.PARADA_CUADRADA_TOL_CM:
                which = "posterior" if c["hind_offset_cm"] >= c["front_offset_cm"] else "anterior"
                deds.append(_ded(f"Parada no cuadrada (bípedo {which})", U.escalon(sq, U.PARADA_CUADRADA_ESCALA), "paradas",
                                 f"Desfase longitudinal entre cascos {which}s: {sq} cm "
                                 f"(tolerancia {U.PARADA_CUADRADA_TOL_CM:g} cm)."))
            if c["immobility_cm"] > U.PARADA_INMOVIL_CM:
                deds.append(_ded("Falta de inmovilidad", 0.5, "paradas", f"Oscilación de la cruz {c['immobility_cm']} cm."))
            if c["dist_letter_m"] > U.PARADA_LETRA_M:
                deds.append(_ded(f"Parada fuera de la letra {c['at']}", 0.5, "precision", f"A {c['dist_letter_m']} m de {c['at']}."))
        elif t == "transition":
            late = c["late_m"]
            a = abs(late)
            if a > U.TRANSICION_TOL_M:
                cuando = "tarde" if late > 0 else "pronto"
                deds.append(_ded(f"Transición a {GAIT_ES[c['to']]} {cuando} en {c['at']}", U.escalon(a, U.TRANSICION_ESCALA),
                                 "transiciones", f"Cambio de aire a {a:.1f} m de la letra {c['at']} "
                                                 f"(tolerancia {U.TRANSICION_TOL_M:g} m)."))
        elif t == "transition_zone":
            if c["outside_m"] > 0:
                deds.append(_ded("Transición fuera de la zona indicada", U.escalon(c["outside_m"], U.ZONA_ESCALA), "transiciones",
                                 f"A {c['outside_m']} m fuera del tramo {c['zone']}."))
        elif t == "lengthening":
            r = c["ratio"]
            if r < c["min_ratio"]:
                pts = 1.0 if r >= U.ALARGAMIENTO_ESCALA_RATIO else 2.0
                deds.append(_ded("Alargamiento insuficiente", pts, "impulsion",
                                 f"Velocidad {c['speed_ext']} m/s vs {c['speed_ref']} m/s de trabajo (x{r}); "
                                 f"tranco {c['stride_ext_m']} m vs {c['stride_ref_m']} m. Se espera x{c['min_ratio']} o más."))
        elif t == "hnp":
            if c.get("pct_behind10", 0) > U.HNP_DETRAS10_PCT:
                deds.append(_ded("Nariz claramente detrás de la vertical", 1.0, "contacto",
                                 f"{c['pct_behind10']}% del tiempo >10° detrás; media {c['mean_deg']:+.1f}°."))
            elif c.get("mean_deg", 0) < 0:
                deds.append(_ded("Nariz detrás de la vertical", 0.5, "contacto",
                                 f"Media {c['mean_deg']:+.1f}° ({c['pct_behind']}% del tiempo detrás)."))
        elif t == "cesion":
            lado = "izquierda" if c["pierna"] == "L" else "derecha"
            if not c["lado_ok"]:
                deds.append(_ded(f"Cesión {c['from']}-{c['to']}: se desplaza hacia el lado contrario", 2.0, "lateral",
                                 f"Avance hacia la {'izquierda' if c['lado'] == 'L' else 'derecha'} del eje; la cesión a la "
                                 f"pierna {lado} va hacia el otro lado."))
            if c["eje_dev_abs_deg"] > U.CESION_EJE_TOL_DEG:
                deds.append(_ded(f"Cesión {c['from']}-{c['to']}: el caballo no va paralelo al lado largo",
                                 U.escalon(c["eje_dev_abs_deg"], U.CESION_EJE_ESCALA), "lateral",
                                 f"Eje del caballo a {c['eje_dev_abs_deg']}° del lado largo (tolerancia "
                                 f"{U.CESION_EJE_TOL_DEG:g}°, Manual FEI p. 17)."))
            if c["despl_ratio"] is not None and c["despl_ratio"] < U.CESION_DESPLAZ_MIN:
                deds.append(_ded(f"Cesión {c['from']}-{c['to']}: poco desplazamiento lateral", 1.0, "lateral",
                                 f"Se desplaza el {100 * c['despl_ratio']:.0f}% de lo que pide la figura."))
            if c["nuca_deg"] is not None and c["nuca_deg"] < -U.CESION_NUCA_TOL_DEG:
                deds.append(_ded(f"Cesión {c['from']}-{c['to']}: nuca hacia donde avanza", 0.5, "lateral",
                                 f"Flexión {abs(c['nuca_deg'])}° hacia el lado del avance; la hoja pide la nuca "
                                 f"ligeramente hacia la pierna que cede ({lado})."))
        elif t == "travers":
            if not c["grupa_dentro"]:
                deds.append(_ded("Travers: grupa hacia fuera", U.TRAVERS_GRUPA_FUERA_PTS, "lateral",
                                 f"La grupa va hacia fuera de la curva ({c['angulo_deg']}°)."))
            elif c["angulo_deg"] < U.TRAVERS_MIN_DEG:
                deds.append(_ded("Travers: poca lateralización", U.escalon(c["angulo_deg"], U.TRAVERS_ESCALA_MIN), "lateral",
                                 f"Ángulo grupa-espaldas {c['angulo_deg']}° frente a la trayectoria (Manual FEI p. 18: "
                                 f"~{U.TRAVERS_ANGULO_DEG:g}°; tolerancia desde {U.TRAVERS_MIN_DEG:g}°)."))
            elif c["angulo_deg"] > U.TRAVERS_MAX_DEG:
                deds.append(_ded("Travers: exceso de lateralización", 0.5, "lateral",
                                 f"Ángulo {c['angulo_deg']}° (más de {U.TRAVERS_MAX_DEG:g}°)."))
        elif t == "paso_atras":
            dif = abs(c["pasos"] - c["pedidos"])
            if U.escalon(dif, U.PASO_ATRAS_ESCALA):
                deds.append(_ded(f"Paso atrás: {c['pasos']} pasos (se piden {c['pedidos']})", U.escalon(dif, U.PASO_ATRAS_ESCALA),
                                 "paradas", f"Pasos contados por cada anterior que retrocede (Manual FEI p. 14); "
                                            f"retrocede {c['distancia_m']} m."))
            if c["desvio_m"] > U.PASO_ATRAS_DESVIO_M or abs(c["giro_deg"]) > U.PASO_ATRAS_GIRO_DEG:
                deds.append(_ded("Paso atrás torcido", 0.5, "paradas",
                                 f"Desvío lateral {c['desvio_m']} m, giro del eje {c['giro_deg']}° (tolerancia "
                                 f"{U.PASO_ATRAS_DESVIO_M:g} m y {U.PASO_ATRAS_GIRO_DEG:g}°)."))
            if c["cv_pct"] is not None and c["cv_pct"] > U.PASO_ATRAS_CV_PCT:
                deds.append(_ded("Paso atrás irregular", 0.5, "paradas", f"CV de los intervalos entre pasos {c['cv_pct']}%."))
        elif t == "cambio_pie":
            if c["dist_m"] > U.CAMBIO_ZONA_TOL_M:
                donde = c["at"] or "-".join(c["zone"])
                deds.append(_ded(f"Cambio de pie fuera de {donde}", 1.0, "transiciones",
                                 f"El cambio a {GAIT_ES[c['to']]} sale a {c['dist_m']} m (tolerancia {U.CAMBIO_ZONA_TOL_M:g} m)."))
        elif t == "trocado":
            if c["lead"] is not None and not c["lead_ok"]:
                deds.append(_ded("Pierde el galope trocado", 1.0, "aires",
                                 f"Galope a {GAIT_ES[c['lead']]}; la hoja pide {GAIT_ES[c['pedido']]} (trocado)."))
                cap = min(cap, FIREWALL)
        elif t == "circulos_decrecientes":
            if c["vueltas"] < c["esperadas"]:
                giro_t = c.get("giro_total_deg")
                errores.append(_err_recorrido(mv, f"{c['vueltas']} de {c['esperadas']} círculos",
                                              f"Solo se cierran {c['vueltas']} vueltas desde la letra (giro "
                                              f"{giro_t if giro_t is not None else '?'}° de {360 * c['esperadas']}°).",
                                              giro_t is not None and giro_t <= 360 * c["esperadas"] - 5
                                              - U.RECORRIDO_GIRO_MARGEN_DEG, ev3d))
            for k, cc in enumerate(c["circulos"]):
                e = abs(cc["diam_err_pct"])
                if e > U.CIRCULO_TOL_PCT:
                    deds.append(_ded(f"Círculo {k + 1}.º de {cc['diameter_m']} m (debe ser {cc['expected_m']:g} m)",
                                     U.escalon(e, U.CIRCULO_ESCALA), "geometria",
                                     f"Error de diámetro {cc['diam_err_pct']:+.1f}% (tolerancia ±{U.CIRCULO_TOL_PCT:g}%)."))
            for k, d in enumerate(c["decrementos_m"]):
                err = abs(d - U.DECRECIENTES_PASO_M)
                if err > U.DECRECIENTES_TOL_M:
                    deds.append(_ded(f"Círculos decrecientes: el radio baja {d} m del {k + 1}.º al {k + 2}.º",
                                     U.escalon(err, U.DECRECIENTES_ESCALA), "geometria",
                                     f"La hoja pide {U.DECRECIENTES_PASO_M:g} m menos de radio en cada vuelta "
                                     f"(tolerancia ±{U.DECRECIENTES_TOL_M:g} m)."))
    cambio_missing = [c for c in res["checks"] if c["type"] == "cambio_pie" and c.get("missing")]
    if cambio_missing:
        cap = min(cap, U.CAP_CAMBIO_NO_REALIZADO)
        deds.append(_ded("Cambio de pie no realizado", 1.0, "aires",
                         f"No hay cambio de mano del galope en el ejercicio. Nota máx. {U.CAP_CAMBIO_NO_REALIZADO:g} "
                         f"({manual_fei('p. 30 y 32')})."))
    for gf in res.get("gait_faults", []):
        expected = "/".join(GAIT_ES[g] for g in mv.gaits if g != "halt")
        wrong_lead = gf["gait"].startswith("canter") and any(g.startswith("canter") for g in mv.gaits)
        what = "Galope a mano contraria" if wrong_lead else "Rompe el aire"
        deds.append(_ded(f"{what}: {gf['strides']} trancos de {GAIT_ES[gf['gait']]}", U.GAIT_FALLO_PTS, "aires",
                         f"Entre {gf['t0']} s y {gf['t1']} s se detecta {GAIT_ES[gf['gait']]} (se pide {expected}). "
                         f"Error grave: nota máx. {FIREWALL:g}, {FIREWALL_RULE}."))
        cap = min(cap, FIREWALL)
    cvs = [v["cv_pct"] for v in res["regularity"].values()]
    if cvs and max(cvs) > U.REGULARIDAD_CV_PCT:
        g, v = max(res["regularity"].items(), key=lambda kv: kv[1]["cv_pct"])
        deds.append(_ded(f"Irregularidad del {GAIT_ES[g]}", U.escalon(v["cv_pct"], U.REGULARIDAD_ESCALA), "aires",
                         f"Variación de la duración del tranco {v['cv_pct']}% (tolerancia {U.REGULARIDAD_CV_PCT:g}%)."))
    raw = BASE - sum(d["pts"] for d in deds)
    note = _round_half(min(raw, cap))
    return {"n": mv.n, "letters": mv.letters, "text": mv.text, "directives": mv.directives, "coef": mv.coef,
            "note": note, "base": BASE, "capped": cap < 10 and raw > cap, "deductions": deds,
            "errores_recorrido": errores, "t0": res["t0"], "t1": res["t1"]}


def _cambios_iguales(movs: list[dict], res_by_n: dict) -> None:
    """Hoja de iniciados (pág. 65): los cambios de pie, simples o en el aire, todos iguales; los distintos del primero
    tienen nota 2. Solo en las hojas que lo dicen (la regla viene de la categoría: Art. 17, 1.2)."""
    first = None
    for m in movs:
        cks = [c for c in res_by_n[m["n"]]["checks"] if c["type"] == "cambio_pie" and not c.get("missing")]
        for c in cks:
            if first is None:
                first = c["tipo"]
            elif c["tipo"] != first:
                m["deductions"].append(_ded(f"Cambio de pie {c['tipo']} (el primero fue {first})", 0.0, "aires",
                                            f"{reglamento('hoja de iniciados, pág. 65')}: los cambios hechos de forma "
                                            f"distinta al primero tienen nota {U.NOTA_CAMBIO_DISTINTO:g}."))
                m["note"] = U.NOTA_CAMBIO_DISTINTO


def score_collective(analysis: dict, movs_scored: list[dict], conjunto: list[dict] | None = None) -> list[dict]:
    an = analysis
    bg = an["by_gait"]
    movs = an["movements"]
    if conjunto is None:
        conjunto = _hoja(an.get("hoja", CATEGORIA_COMPAT)).conjunto_medible
    out = []
    for col in conjunto:
        deds = []
        k = col["key"]
        if k == "A":
            cv = [v["cv_pct"] for m in movs for g, v in m["regularity"].items() if g != "walk"]
            if cv and np.mean(cv) > U.CONJ_A_CV_PCT:
                deds.append(_ded("Regularidad general mejorable", 0.5, "aires", f"CV medio del tranco {np.mean(cv):.1f}%."))
            nf = sum(len(m.get("gait_faults", [])) for m in movs)
            if nf:
                deds.append(_ded(f"{nf} ruptura(s) de aire en la prueba", min(2.0, 1.0 * nf), "aires", "Ver ejercicios señalados."))
        elif k == "B":
            for m in movs:
                for c in m["checks"]:
                    if c["type"] == "lengthening" and not c.get("missing") and c["ratio"] < c["min_ratio"]:
                        deds.append(_ded("Poca diferencia entre el aire de trabajo y el alargado", 1.0, "impulsion",
                                         f"Aumento de velocidad x{c['ratio']} (se espera ≥ x{c['min_ratio']})."))
            if "trot" in bg and bg["trot"]["speed_mean"] < U.CONJ_B_TROTE_MS:
                deds.append(_ded("Trote de trabajo con poca impulsión", 0.5, "impulsion", f"Velocidad media {bg['trot']['speed_mean']} m/s."))
        elif k == "C":
            can = bg.get("canter", {}).get("hnp", {})
            if can and can.get("pct_behind10", 0) > U.CONJ_C_GALOPE_DETRAS10_PCT:
                deds.append(_ded("Galope con la nariz >10° detrás de la vertical", 1.5, "contacto",
                                 f"{can['pct_behind10']}% del galope >10° detrás; media {can['mean_deg']:+.1f}°."))
            elif can and can.get("mean_deg", 0) < 0:
                deds.append(_ded("Galope con la nariz detrás de la vertical", 1.0, "contacto", f"Media {can['mean_deg']:+.1f}°."))
            tr = bg.get("trot", {}).get("hnp", {})
            if tr and tr.get("mean_deg", 0) < 0:
                deds.append(_ded("Trote con la nariz detrás de la vertical", 0.5, "contacto", f"Media {tr['mean_deg']:+.1f}°."))
            nev = len(an["events"]["caress"])
            if nev:
                deds.append(_ded("Atención/confianza: el jinete suelta la mano para acariciar", 0.5, "jinete", f"{nev} evento(s)."))
        elif k == "D" and an.get("rider_present", True):
            can = bg.get("canter", {})
            if can.get("rider_lean_deg", 0) > U.CONJ_D_TRONCO_DEG:
                deds.append(_ded("Tronco inclinado hacia delante en el galope", U.escalon(can["rider_lean_deg"], U.CONJ_D_TRONCO_ESCALA),
                                 "jinete", f"Inclinación media {can['rider_lean_deg']}° (vertical = 0°, tolerancia "
                                           f"{U.CONJ_D_TRONCO_DEG:g}°)."))
            # Rebote: exceso sobre la línea base de la sesión (descuenta el ruido de medida)
            b = np.array([m["rider"]["bounce_std_cm"] or 0 for m in movs])
            base_b = float(np.median(b))
            excess = np.sqrt(np.clip(b ** 2 - base_b ** 2, 0, None))
            k_w = int(np.argmax(excess))
            if excess[k_w] > U.CONJ_D_REBOTE_CM:
                deds.append(_ded(f"Asiento poco estable al trote (ejercicio {movs[k_w]['n']})",
                                 U.escalon(excess[k_w], U.CONJ_D_REBOTE_ESCALA), "jinete",
                                 f"Rebote de la pelvis respecto al dorso {b[k_w]:.1f} cm frente a {base_b:.1f} cm de base "
                                 f"(exceso {excess[k_w]:.1f} cm, tolerancia {U.CONJ_D_REBOTE_CM:g} cm)."))
            hjs = [g["hand_jitter_cm"] for g in bg.values() if g.get("hand_jitter_cm") is not None]
            hj = float(np.mean(hjs)) if hjs else 0.0
            if hj > U.CONJ_D_MANO_CM:
                deds.append(_ded("Mano de las riendas poco fija", 0.5, "jinete",
                                 f"Movimiento parásito medio {hj:.1f} cm (tolerancia {U.CONJ_D_MANO_CM:g} cm)."))
            # Pierna y pie (sólo con detector de cuerpo completo; umbrales provisionales: calibrar con jueces)
            heel = [g["rider_heel_down_deg"] for g in bg.values() if g.get("rider_heel_down_deg") is not None]
            if heel and np.mean(heel) < 0:
                deds.append(_ded("Talón subido", 0.5, "jinete",
                                 f"Talón {abs(np.mean(heel)):.0f}° por encima de la punta del pie de media (debe quedar más bajo)."))
            off = [g["rider_leg_offset_cm"] for g in bg.values() if g.get("rider_leg_offset_cm") is not None]
            if off and abs(np.mean(off)) > U.CONJ_D_PIERNA_CM:
                deds.append(_ded("Pierna adelantada" if np.mean(off) > 0 else "Pierna atrasada", 0.5, "jinete",
                                 f"Talón {abs(np.mean(off)):.0f} cm {'por delante' if np.mean(off) > 0 else 'por detrás'} "
                                 f"de la vertical de la cadera (tolerancia {U.CONJ_D_PIERNA_CM:g} cm)."))
        raw = BASE - sum(d["pts"] for d in deds)
        out.append({"key": k, "text": col["text"], "coef": col["coef"], "note": _round_half(raw), "deductions": deds})
    return out


def _descalificaciones(an: dict) -> tuple[list[dict], list[dict]]:
    """Descalificaciones del Art. 19 medibles y casos a revisar, con regla y evidencia."""
    ev = an["events"]
    dq, review = [], []
    for e in ev.get("two_hands", []):
        if e["disqualifying"]:
            why = ("la mano derecha va por delante de la izquierda" if e["motivo"] == "delante"
                   else f"la mano derecha en las riendas {e['dur_s']} s (máx. {U.MANO_DERECHA_MAX_S:g} s)")
            dq.append(PEN.descalificacion("mano_derecha", e["t"], f"A una mano: {why} (manos a < "
                                          f"{100 * U.MANOS_JUNTAS_M:.0f} cm durante {e['dur_s']} s).", dur_s=e["dur_s"]))
    for e in ev.get("one_hand", []):
        review.append({"t": e["t"], "reason": "Intermedia: posible conducción a una mano",
                       "evidence": f"La mano derecha a {e['dist_m']} m de la izquierda durante {e['dur_s']} s. "
                                   f"{PEN.SANCIONES['una_mano'].fuente}: descalifica. La cámara no ve las riendas: revisar."})
    for e in ev.get("fall", []):
        if e["kind"] == "fall":
            dq.append({**PEN.descalificacion(
                "caida", e["t"],
                f"Las caderas del jinete quedan {e['drop_m']} m por debajo de la cruz y a {e['dist_m']} m del dorso "
                f"durante {e['dur_s']} s (altura mínima de la cadera {e['hip_height_m']} m; montado: < "
                f"{U.CAIDA_DROP_M:g} m por debajo y < {U.CAIDA_HORIZ_M:g} m del dorso). Reconstrucción 3D con todas las "
                "cámaras."), "reason": "Caída del jinete", "rule": FALL_RULE})
        elif e["kind"] == "horse_fall":
            dq.append({**PEN.descalificacion(
                "caida", e["t"], f"El tronco del caballo baja a {e['min_z_m']} m del suelo durante {e['dur_s']} s "
                                 f"(de pie ~1,5 m; umbral {U.CAIDA_CABALLO_TRONCO_M:g} m)."),
                       "reason": "Caída del caballo", "rule": FALL_RULE})
        elif e["kind"] == "horse_fall_review":
            review.append({"t": e["t"], "reason": "Posible caída del caballo (rodilla o corvejón en el suelo)",
                           "evidence": f"Una rodilla o un corvejón a {e['min_z_m']} m del suelo durante {e['dur_s']} s. "
                                       f"Si toca el suelo con algo que no es el casco: {FALL_RULE}"})
        elif e["kind"] == "rider_lost":
            review.append({"t": e["t"], "reason": "Jinete no visible: posible caída",
                           "evidence": f"Durante {e['dur_s']} s ninguna pareja de cámaras reconstruye al jinete aunque el "
                                       "caballo sí se ve. Puede ser una caída sin evidencia directa o un fallo del "
                                       "detector: revisar el vídeo. Si se confirma la caída, la prueba queda descalificada."})
    for e in ev.get("out_of_arena", []):
        txt = (f"Los cuatro cascos fuera del cercado durante {e['dur_s']} s, entre {e['fuera_min_m']} y "
               f"{e['fuera_max_m']} m (cascos reconstruidos: {e['cascos_vistos']}), cerca de {e['pos']}.")
        if e["revisar"]:
            review.append({"t": e["t"], "reason": "Posibles cuatro cascos fuera de la pista",
                           "evidence": txt + f" Dentro del margen de medida ({U.FUERA_PISTA_MARGEN_M:g} m): revisar."})
        else:
            dq.append(PEN.descalificacion("fuera_pista", e["t"], txt))
    for e in ev.get("resistance", []):
        txt = (f"El caballo recorre {e['recorrido_m']} m en {e['dur_s']} s dentro de la prueba (umbral "
               f"{U.RESISTENCIA_AVANCE_M:g} m en {U.RESISTENCIA_MAX_S:g} s). La cámara no distingue una resistencia de "
               "que el jinete se pare.")
        if e["revisar"]:
            review.append({"t": e["t"], "reason": "Posible resistencia de más de 15 s",
                           "evidence": txt + f" Caballo visible el {100 * e['visible']:.0f}% del tiempo: revisar."})
        else:
            dq.append(PEN.descalificacion("resistencia", e["t"], txt))
    st = ev.get("start")
    if st and st["descalifica"]:
        dq.append(PEN.descalificacion("inicio_tarde", st["t_inicio_s"],
                                      f"Campana en {st['t_campana_s']} s y entrada por A en {st['t_inicio_s']} s "
                                      f"({st['retraso_s']} s, {st['motivo']})."))
    return dq, review


def score(analysis: dict, categoria: str | None = None) -> dict:
    """Nota de la reprise. La hoja sale de `categoria` o, si no se da, de la que usó `analyze`."""
    hj = _hoja(analysis.get("hoja", CATEGORIA_COMPAT)) if categoria is None else _hoja(_categoria(categoria).hoja)
    res_by_n = {m["n"]: m for m in analysis["movements"]}
    movs = [score_movement(mv, res_by_n[mv.n]) for mv in hj.movimientos]
    if any(c["type"] == "cambio_pie" for mv in hj.movimientos for c in mv.checks) and hj.clave == "senior_iniciados":
        _cambios_iguales(movs, res_by_n)
    coll = score_collective(analysis, movs, hj.conjunto_medible)
    ev = analysis["events"]
    # Penalizaciones con su regla de conteo (-5, -5, la 3.ª descalifica)
    caricias = [{"t": e["t"]} for e in ev["caress"]]
    pen_c, dq_c = PEN.contar(caricias, "caricia")
    # Errores de recorrido (VERIFICACION V7): solo los de evidencia sólida restan y cuentan para el 3.º (descalifica);
    # los dudosos van a "revisar" sin restar
    # Uno por ejercicio: la misma figura al revés y en otro sitio es un solo error de recorrido (criterio ROCA)
    errores = []
    for m in movs:
        sol = [e for e in m["errores_recorrido"] if e.get("solido", True)]
        if sol:
            errores.append({"t": m["t0"], "evidence": " ".join(f"{e['reason']}. {e['evidence']}" for e in sol)})
    pen_e, dq_e = PEN.contar(errores, "error_recorrido")
    penalties = pen_c + pen_e
    disq, review = _descalificaciones(analysis)
    disq += [d for d in (dq_c, dq_e) if d]
    s_er = PEN.SANCIONES["error_recorrido"]
    for m in movs:
        if any(e.get("solido", True) for e in m["errores_recorrido"]):
            continue                     # el ejercicio ya cuenta un error sólido: no se duplica en "revisar"
        for e in m["errores_recorrido"]:
            if not e.get("solido", True):
                review.append({"t": m["t0"], "reason": f"Posible {e['reason'][0].lower()}{e['reason'][1:]}",
                               "evidence": f"{e['evidence']} Evidencia insuficiente para restar: {'; '.join(e['dudas'])}. "
                                           f"Si el juez lo confirma: -{s_er.puntos:g} ({s_er.fuente}; el "
                                           f"{s_er.limite}.º descalifica). No se resta ni cuenta para el {s_er.limite}.º."})
    # Voz y chasquidos (Art. 19, pág. 25: -2 cada vez): detector experimental, a revisar, sin restar
    clicks = ev.get("clicks")
    for c in clicks or []:
        review.append({"t": c["t"], "reason": "Posible chasquido (detector experimental)",
                       "evidence": f"Impulso de {c['dur_ms']} ms, {c['snr_db']} dB sobre el fondo en 1,5-6 kHz. Si es "
                                   f"un chasquido para arrear: -{U.PEN_VOZ:g} puntos ({PEN.SANCIONES['voz'].fuente}). "
                                   "No se resta hasta validar el detector."})
    dur, lim = analysis.get("duracion_prueba_s"), hj.tiempo_limite_s
    if dur and lim and dur > lim:
        review.append({"t": None, "reason": "Prueba más larga que el límite de tiempo de la hoja",
                       "evidence": f"{dur:.0f} s de la entrada a la parada final; la hoja da {lim:.0f} s. El reglamento "
                                   "no dice la consecuencia en la doma: consultar con el juez."})
    not_eval = [{"reason": "Arrear con la voz o chasquidos (-2)",
                 "why": "Sin audio de la grabación." if clicks is None else
                 "La voz no se detecta; los chasquidos, con un detector experimental (van a 'revisar')."}]
    not_eval += [{"reason": f"Nota de conjunto {c['key']} ({c['text']}, coef. {c['coef']})",
                  "why": "No se mide con cámaras; queda fuera del máximo evaluado."}
                 for c in hj.conjunto if not c.get("medible", True)]
    if ev.get("start") is None:
        not_eval.append({"reason": "Más de 1 minuto en empezar tras la campana (descalifica)",
                         "why": "Falta la hora de la campana (t_campana_s)."})
    not_eval.append({"reason": "Maltrato, comportamiento inapropiado, heridas o cojera (eliminación / descalificación)",
                     "why": "No se pueden medir con cámaras: " + reglamento("Art. 19, pág. 23 y 25") + "."})
    if not analysis.get("rider_present", True):
        not_eval.append({"reason": "Jinete (nota D, caricias, manos, caídas)",
                         "why": "No se detectó ningún jinete montado: sesión sólo de caballo."})
    total_max = sum(10 * m["coef"] for m in movs) + sum(10 * c["coef"] for c in coll)
    gross = sum(m["note"] * m["coef"] for m in movs) + sum(c["note"] * c["coef"] for c in coll)
    pen = sum(p["pts"] for p in penalties)
    total = gross - pen
    return {
        "categoria": analysis.get("categoria"), "hoja": hj.clave, "hoja_fuente": hj.fuente,
        "movements": movs, "collective": coll, "penalties": penalties,
        "not_evaluable": not_eval,
        "disqualified": bool(disq), "disqualification_events": sorted(disq, key=lambda d: d["t"] or 0),
        # "eliminación" es solo por maltrato y mal comportamiento (Art. 19, pág. 25), que ROCA no detecta
        "eliminated": False, "elimination": [], "review": review,
        "gross": round(gross, 1), "penalty_pts": pen, "total": round(total, 1), "max": total_max,
        "max_hoja": hj.max_puntos, "percent": round(100 * total / total_max, 2),
    }
