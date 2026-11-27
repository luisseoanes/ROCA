"""Catálogo de avisos del modo en vivo (ESPEC §4.4).

Cada frase es corta (≤ 6 palabras), en positivo y dice qué hacer, no qué está mal: el jinete la oye en mitad del
ejercicio y tiene que poder obedecerla sin pensar. Textos propios de ROCA (no copiados del reglamento).

Campos de cada entrada:
  text        lo que se dice.
  priority    PRIORITY_* de contracts: seguridad (0) > aire (1) > figura (2) > postura (3).
  category    "seguridad" | "aire" | "figura" | "jinete" | "caballo".
  cooldown_s  tiempo mínimo antes de repetir la misma frase.
  why         qué mide y por qué importa; va al informe junto al aviso.
  metric      métrica de roca/live/metrics.py en la que se basa (documentación y evidencia).
  fuente      documento y página o artículo que la respalda (FUENTES; ESPEC_AMATEUR exige fuente en todas).
  area        área de trabajo (AREAS), para el modo "foco" y el informe.
  tipo        solo en los refuerzos ("refuerzo").

Las reglas (umbrales, histéresis, persistencia) están en roca/live/coach.py.
"""
from __future__ import annotations

from .contracts import PRIORITY_FIGURE, PRIORITY_GAIT, PRIORITY_POSTURE, PRIORITY_SAFETY

_POSTURA_CD = 15.0
_AIRE_CD = 15.0
_FIGURA_CD = 15.0
_SEGURIDAD_CD = 8.0


def _e(text, priority, category, cooldown_s, why, metric):
    return {"text": text, "priority": priority, "category": category, "cooldown_s": cooldown_s, "why": why,
            "metric": metric}


CATALOG: dict[str, dict] = {
    # ------------------------------------------------------------------ seguridad
    "jinete_fuera": _e(
        "Atención: jinete fuera del caballo", PRIORITY_SAFETY, "seguridad", _SEGURIDAD_CD,
        "Las caderas del jinete quedan más de 0,35 m por debajo de la cruz o a más de 1 m del dorso durante 1 s "
        "(mismo criterio que la detección de caídas del informe). Es un aviso para la pista, no una corrección.",
        "rider_drop_m"),
    "caballo_rapido": _e(
        "Media parada, calma al caballo", PRIORITY_SAFETY, "seguridad", _SEGURIDAD_CD,
        "El caballo va a más de 6,5 m/s durante más de 1 s: más rápido que cualquier galope de la prueba "
        "(galope largo ≈ 5 m/s). Puede ser un caballo que se escapa: lo primero es recuperar el control.",
        "speed_ms"),
    # ------------------------------------------------------------------ aire
    "mantener_galope": _e(
        "Mantén el galope", PRIORITY_GAIT, "aire", _AIRE_CD,
        "En un ejercicio de galope el caballo ha caído al trote (frecuencia del movimiento vertical del tronco "
        "de trote, ≥ 2 Hz, durante más de 1 s). Romper el aire es un error grave: la nota del ejercicio queda en 5 "
        "como máximo.", "gait"),
    "mantener_trote": _e(
        "Mantén el trote, activa la pierna", PRIORITY_GAIT, "aire", _AIRE_CD,
        "En un ejercicio de trote el caballo ha caído al paso (menos de 1,75 m/s sin parar). Romper el aire "
        "limita la nota del ejercicio a 5.", "gait"),
    "vuelve_trote": _e(
        "Vuelve al trote", PRIORITY_GAIT, "aire", _AIRE_CD,
        "En un ejercicio de trote el caballo se ha ido al galope (una sola subida y bajada del tronco por "
        "tranco). Es una ruptura del aire, igual de grave que caerse al paso.", "gait"),
    "vuelve_paso": _e(
        "Vuelve al paso", PRIORITY_GAIT, "aire", _AIRE_CD,
        "En un ejercicio de paso el caballo trota o galopa. Romper el aire limita la nota del ejercicio a 5.",
        "gait"),
    "alarga_galope": _e(
        "Alarga más el tranco", PRIORITY_GAIT, "aire", _AIRE_CD,
        "En el galope largo (KEH) la velocidad apenas pasa de la del galope de trabajo (menos de ×1,15). La hoja "
        "pide una diferencia clara de tranco y de cuadro; el informe exige ×1,2 o más.", "speed_ms"),
    "mas_impulsion": _e(
        "Más impulsión, activa la pierna", PRIORITY_GAIT, "aire", _AIRE_CD,
        "Trote en recta claramente más lento de lo normal (por debajo del umbral configurado). La impulsión cuenta "
        "en la nota de conjunto B. Desactivado por defecto: depende del caballo.", "speed_ms"),
    # ------------------------------------------------------------------ figura
    "circulo_grande": _e(
        "Cierra un poco el círculo", PRIORITY_FIGURE, "figura", _FIGURA_CD,
        "El círculo que se está trazando es más de un 10 % mayor que el de la hoja (ajuste de círculo a los "
        "últimos 5 s de trayectoria). El informe descuenta desde un 5 % de error en el diámetro.",
        "circle_diam_m"),
    "circulo_pequeno": _e(
        "Agranda el círculo", PRIORITY_FIGURE, "figura", _FIGURA_CD,
        "El círculo es más de un 10 % menor que el de la hoja. Un círculo pequeño también suele perder ritmo y "
        "equilibrio.", "circle_diam_m"),
    "linea_recta": _e(
        "Mira la letra, línea recta", PRIORITY_FIGURE, "figura", _FIGURA_CD,
        "En una diagonal o en la línea central el caballo se separa más de 0,75 m de la línea entre las letras. "
        "Las directrices piden rectitud; mirar la letra de destino ayuda a ir recto.", "line_dev_m"),
    "prepara_transicion": _e(
        "Prepara: en {letra}, {aire}", PRIORITY_FIGURE, "figura", 4.0,
        "Faltan 6-9 m para la letra de la siguiente transición de la hoja: media parada ahora para que el cambio de "
        "aire salga en la letra. Aviso anticipado (activo en modo reprise).", "letter_dist_m"),
    "prepara_parada": _e(
        "Prepara la parada en {letra}", PRIORITY_FIGURE, "figura", 4.0,
        "Faltan 6-9 m para la letra de la parada: medias paradas para parar recto y cuadrado en la letra. Aviso "
        "anticipado (activo en modo reprise).", "letter_dist_m"),
    "prepara_cambio": _e(
        "Prepara el cambio en {letra}", PRIORITY_FIGURE, "figura", 4.0,
        "Faltan 6-9 m para la letra del cambio de pie de la hoja: enderezar y preparar la ayuda. Aviso anticipado "
        "(activo en modo reprise).", "letter_dist_m"),
    "transicion_tarde": _e(
        "Transición ya, pasaste la letra", PRIORITY_FIGURE, "figura", _FIGURA_CD,
        "La transición de la hoja tenía que hacerse en la letra y el caballo ya va más de 2 m pasado sin cambiar de "
        "aire (la tolerancia de la nota), descontado lo que tarda ROCA en reconocer el aire (1,5 s).", "gait"),
    "esquina": _e(
        "Aprovecha la esquina", PRIORITY_FIGURE, "figura", _FIGURA_CD,
        "En la última esquina el caballo ha pasado más de 1,5 m más lejos del rincón que la trayectoria de la hoja: "
        "ha cortado la esquina. Para la siguiente, entrar en el rincón con la incurvación de un cuarto de vuelta.",
        "corner_m"),
    "cesion_paralela": _e(
        "Cesión: caballo paralelo a pista", PRIORITY_FIGURE, "figura", _FIGURA_CD,
        "En la cesión a la pierna el eje del caballo se abre más de 10° respecto al lado largo: debe ir casi paralelo, "
        "con la nuca ligeramente hacia la pierna que cede.", "cesion_eje_dev_deg"),
    "travers_grupa": _e(
        "Más grupa dentro", PRIORITY_FIGURE, "figura", _FIGURA_CD,
        "En el semicírculo en travers la grupa va hacia dentro menos de 15° (el manual pide unos 35°, constante): "
        "apenas lateraliza.", "travers_angulo_deg"),
    "paso_atras_corto": _e(
        "Faltan pasos atrás", PRIORITY_FIGURE, "figura", _FIGURA_CD,
        "El caballo ha dejado de retroceder con al menos un paso menos de los que pide la hoja (cada anterior que "
        "retrocede es un paso), confirmado por lo poco que ha retrocedido.", "paso_atras_pasos"),
    "paso_atras_recto": _e(
        "Atrás recto, piernas iguales", PRIORITY_FIGURE, "figura", _FIGURA_CD,
        "En el paso atrás el caballo se ha torcido: el eje ha girado más de 10° o se ha desviado más de 30 cm de la "
        "línea recta.", "paso_atras_giro_deg"),
    "galope_mano": _e(
        "Corrige el galope, otra mano", PRIORITY_GAIT, "aire", _AIRE_CD,
        "El galope va a la mano contraria de la que pide la hoja (fuera de los tramos de trocado pedidos). Es un "
        "error grave del aire: nota máxima 5.", "lead"),
    "cambio_pie": _e(
        "Pide el cambio, ahora", PRIORITY_GAIT, "aire", _AIRE_CD,
        "Pasada la letra del cambio de pie, los trancos de galope siguen a la mano de antes: el cambio no ha salido. "
        "Un cambio no realizado deja la nota en 4,5 como máximo.", "lead"),
    # ------------------------------------------------------------------ jinete
    "tronco_adelante": _e(
        "Hombros atrás, tronco vertical", PRIORITY_POSTURE, "jinete", _POSTURA_CD,
        "Tronco del jinete (pelvis a cuello) más de 8° por delante de la vertical. Cargar los hombros hacia "
        "delante descarga el asiento y empuja al caballo sobre las espaldas; el informe lo descuenta en la nota D "
        "desde 8°.", "rider_lean_deg"),
    "tronco_atras": _e(
        "Hombros sobre la cadera", PRIORITY_POSTURE, "jinete", _POSTURA_CD,
        "Tronco del jinete más de 8° por detrás de la vertical. Ir echado atrás bloquea la cadera y deja la "
        "pierna por delante; la línea oreja-hombro-cadera-talón debe ser vertical.", "rider_lean_deg"),
    "mira_adelante": _e(
        "Mira adelante, barbilla arriba", PRIORITY_POSTURE, "jinete", _POSTURA_CD,
        "La cabeza del jinete cae más de 25° por delante de la línea del tronco: está mirando al suelo o al "
        "cuello del caballo. Mirar adelante endereza el tronco y prepara la figura.", "rider_head_drop_deg"),
    "talon_abajo": _e(
        "Talón abajo", PRIORITY_POSTURE, "jinete", _POSTURA_CD,
        "El talón está casi a la altura de la punta del pie (menos de 3° por debajo). El talón bajo da una pierna "
        "estable y un asiento profundo; el informe descuenta el talón subido.", "heel_down_deg"),
    "pierna_atras": _e(
        "Pierna atrás, bajo la cadera", PRIORITY_POSTURE, "jinete", _POSTURA_CD,
        "El talón va más de 12 cm por delante de la vertical de la cadera (pierna adelantada, posición de "
        "\"silla\"). La pierna debe caer bajo el cuerpo para dar la ayuda en su sitio.", "leg_offset_m"),
    "pierna_cincha": _e(
        "Pierna a la cincha", PRIORITY_POSTURE, "jinete", _POSTURA_CD,
        "El talón va más de 12 cm por detrás de la vertical de la cadera (pierna atrasada): el jinete se apoya en "
        "la horcajadura y pierde la ayuda de la pierna.", "leg_offset_m"),
    "manos_quietas": _e(
        "Manos quietas sobre la cruz", PRIORITY_POSTURE, "jinete", _POSTURA_CD,
        "La mano de las riendas se mueve respecto a la cruz más de 7 cm en los últimos 3 s (movimiento parásito, "
        "descontado el ruido de medida). Una mano quieta da un contacto estable. El informe usa 4,5 cm, pero como "
        "media de toda la sesión: una ventana corta varía más.",
        "hand_jitter_cm"),
    "acompana_cadera": _e(
        "Acompaña con la cadera", PRIORITY_POSTURE, "jinete", _POSTURA_CD,
        "La pelvis del jinete rebota sobre el dorso al ritmo del trote más de 1,2 cm (cota inferior, ya descontado "
        "el ruido de medida): el asiento no acompaña. "
        "El rebote molesta al caballo en el dorso y le hace perder ritmo.", "seat_bounce_cm"),
    # ------------------------------------------------------------------ caballo
    "nariz_adelante": _e(
        "Cede la mano, nariz adelante", PRIORITY_POSTURE, "caballo", _POSTURA_CD,
        "El plano nasal del caballo va por detrás de la vertical (más de 2°). El reglamento pide la nuca como punto "
        "más alto y la nariz ligeramente por delante; detrás de la vertical se asocia a más conflicto y peor "
        "bienestar. El informe lo descuenta en contacto y en la nota C.", "hnp_deg"),
}

# ---------------------------------------------------------------------------- ola 4: jinetes amateurs adultos
# ESPEC_AMATEUR §3.1. Fuentes (texto en docs/documentacionDOMA/txt/, solo en local):
#   RET   Reglamento de Equitación de Trabajo RFHE 2026 (12-Reglamento-Equitacion-Trabajo-2026-def)
#   FEI   Manual FEI de jueces de doma 2025 (fei_manual_jueces_doma_2025)
#   USDF  Glosario USDF de términos de juicio 2015 (usdf_glosario_juicio_2015), por entrada
_SEG = PRIORITY_SAFETY
CATALOG.update({
    # ------------------------------------------------------------------ seguridad (incluida la reglamentaria)
    "suelta_derecha": _e(
        "Suelta la derecha", _SEG, "seguridad", _SEGURIDAD_CD,
        "A una mano (seniors domados), la mano derecha está en las riendas, junto a la izquierda (< 10 cm), desde "
        "hace casi 1 s. Más de 3 s descalifican; el aviso sale antes de 1,5 s para que dé tiempo a soltarla. Nunca se "
        "avisa montando a dos manos (iniciados, intermedia).", "rhand_lhand_m"),
    "cuidado_pista": _e(
        "Cuidado, la pista", _SEG, "seguridad", _SEGURIDAD_CD,
        "Tres cascos están sobre la valla de la pista de 40 × 20 m o fuera. Con los cuatro fuera se descalifica.",
        "hoof_edge_m"),
    "jinete_descolocado": _e(
        "Al centro de la silla", _SEG, "seguridad", _SEGURIDAD_CD,
        "La pelvis del jinete se ha desplazado más de 15 cm a un lado de la línea media del caballo: va descolocado "
        "y en riesgo de caer (la caída descalifica). Hay que sentarse en el centro de la silla.", "rider_lat_off_m"),
    # ------------------------------------------------------------------ jinete
    "hombros_nivelados": _e(
        "Hombros nivelados, al centro", PRIORITY_POSTURE, "jinete", _POSTURA_CD,
        "El tronco se inclina más de 6° hacia un lado (vista de frente). La alineación lateral pide el peso repartido "
        "igual a los dos lados; inclinarse desplaza el peso y desequilibra al caballo en la curva.", "rider_lat_lean_deg"),
    "cadera_colapsada": _e(
        "Estira el costado, peso centrado", PRIORITY_POSTURE, "jinete", _POSTURA_CD,
        "La línea de los hombros y la de las caderas se cierran más de 8° por un lado: el jinete se hunde en la "
        "cintura (cadera colapsada) y carga mal el peso.", "rider_collapse_deg"),
    "mira_dentro": _e(
        "Mira dentro del círculo", PRIORITY_POSTURE, "jinete", _POSTURA_CD,
        "En la curva, los hombros del jinete giran hacia fuera más de 10°. Hombros y mirada deben acompañar la curva "
        "hacia dentro (alineación de rotación) para que el caballo se incurve con ella.", "rider_shoulder_rot_deg"),
    "manos_altas": _e(
        "Baja las manos", PRIORITY_POSTURE, "jinete", _POSTURA_CD,
        "La mano de las riendas va más de 45 cm por encima de la cruz: se rompe la línea codo-mano-boca. Criterio "
        "de entrenamiento ROCA, por calibrar con jinetes reales.", "hand_height_m"),
    "manos_juntas": _e(
        "Junta las manos", PRIORITY_POSTURE, "jinete", _POSTURA_CD,
        "A dos manos, las manos se separan más de 25 cm. Deben ir juntas y quietas. Solo a dos manos (iniciados e "
        "intermedia).", "hands_gap_m"),
    "manos_nivel": _e(
        "Manos a la misma altura", PRIORITY_POSTURE, "jinete", _POSTURA_CD,
        "A dos manos, una mano va más de 8 cm más alta que la otra: el contacto queda desigual.", "hands_level_m"),
    "codos_pegados": _e(
        "Codos pegados al cuerpo", PRIORITY_POSTURE, "jinete", _POSTURA_CD,
        "Un codo se separa del costado más de 20 cm. Los codos cerca del cuerpo dan una mano estable y elástica.",
        "elbow_out_m"),
    "pierna_quieta": _e(
        "Pierna quieta y larga", PRIORITY_POSTURE, "jinete", _POSTURA_CD,
        "El talón se mueve respecto a la cadera del jinete más de 6 cm (movimiento parásito, como la mano). La pierna debe "
        "estar quieta y bien estirada hacia abajo; si se mueve, el caballo no entiende la ayuda.", "leg_jitter_cm"),
    # ------------------------------------------------------------------ caballo
    "nuca_arriba": _e(
        "Sube la nuca, cuello largo", PRIORITY_POSTURE, "caballo", _POSTURA_CD,
        "La nuca está a menos de 30 cm por encima de la cruz: el cuello va encogido o bajo y la nuca deja de ser el "
        "punto más alto, como pide el reglamento.", "poll_height_m"),
    "cabeza_alta": _e(
        "Mano suave, que baje la cabeza", PRIORITY_POSTURE, "caballo", _POSTURA_CD,
        "El plano nasal va más de 25° por delante de la vertical: el caballo saca la nariz hacia delante y arriba, "
        "por encima de la mano (evita el contacto).", "hnp_deg"),
    "incurva_dentro": _e(
        "Incurva hacia dentro", PRIORITY_POSTURE, "caballo", _POSTURA_CD,
        "En la curva, la cabeza y el cuello van hacia fuera más de 8° respecto al eje del cuerpo: el caballo va "
        "contraincurvado. Debe incurvarse según la curva de la figura.", "head_bend_deg"),
    "grupa_recta": _e(
        "Endereza, grupa en la línea", PRIORITY_POSTURE, "caballo", _POSTURA_CD,
        "En la recta, el eje del caballo (cruz-grupa) se abre más de 6° respecto a la dirección de avance: la grupa "
        "va fuera de la línea y el caballo pierde la rectitud.", "body_dev_deg"),
    "ritmo_tranquilo": _e(
        "Frena el ritmo, sin prisa", PRIORITY_POSTURE, "caballo", _POSTURA_CD,
        "El tempo (trancos por minuto) va más de un 12 % por encima del habitual de este caballo en este aire "
        "(línea base de la sesión). Con prisa se pierde el equilibrio y la cadencia.", "gait_freq_hz"),
    "mas_actividad": _e(
        "Más actividad, activa detrás", PRIORITY_POSTURE, "caballo", _POSTURA_CD,
        "Tempo y velocidad más de un 12 % por debajo de lo habitual de este caballo en este aire: le falta "
        "actividad (va detrás de la pierna).", "gait_freq_hz"),
    "ritmo_regular": _e(
        "Busca un ritmo regular", PRIORITY_POSTURE, "caballo", _POSTURA_CD,
        "Al trote, el tronco del caballo sube y baja distinto en una diagonal que en la otra (componente a la "
        "mitad de su frecuencia > 28 %): el ritmo es irregular. Si persiste en varios días, que lo vea el entrenador o el veterinario (puede ser una cojera; "
        "ROCA no la diagnostica).", "irregularity_pct"),
    # ------------------------------------------------------------------ refuerzo positivo (ESPEC_AMATEUR §3.4)
    "bien": _e(
        "Bien", PRIORITY_POSTURE, "jinete", 20.0,
        "Tras un aviso, la métrica ha vuelto a estar bien en menos de 6 s y se ha mantenido 2 s. Confirmar que la "
        "corrección ha funcionado fija lo aprendido.", None),
    "muy_bien": _e(
        "Así, muy bien", PRIORITY_POSTURE, "jinete", 20.0,
        "Igual que «Bien»; se alternan para no repetir siempre lo mismo.", None),
})
CATALOG["bien"]["tipo"] = CATALOG["muy_bien"]["tipo"] = "refuerzo"
REFUERZOS = ("bien", "muy_bien")

# Área de cada frase, para Coach(modo="foco", foco=[...]) y para el informe
AREAS: dict[str, str] = {
    "jinete_fuera": "seguridad", "caballo_rapido": "seguridad", "suelta_derecha": "seguridad",
    "cuidado_pista": "seguridad", "jinete_descolocado": "seguridad",
    "mantener_galope": "aire", "mantener_trote": "aire", "vuelve_trote": "aire", "vuelve_paso": "aire",
    "alarga_galope": "aire",
    "mas_impulsion": "ritmo", "ritmo_tranquilo": "ritmo", "mas_actividad": "ritmo", "ritmo_regular": "ritmo",
    "circulo_grande": "figura", "circulo_pequeno": "figura", "prepara_transicion": "figura",
    "prepara_parada": "figura", "prepara_cambio": "figura", "transicion_tarde": "figura", "esquina": "figura",
    "cesion_paralela": "lateral", "travers_grupa": "lateral", "paso_atras_corto": "figura",
    "paso_atras_recto": "figura", "galope_mano": "aire", "cambio_pie": "aire",
    "linea_recta": "rectitud", "grupa_recta": "rectitud",
    "tronco_adelante": "tronco", "tronco_atras": "tronco", "hombros_nivelados": "tronco",
    "cadera_colapsada": "tronco",
    "mira_adelante": "mirada", "mira_dentro": "mirada",
    "talon_abajo": "pierna", "pierna_atras": "pierna", "pierna_cincha": "pierna", "pierna_quieta": "pierna",
    "manos_quietas": "manos", "manos_altas": "manos", "manos_juntas": "manos", "manos_nivel": "manos",
    "codos_pegados": "manos",
    "acompana_cadera": "asiento",
    "nariz_adelante": "contacto", "nuca_arriba": "contacto", "cabeza_alta": "contacto",
    "incurva_dentro": "incurvacion",
    "bien": "refuerzo", "muy_bien": "refuerzo",
}

_RET, _FEI, _USDF = "Reglamento ET RFHE 2026", "Manual FEI de jueces de doma 2025", "Glosario USDF 2015"
_ROCA = "criterio de entrenamiento ROCA"
# Fuente de cada frase (documento y página/artículo; USDF por entrada del glosario, con su página del PDF)
FUENTES: dict[str, str] = {
    "jinete_fuera": f"{_RET}, Art. 19, p. 24 (la caída descalifica); mismo criterio que metrics.events.detect_fall",
    "caballo_rapido": f"{_ROCA} (seguridad): más rápido que cualquier galope de la prueba",
    "suelta_derecha": f"{_RET}, Preámbulo p. 3 y Art. 19 p. 23 (mano derecha > 3 s descalifica, seniors domados); "
                      "Art. 17 p. 19 (a una mano en domados)",
    "cuidado_pista": f"{_RET}, Art. 19 p. 23 (los cuatro cascos fuera descalifican); Art. 15 p. 15 (pista 40 × 20 m)",
    "jinete_descolocado": f"{_FEI}, p. 23 (sentado en el centro de la silla); {_RET}, Art. 19 p. 24 (caída)",
    "mantener_galope": f"{_FEI}, p. 25 (firewall: error grave, nota ≤ 5); {_RET}, Anexo I (escala)",
    "mantener_trote": f"{_FEI}, p. 25 (firewall)", "vuelve_trote": f"{_FEI}, p. 25 (firewall)",
    "vuelve_paso": f"{_FEI}, p. 25 (firewall)",
    "alarga_galope": f"{_FEI}, p. 8-9 (galope medio y largo: trancos alargados sin prisa)",
    "mas_impulsion": f"{_USDF}, ACTIVITY p. 1 y BEHIND THE LEG p. 2",
    "circulo_grande": f"{_RET}, Anexo II (directrices: trazado y geometría de los círculos)",
    "circulo_pequeno": f"{_RET}, Anexo II (directrices: trazado y geometría de los círculos)",
    "linea_recta": f"{_FEI}, p. 8 (recto en las rectas); {_USDF}, CROOKEDNESS 4 p. 3",
    "prepara_transicion": f"{_FEI}, p. 4 (transiciones en la letra, caballo recto); {_RET}, Anexo II (hoja)",
    "prepara_parada": f"{_FEI}, p. 13 (parada atenta, recta y cuadrada); {_RET}, Anexo II (hoja de la categoría)",
    "prepara_cambio": f"{_FEI}, p. 4 (cambios en la letra, con el caballo recto); {_RET}, Anexo II",
    "transicion_tarde": f"{_FEI}, p. 4, punto 7 (lo que se pide en un punto se hace cuando el cuerpo del jinete está "
                        "sobre él; si se llega a la letra en diagonal o en perpendicular, cuando la nariz del caballo "
                        "llega a la pista en la letra); umbral TRANSICION_TOL_M de roca/reglas/umbrales.py",
    "esquina": f"{_FEI}, p. 15 (giro en ángulo recto pasando por la esquina, ¼ de vuelta) y p. 28 (entrar en las "
               "esquinas)",
    "cesion_paralela": f"{_FEI}, p. 17 (cesión a la pierna); {_RET}, Anexo II pág. 64 (iniciados, ej. 4: rectitud "
                       "del cuerpo); umbral CESION_EJE_TOL_DEG",
    "travers_grupa": f"{_FEI}, p. 18-19 (travers, ángulo constante de ~35°); umbral TRAVERS_MIN_DEG",
    "paso_atras_corto": f"{_FEI}, p. 14 (paso atrás: los pasos se cuentan por cada anterior); {_RET}, Anexo II pág. 64 "
                        "(iniciados, ej. 6: 4 pasos atrás)",
    "paso_atras_recto": f"{_FEI}, p. 14 (desviarse de la línea recta es un fallo grave); umbrales PASO_ATRAS_GIRO_DEG "
                        "y PASO_ATRAS_DESVIO_M",
    "galope_mano": f"{_FEI}, p. 25 (firewall) y p. 9 (galope trocado solo donde se pide); {_RET}, Anexo II",
    "cambio_pie": f"{_FEI}, p. 15 y p. 20 (cambio simple y en el aire); umbral CAP_CAMBIO_NO_REALIZADO",
    "tronco_adelante": f"{_FEI}, p. 23 (tronco alto y flexible); {_USDF}, ALIGNMENT 2a p. 1",
    "tronco_atras": f"{_FEI}, p. 23; {_USDF}, ALIGNMENT 2a p. 1 (oreja-hombro-cadera-talón en vertical)",
    "hombros_nivelados": f"{_USDF}, ALIGNMENT 2b p. 1 (alineación lateral: peso igual a los dos lados)",
    "cadera_colapsada": f"{_USDF}, ALIGNMENT 2b p. 1 (el cuerpo no se hunde en la cintura)",
    "mira_adelante": f"{_FEI}, p. 23 (tronco alto); {_ROCA} (cabeza respecto al tronco)",
    "mira_dentro": f"{_USDF}, ALIGNMENT 2c p. 1 (alineación de rotación); {_FEI}, p. 15 (incurvación en la curva)",
    "talon_abajo": f"{_FEI}, p. 23 (los talones, el punto más bajo)",
    "pierna_atras": f"{_USDF}, ALIGNMENT 2a p. 1; {_FEI}, p. 23 (piernas estiradas hacia abajo)",
    "pierna_cincha": f"{_USDF}, ALIGNMENT 2a p. 1; {_FEI}, p. 23",
    "pierna_quieta": f"{_FEI}, p. 23 (piernas quietas y bien estiradas)",
    "manos_quietas": f"{_FEI}, p. 23 (manos llevadas con firmeza, quietas)",
    "manos_altas": f"{_FEI}, p. 23 (línea recta codo-mano-boca); {_ROCA} (umbral)",
    "manos_juntas": f"{_FEI}, p. 23 (manos juntas); {_RET}, Art. 17 p. 19 (a dos manos en iniciados e intermedia)",
    "manos_nivel": f"{_FEI}, p. 23 (manos juntas, pulgar arriba)",
    "codos_pegados": f"{_FEI}, p. 23 (codos cerca del cuerpo)",
    "acompana_cadera": f"{_FEI}, p. 23 (absorber el movimiento con riñones y caderas)",
    "nariz_adelante": f"{_FEI}, p. 3 (plano nasal algo por delante de la vertical); {_USDF}, BEHIND THE VERTICAL p. 2",
    "nuca_arriba": f"{_FEI}, p. 3 y p. 22 (la nuca, el punto más alto)",
    "cabeza_alta": f"{_USDF}, ABOVE THE BIT y AGAINST THE BIT p. 1",
    "incurva_dentro": f"{_FEI}, p. 15 (en los cambios de dirección, la incurvación se ajusta a la curva de la "
                      f"línea); {_USDF}, BEND p. 2 (incurvación defectuosa: «bent toward the wrong direction»)",
    "grupa_recta": f"{_FEI}, p. 3 y p. 8 (recto en las rectas); {_USDF}, CROOKEDNESS 2 p. 3",
    "ritmo_tranquilo": f"{_FEI}, p. 7 (sin prisa); {_USDF}, HURRIED p. 5 y TEMPO p. 10",
    "mas_actividad": f"{_USDF}, ACTIVITY p. 1 y BEHIND THE LEG p. 2",
    "ritmo_regular": f"{_FEI}, p. 3 (la regularidad de los aires es fundamental); {_USDF}, IRREGULAR p. 5",
    "bien": f"{_ROCA} (ESPEC_AMATEUR §3.4: confirmar la corrección)",
    "muy_bien": f"{_ROCA} (ESPEC_AMATEUR §3.4)",
}
for _k, _c in CATALOG.items():
    _c["fuente"] = FUENTES[_k]
    _c["area"] = AREAS[_k]
