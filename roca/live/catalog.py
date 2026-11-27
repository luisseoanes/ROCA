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
        "Prepara la transición", PRIORITY_FIGURE, "figura", _FIGURA_CD,
        "Faltan pocos metros para la letra de la siguiente transición de la hoja: media parada ahora para que el "
        "cambio de aire salga en la letra. Aviso anticipado, desactivado por defecto.", "next_letter_dist_m"),
    "prepara_parada": _e(
        "Prepara la parada", PRIORITY_FIGURE, "figura", _FIGURA_CD,
        "Faltan pocos metros para la letra de la parada: preparar con medias paradas para parar cuadrado en la "
        "letra. Aviso anticipado, desactivado por defecto.", "next_letter_dist_m"),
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
