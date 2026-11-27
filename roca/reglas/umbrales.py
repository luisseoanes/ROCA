"""Todos los umbrales de nota (y, en su sección, los de aviso), cada uno con su fuente o su justificación.

Cada umbral se registra con `_u(nombre, valor, unidad, estado, fuente)`:
  * estado "verificado": sale tal cual del reglamento ET 2026 o del manual de jueces FEI (página citada);
  * estado "criterio ROCA": el documento da el criterio cualitativo (p. ej. "trazado y geometría", "rectitud") pero no
    un número; el número es de ROCA y se justifica. Son los que hay que calibrar con jueces;
  * estado "pendiente de juez": lectura dudosa del documento.

`UMBRALES` reúne el registro; `tests/test_reglas.py` comprueba que cada nombre aparece en
`docs/reglas/TRAZABILIDAD.md`. Las escalas de deducción son tuplas ((hasta, puntos), ...): `escalon(x, escala)`
devuelve los puntos del primer tramo cuyo "hasta" no se supera.
"""
from __future__ import annotations

import math

from .fuentes import CRITERIO_ROCA, manual_fei, reglamento

VERIFICADO = "verificado"
CRITERIO = "criterio ROCA"
PENDIENTE = "pendiente de juez"

UMBRALES: dict[str, dict] = {}
INF = math.inf


def _u(nombre: str, valor, unidad: str, estado: str, fuente: str):
    UMBRALES[nombre] = {"valor": valor, "unidad": unidad, "estado": estado, "fuente": fuente}
    return valor


def escalon(x: float, escala) -> float:
    """Puntos del primer tramo (hasta, puntos) con x <= hasta."""
    for hasta, pts in escala:
        if x <= hasta:
            return pts
    return escala[-1][1]


# ============================================================================ escala y topes de nota
NOTA_MAX = _u("NOTA_MAX", 10.0, "nota", VERIFICADO, reglamento("Anexo I, pág. 50; 'Clasificación', pág. 28: 0-10 con medios puntos"))
PASO_NOTA = _u("PASO_NOTA", 0.5, "nota", VERIFICADO, reglamento("Anexo I, pág. 50: 'será admisible la utilización de medios puntos'"))
BASE = _u("BASE", 9.0, "nota", CRITERIO,
          f"{CRITERIO_ROCA}: sin defectos medibles se parte de 9 ('muy bien', Anexo I) porque la cámara no acredita la "
          "expresión que justifica un 10")
FIREWALL = _u("FIREWALL", 5.0, "nota", VERIFICADO,
              manual_fei("p. 25: un error grave limita la nota a 5 como máximo ('firewall'). En ET es criterio de "
                         "juicio FEI, no artículo del reglamento"))
CAP_CAMBIO_NO_REALIZADO = _u("CAP_CAMBIO_NO_REALIZADO", 4.5, "nota", VERIFICADO,
                             manual_fei("p. 30 y 32: cambio de pie no realizado o perdido, 'below 5'"))
NOTA_CAMBIO_DISTINTO = _u("NOTA_CAMBIO_DISTINTO", 2.0, "nota", VERIFICADO,
                          reglamento("hoja de iniciados, pág. 65: los cambios hechos de forma distinta al primero "
                                     "tendrán nota 2"))

# ============================================================================ penalizaciones y descalificaciones (Art. 19)
PEN_ERROR_RECORRIDO = _u("PEN_ERROR_RECORRIDO", 5.0, "puntos", VERIFICADO,
                         reglamento("Art. 19, pág. 25 y 'Error de recorrido', pág. 29: -5 el 1.º y el 2.º"))
ERRORES_RECORRIDO_DESCALIFICA = _u("ERRORES_RECORRIDO_DESCALIFICA", 3, "n.º", VERIFICADO,
                                   reglamento("Art. 19, pág. 24: el tercer error de recorrido descalifica"))
PEN_CARICIA = _u("PEN_CARICIA", 5.0, "puntos", VERIFICADO, reglamento("Art. 19, pág. 24-25: -5 la 1.ª y la 2.ª"))
CARICIAS_DESCALIFICA = _u("CARICIAS_DESCALIFICA", 3, "n.º", VERIFICADO,
                          reglamento("Art. 19, pág. 24 y pág. 29: la tercera caricia descalifica"))
PEN_VOZ = _u("PEN_VOZ", 2.0, "puntos", VERIFICADO, reglamento("Art. 19, pág. 25: arrear con la voz o chasquidos, -2 cada vez"))
MANO_DERECHA_MAX_S = _u("MANO_DERECHA_MAX_S", 3.0, "s", VERIFICADO,
                        reglamento("Art. 19, pág. 23: la mano derecha más de 3 s al acortar las riendas descalifica "
                                   "(solo a una mano)"))
RESISTENCIA_MAX_S = _u("RESISTENCIA_MAX_S", 15.0, "s", VERIFICADO,
                       reglamento("Art. 19, pág. 23: resistirse más de 15 s a avanzar o al paso atrás descalifica"))
INICIO_MAX_S = _u("INICIO_MAX_S", 60.0, "s", VERIFICADO,
                  reglamento("Art. 19, pág. 23 y cap. III, 1, pág. 26: más de 1 minuto en empezar tras la campana"))

# ============================================================================ detección de eventos sancionables
CARICIA_DIST_M = _u("CARICIA_DIST_M", 0.16, "m", CRITERIO,
                    f"{CRITERIO_ROCA}: mano a menos de 16 cm del cuello (cruz-nuca) y por delante de la otra mano; "
                    "cubre el ancho de la mano más el error 3D (~3 cm)")
CARICIA_MIN_S = _u("CARICIA_MIN_S", 0.4, "s", CRITERIO, f"{CRITERIO_ROCA}: una caricia dura más que un ajuste de riendas")
MANOS_JUNTAS_M = _u("MANOS_JUNTAS_M", 0.10, "m", CRITERIO,
                    f"{CRITERIO_ROCA}: la derecha 'en las riendas' si está a menos de 10 cm de la izquierda")
MANO_DERECHA_DELANTE_M = _u("MANO_DERECHA_DELANTE_M", 0.03, "m", CRITERIO,
                            f"{CRITERIO_ROCA}: 'por delante' = más de 3 cm hacia la nuca (error 3D de la mano ~1-2 cm)")
MANO_DERECHA_DELANTE_MIN_S = _u("MANO_DERECHA_DELANTE_MIN_S", 0.5, "s", CRITERIO,
                                f"{CRITERIO_ROCA}: el Art. 19 no da duración; 0,5 s filtra el ruido de un fotograma")
CAIDA_DROP_M = _u("CAIDA_DROP_M", 0.35, "m", CRITERIO, f"{CRITERIO_ROCA}: montado = caderas a menos de 35 cm bajo la cruz")
CAIDA_HORIZ_M = _u("CAIDA_HORIZ_M", 1.0, "m", CRITERIO, f"{CRITERIO_ROCA}: montado = caderas a menos de 1 m del dorso")
CAIDA_MIN_S = _u("CAIDA_MIN_S", 1.0, "s", CRITERIO, f"{CRITERIO_ROCA}: fuera del caballo 1 s seguido")
CAIDA_CABALLO_TRONCO_M = _u("CAIDA_CABALLO_TRONCO_M", 0.8, "m", CRITERIO,
                            f"{CRITERIO_ROCA}: tronco (cruz, dorso, grupa) a menos de 0,8 m del suelo (de pie ~1,5 m): "
                            "el caballo está en el suelo")
CAIDA_CABALLO_RODILLA_M = _u("CAIDA_CABALLO_RODILLA_M", 0.12, "m", CRITERIO,
                             f"{CRITERIO_ROCA}: rodilla o corvejón a menos de 12 cm del suelo (de pie ~0,45 m): toca "
                             "el suelo con algo que no es el casco (Art. 19, pág. 24)")
FUERA_PISTA_MARGEN_M = _u("FUERA_PISTA_MARGEN_M", 0.15, "m", CRITERIO,
                          f"{CRITERIO_ROCA}: los 4 cascos más de 15 cm fuera del cercado (3 veces el error 3D del "
                          "casco) es descalificación segura; entre 0 y 15 cm, revisar")
FUERA_PISTA_MIN_S = _u("FUERA_PISTA_MIN_S", 0.2, "s", CRITERIO, f"{CRITERIO_ROCA}: 0,2 s seguidos, no un fotograma")
RESISTENCIA_AVANCE_M = _u("RESISTENCIA_AVANCE_M", 1.5, "m", CRITERIO,
                          f"{CRITERIO_ROCA}: 'no avanza' = no se aleja más de 1,5 m en 15 s; las paradas de la hoja "
                          "duran mucho menos")
VISIBLE_MIN_FRAC = _u("VISIBLE_MIN_FRAC", 0.8, "fracción", CRITERIO,
                      f"{CRITERIO_ROCA}: con menos del 80 % de fotogramas reconstruidos la descalificación pasa a "
                      "'revisar'")

# ============================================================================ errores de recorrido medibles
RECORRIDO_CENTRO_OTRA_LETRA_M = _u("RECORRIDO_CENTRO_OTRA_LETRA_M", 4.0, "m", CRITERIO,
                                   f"{CRITERIO_ROCA}: figura en otra letra si el centro del círculo está a más de 4 m "
                                   "del teórico (entre letras hay 14 m; un círculo descentrado normal se queda en 1-2 m)")
RECORRIDO_GIRO_MIN_DEG = _u("RECORRIDO_GIRO_MIN_DEG", 270.0, "°", CRITERIO,
                            f"{CRITERIO_ROCA}: figura saltada si en el ejercicio no se gira ni 270° en torno al centro")
# Evidencia sólida (VERIFICACION V7, "mejor callar que equivocarse"): un error de recorrido solo resta -5 (y el 3.º
# solo descalifica) si el 3D del caballo es bueno en el ejercicio y la medida sale con margen claro sobre el umbral.
# Si no, va a "revisar" sin restar. Con huecos, la trayectoria del caballo se rellena con rectas
# (kinematics._nanfill) y una figura bien hecha puede parecer no hecha.
RECORRIDO_COBERTURA_MIN = _u("RECORRIDO_COBERTURA_MIN", 0.80, "fracción", CRITERIO,
                             f"{CRITERIO_ROCA} (decisión del orquestador, VERIFICACION V7): el tronco del caballo "
                             "(cruz, mitad del dorso o grupa) triangulado en al menos el 80 % de los fotogramas del "
                             "ejercicio para restar un error de recorrido")
RECORRIDO_HUECO_MAX_S = _u("RECORRIDO_HUECO_MAX_S", 1.0, "s", CRITERIO,
                           f"{CRITERIO_ROCA}: trayectoria completa si ningún hueco sin caballo triangulado dura más de "
                           "1 s (al trote son ~3 m rellenados con una recta: un cuarto de un círculo de 10 m)")
RECORRIDO_GIRO_MARGEN_DEG = _u("RECORRIDO_GIRO_MARGEN_DEG", 90.0, "°", CRITERIO,
                               f"{CRITERIO_ROCA}: margen claro bajo el umbral de giro (figura no realizada o vueltas "
                               "que faltan): que falte al menos un cuarto de vuelta más (giro ≤ 180°; en los círculos "
                               "decrecientes, ≥ 90° menos de lo pedido)")
RECORRIDO_CONTRARIA_MIN_DEG = _u("RECORRIDO_CONTRARIA_MIN_DEG", 180.0, "°", CRITERIO,
                                 f"{CRITERIO_ROCA}: círculo a la mano contraria con margen claro si, desde la letra, "
                                 "gira al menos media vuelta en el sentido contrario al de la hoja (no un arranque "
                                 "dudoso ni ruido de la trayectoria)")
RECORRIDO_CENTRO_MARGEN_M = _u("RECORRIDO_CENTRO_MARGEN_M", 2.0, "m", CRITERIO,
                               f"{CRITERIO_ROCA}: margen claro sobre RECORRIDO_CENTRO_OTRA_LETRA_M (centro a más de "
                               "6 m del teórico; el error de posición del 3D real llega a ~1-2 m)")

# ============================================================================ deducciones por ejercicio (escalas)
FALTA_ELEMENTO = _u("FALTA_ELEMENTO", 2.0, "puntos", CRITERIO,
                    f"{CRITERIO_ROCA}: elemento no detectado (sin pruebas de error de recorrido): 'insuficiente'")
CIRCULO_TOL_PCT = _u("CIRCULO_TOL_PCT", 5.0, "%", CRITERIO,
                     f"{CRITERIO_ROCA}: directriz 'trazado y geometría' (hoja de alevines, pág. 51); ±5 % = ±0,5 m en 10 m")
CIRCULO_ESCALA = _u("CIRCULO_ESCALA", ((10.0, 0.5), (15.0, 1.0), (INF, 1.5)), "% -> puntos", CRITERIO,
                    f"{CRITERIO_ROCA}: 0,5 por cada 5 % más de error")
CIRCULO_CENTRO_TOL_M = _u("CIRCULO_CENTRO_TOL_M", 0.75, "m", CRITERIO, f"{CRITERIO_ROCA}: centro a más de 0,75 m del teórico")
CIRCULO_CENTRO_ESCALA = _u("CIRCULO_CENTRO_ESCALA", ((1.5, 0.5), (INF, 1.0)), "m -> puntos", CRITERIO, CRITERIO_ROCA)
CIRCULO_RMS_TOL_M = _u("CIRCULO_RMS_TOL_M", 0.25, "m", CRITERIO, f"{CRITERIO_ROCA}: redondez, RMS radial 0,25 m")
CIRCULO_RMS_ESCALA = _u("CIRCULO_RMS_ESCALA", ((0.5, 0.5), (INF, 1.0)), "m -> puntos", CRITERIO, CRITERIO_ROCA)
LINEA_RMS_TOL_M = _u("LINEA_RMS_TOL_M", 0.25, "m", CRITERIO, f"{CRITERIO_ROCA}: directriz 'rectitud'; RMS lateral 0,25 m")
LINEA_ESCALA = _u("LINEA_ESCALA", ((0.5, 0.5), (INF, 1.0)), "m -> puntos", CRITERIO, CRITERIO_ROCA)
PARADA_DEFICIT_ESCALA = _u("PARADA_DEFICIT_ESCALA", ((2.0, 1.0), (INF, 1.5)), "s -> puntos", CRITERIO,
                           f"{CRITERIO_ROCA}: inmovilidad de 4\" (hoja de alevines, pág. 51) no cumplida")
PARADA_CUADRADA_TOL_CM = _u("PARADA_CUADRADA_TOL_CM", 10.0, "cm", CRITERIO,
                            f"{CRITERIO_ROCA}: 'caballo cuadrado' (hoja de alevines, ej. 6); desfase entre cascos de un bípedo")
PARADA_CUADRADA_ESCALA = _u("PARADA_CUADRADA_ESCALA", ((18.0, 0.5), (INF, 1.0)), "cm -> puntos", CRITERIO, CRITERIO_ROCA)
PARADA_INMOVIL_CM = _u("PARADA_INMOVIL_CM", 3.0, "cm", CRITERIO, f"{CRITERIO_ROCA}: oscilación de la cruz en la parada")
PARADA_LETRA_M = _u("PARADA_LETRA_M", 1.5, "m", CRITERIO,
                    f"{CRITERIO_ROCA}; {manual_fei('p. 30')}: ~5 m de la letra es 'max 5'; ROCA descuenta desde 1,5 m")
TRANSICION_TOL_M = _u("TRANSICION_TOL_M", 2.0, "m", CRITERIO,
                      f"{CRITERIO_ROCA}; {manual_fei('p. 9')}: las transiciones 'en la letra' (los hombros a su altura)")
TRANSICION_ESCALA = _u("TRANSICION_ESCALA", ((4.0, 1.0), (6.0, 1.5), (INF, 2.0)), "m -> puntos", CRITERIO, CRITERIO_ROCA)
ZONA_ESCALA = _u("ZONA_ESCALA", ((3.0, 1.0), (INF, 2.0)), "m -> puntos", CRITERIO,
                 f"{CRITERIO_ROCA}: transición fuera del tramo 'entre H y E' de la hoja")
ALARGAMIENTO_RATIO_LARGO = _u("ALARGAMIENTO_RATIO_LARGO", 1.2, "x", CRITERIO,
                              f"{CRITERIO_ROCA}: galope largo al menos x1,2 la velocidad de trabajo")
ALARGAMIENTO_RATIO_MEDIO = _u("ALARGAMIENTO_RATIO_MEDIO", 1.15, "x", CRITERIO,
                              f"{CRITERIO_ROCA}: trote y galope medio al menos x1,15 (alargan menos que el largo)")
ALARGAMIENTO_ESCALA_RATIO = _u("ALARGAMIENTO_ESCALA_RATIO", 1.1, "x", CRITERIO,
                               f"{CRITERIO_ROCA}: por debajo de x1,1 la deducción sube de 1 a 2")
HNP_DETRAS10_PCT = _u("HNP_DETRAS10_PCT", 20.0, "%", CRITERIO,
                      f"{CRITERIO_ROCA}; {manual_fei('p. 25')}: problemas de contacto, cuello encogido; categorías de "
                      "Kienapfel 2014 (> 10° detrás)")
GAIT_FALLO_PTS = _u("GAIT_FALLO_PTS", 1.0, "puntos", CRITERIO, f"{CRITERIO_ROCA}: además del tope FIREWALL")
REGULARIDAD_CV_PCT = _u("REGULARIDAD_CV_PCT", 6.0, "%", CRITERIO,
                        f"{CRITERIO_ROCA}: CV robusto de la duración del tranco (directriz 'regularidad')")
REGULARIDAD_ESCALA = _u("REGULARIDAD_ESCALA", ((9.0, 0.5), (INF, 1.0)), "% -> puntos", CRITERIO, CRITERIO_ROCA)

# controles nuevos (§2.4)
CESION_EJE_TOL_DEG = _u("CESION_EJE_TOL_DEG", 10.0, "°", CRITERIO,
                        f"{CRITERIO_ROCA}; {manual_fei('p. 17')}: en la diagonal, el caballo 'lo más paralelo posible' "
                        "al lado largo")
CESION_EJE_ESCALA = _u("CESION_EJE_ESCALA", ((20.0, 0.5), (INF, 1.0)), "° -> puntos", CRITERIO, CRITERIO_ROCA)
CESION_DESPLAZ_MIN = _u("CESION_DESPLAZ_MIN", 0.6, "fracción", CRITERIO,
                        f"{CRITERIO_ROCA}: desplazamiento lateral al menos el 60 % del de la figura (D-B: 9,4 m)")
CESION_NUCA_TOL_DEG = _u("CESION_NUCA_TOL_DEG", 2.0, "°", CRITERIO,
                         f"{CRITERIO_ROCA}; {manual_fei('p. 17')} y hoja de iniciados, ej. 4: nuca ligeramente hacia "
                         "la pierna que cede; se descuenta si va más de 2° hacia el lado al que se avanza")
TRAVERS_ANGULO_DEG = _u("TRAVERS_ANGULO_DEG", 35.0, "°", VERIFICADO, manual_fei("p. 18: travers, ángulo constante de ~35°"))
TRAVERS_MIN_DEG = _u("TRAVERS_MIN_DEG", 15.0, "°", CRITERIO, f"{CRITERIO_ROCA}: menos de 15° no se ve lateralización")
TRAVERS_ESCALA_MIN = _u("TRAVERS_ESCALA_MIN", ((8.0, 1.0), (15.0, 0.5)), "° -> puntos", CRITERIO, CRITERIO_ROCA)
TRAVERS_MAX_DEG = _u("TRAVERS_MAX_DEG", 50.0, "°", CRITERIO, f"{CRITERIO_ROCA}: más de 50° es exceso de lateralización")
TRAVERS_GRUPA_FUERA_PTS = _u("TRAVERS_GRUPA_FUERA_PTS", 2.0, "puntos", CRITERIO,
                             f"{CRITERIO_ROCA}: grupa fuera en vez de dentro, el ejercicio no se ha hecho")
PASO_ATRAS_ESCALA = _u("PASO_ATRAS_ESCALA", ((1, 0.0), (2, 0.5), (INF, 1.0)), "pasos de diferencia -> puntos",
                       CRITERIO, f"{CRITERIO_ROCA}; {manual_fei('p. 14')}: los pasos se cuentan por cada anterior que "
                       "retrocede. El contador acierta ±1 paso (sintético, 2-4 cm de ruido): una diferencia de 1 no se "
                       "descuenta")
PASO_ATRAS_DESVIO_M = _u("PASO_ATRAS_DESVIO_M", 0.3, "m", CRITERIO,
                         f"{CRITERIO_ROCA}; {manual_fei('p. 14')}: desviar la grupa de la línea recta es falta grave")
PASO_ATRAS_GIRO_DEG = _u("PASO_ATRAS_GIRO_DEG", 10.0, "°", CRITERIO, f"{CRITERIO_ROCA}: el eje gira más de 10° (torcido)")
PASO_ATRAS_CV_PCT = _u("PASO_ATRAS_CV_PCT", 30.0, "%", CRITERIO, f"{CRITERIO_ROCA}: pasos irregulares (CV de su duración)")
CAMBIO_ZONA_TOL_M = _u("CAMBIO_ZONA_TOL_M", 3.0, "m", CRITERIO,
                       f"{CRITERIO_ROCA}: cambio 'en B' a más de 3 m de la letra (el tranco de galope mide ~3 m)")
CAMBIO_SIMPLE_MAX_S = _u("CAMBIO_SIMPLE_MAX_S", 5.0, "s", CRITERIO,
                         f"{CRITERIO_ROCA}; {manual_fei('p. 15')}: el cambio simple tiene 3-5 pasos de paso (~2,5-4 s "
                         "con las transiciones); más de 5 s sin galope no es un cambio")
DECRECIENTES_PASO_M = _u("DECRECIENTES_PASO_M", 2.0, "m", VERIFICADO,
                         reglamento("hoja de iniciados, ej. 9 y 11, pág. 64: 2 m menos de radio en cada vuelta"))
DECRECIENTES_TOL_M = _u("DECRECIENTES_TOL_M", 0.5, "m", CRITERIO, f"{CRITERIO_ROCA}: el radio baja 2 ± 0,5 m")
DECRECIENTES_ESCALA = _u("DECRECIENTES_ESCALA", ((1.0, 0.5), (INF, 1.0)), "m -> puntos", CRITERIO, CRITERIO_ROCA)
INCURVACION_TOL_DEG = _u("INCURVACION_TOL_DEG", 2.0, "°", CRITERIO,
                         f"{CRITERIO_ROCA}; {manual_fei('p. 15')}: el caballo ajusta la incurvación a la curva; contra "
                         "incurvación si la cabeza va más de 2° hacia fuera")
TEMPO_TOL_PCT = _u("TEMPO_TOL_PCT", 8.0, "%", CRITERIO,
                   f"{CRITERIO_ROCA}: frecuencia del tranco ±8 % de la referencia del propio caballo (prisa / falta de "
                   "actividad)")

# ============================================================================ notas de conjunto
CONJ_A_CV_PCT = _u("CONJ_A_CV_PCT", 4.5, "%", CRITERIO, f"{CRITERIO_ROCA}: CV medio del tranco en la prueba")
CONJ_B_TROTE_MS = _u("CONJ_B_TROTE_MS", 2.9, "m/s", CRITERIO, f"{CRITERIO_ROCA}: trote de trabajo con poca impulsión")
CONJ_C_GALOPE_DETRAS10_PCT = _u("CONJ_C_GALOPE_DETRAS10_PCT", 25.0, "%", CRITERIO, CRITERIO_ROCA)
CONJ_D_TRONCO_DEG = _u("CONJ_D_TRONCO_DEG", 8.0, "°", CRITERIO, f"{CRITERIO_ROCA}: tronco > 8° adelante en el galope")
CONJ_D_TRONCO_ESCALA = _u("CONJ_D_TRONCO_ESCALA", ((12.0, 1.0), (INF, 1.5)), "° -> puntos", CRITERIO, CRITERIO_ROCA)
CONJ_D_REBOTE_CM = _u("CONJ_D_REBOTE_CM", 0.6, "cm", CRITERIO, f"{CRITERIO_ROCA}: rebote de la pelvis sobre la base de la sesión")
CONJ_D_REBOTE_ESCALA = _u("CONJ_D_REBOTE_ESCALA", ((1.2, 0.5), (INF, 1.0)), "cm -> puntos", CRITERIO, CRITERIO_ROCA)
CONJ_D_MANO_CM = _u("CONJ_D_MANO_CM", 4.5, "cm", CRITERIO, f"{CRITERIO_ROCA}: provisional, calibrar con jinetes reales")
CONJ_D_PIERNA_CM = _u("CONJ_D_PIERNA_CM", 12.0, "cm", CRITERIO,
                      f"{CRITERIO_ROCA}: talón a más de 12 cm de la vertical de la cadera (provisional)")

# ============================================================================ chasquidos (audio, experimental)
CHASQUIDO_BANDA_HZ = _u("CHASQUIDO_BANDA_HZ", (1500.0, 6000.0), "Hz", CRITERIO,
                        f"{CRITERIO_ROCA}: el chasquido de lengua es un impulso de banda ancha con energía de 1,5 a 6 kHz; "
                        "las pisadas y el viento quedan por debajo")
CHASQUIDO_SNR_DB = _u("CHASQUIDO_SNR_DB", 14.0, "dB", CRITERIO, f"{CRITERIO_ROCA}: pico sobre el fondo móvil de 1 s")
CHASQUIDO_MAX_MS = _u("CHASQUIDO_MAX_MS", 25.0, "ms", CRITERIO, f"{CRITERIO_ROCA}: un chasquido dura menos de 25 ms")

# ============================================================================ avisos (roca-avisos)
# Sección reservada para los umbrales del Coach en vivo (roca/live/coach.py). La rellena el agente roca-avisos con
# `_u(...)` igual que arriba, para que cada aviso tenga su fuente o su justificación y aparezca en TRAZABILIDAD.md.
# Cada umbral es (entrada, salida): el aviso se activa al pasar la entrada y se apaga al volver tras la salida
# (histéresis). En vivo se mira una ventana de 0,6-3 s, no la media de un ejercicio: por eso varios se apartan del
# umbral de nota equivalente (y se dice por qué). Medidas del sintético con estados verdad + 2 cm de ruido.
AVISO_TRONCO_ADELANTE_DEG = _u("AVISO_TRONCO_ADELANTE_DEG", (8.0, 6.0), "°", CRITERIO,
    f"{CRITERIO_ROCA}: igual que CONJ_D_TRONCO_DEG (nota D); {manual_fei('p. 23: tronco alto')}")
AVISO_TRONCO_ATRAS_DEG = _u("AVISO_TRONCO_ATRAS_DEG", (-8.0, -6.0), "°", CRITERIO,
    f"{CRITERIO_ROCA}: simétrico del anterior (la nota no lo mira; tronco atrás es igual de incorrecto)")
AVISO_CABEZA_CAIDA_DEG = _u("AVISO_CABEZA_CAIDA_DEG", (25.0, 18.0), "°", CRITERIO,
    f"{CRITERIO_ROCA}: cabeza respecto al tronco; ideal sintético ±6°")
AVISO_TALON_DEG = _u("AVISO_TALON_DEG", (3.0, 5.0), "°", CRITERIO,
    f"{CRITERIO_ROCA}: la nota descuenta con el talón por encima de la punta (< 0°) de media; en vivo se avisa con "
    f"el talón casi plano (< 3°): el ideal va a 12 ± 3°; {manual_fei('p. 23: los talones, el punto más bajo')}")
AVISO_PIERNA_ADELANTE_M = _u("AVISO_PIERNA_ADELANTE_M", (0.12, 0.09), "m", CRITERIO,
    f"{CRITERIO_ROCA}: igual que CONJ_D_PIERNA_CM")
AVISO_PIERNA_ATRAS_M = _u("AVISO_PIERNA_ATRAS_M", (-0.12, -0.09), "m", CRITERIO, f"{CRITERIO_ROCA}: simétrico")
AVISO_MANO_CM = _u("AVISO_MANO_CM", (7.0, 5.5), "cm", CRITERIO,
    f"{CRITERIO_ROCA}: CONJ_D_MANO_CM (4,5) es media de la sesión; una ventana de 3 s llega a 5,7 cm en el ideal por "
    "la Fusion y a 6,7 en el demo (mano a 2,7 cm de media)")
AVISO_ASIENTO_CM = _u("AVISO_ASIENTO_CM", (1.2, 0.8), "cm", CRITERIO,
    f"{CRITERIO_ROCA}: cota inferior de la amplitud del rebote al ritmo del trote; ideal 0, demo (rebote 4,5 cm) 1,4-2,5")
AVISO_NARIZ_DEG = _u("AVISO_NARIZ_DEG", (-2.0, 0.0), "°", CRITERIO,
    f"{CRITERIO_ROCA}: la nota descuenta con la media < 0°; en 0,6 s el ideal baja a 0,0°; {manual_fei('p. 3')}")
AVISO_CIRCULO_PCT = _u("AVISO_CIRCULO_PCT", (10.0, 7.0), "%", CRITERIO,
    f"{CRITERIO_ROCA}: segundo escalón de CIRCULO_ESCALA (10 %); el primero (5 %) no se distingue en 5 s de arco")
AVISO_LINEA_M = _u("AVISO_LINEA_M", (0.75, 0.5), "m", CRITERIO,
    f"{CRITERIO_ROCA}: desviación sostenida; la nota usa el RMS de la línea (LINEA_RMS_TOL_M)")
AVISO_ALARGAMIENTO_RATIO = _u("AVISO_ALARGAMIENTO_RATIO", (1.15, 1.2), "x", CRITERIO,
    f"{CRITERIO_ROCA}: alevines (galope largo, ALARGAMIENTO_RATIO_LARGO 1,2): se avisa por debajo de x1,15. En iniciados "
    "(trote y galope medio, ALARGAMIENTO_RATIO_MEDIO 1,15) se avisa por debajo de x1,10")
AVISO_VELOCIDAD_MS = _u("AVISO_VELOCIDAD_MS", (6.5, 6.0), "m/s", CRITERIO,
    f"{CRITERIO_ROCA} (seguridad): más rápido que cualquier galope de la prueba (galope largo ~5 m/s)")
AVISO_JINETE_FUERA = _u("AVISO_JINETE_FUERA", (1.0, 0.8), "x", CRITERIO,
    "max(caída / CAIDA_DROP_M, distancia / CAIDA_HORIZ_M): el criterio de caída de la nota")
AVISO_LATERAL_DEG = _u("AVISO_LATERAL_DEG", (6.0, 4.0), "°", CRITERIO,
    f"{CRITERIO_ROCA}: inclinación lateral del tronco; ideal ±2,4°; Glosario USDF, ALIGNMENT 2b")
AVISO_COLAPSO_DEG = _u("AVISO_COLAPSO_DEG", (8.0, 5.0), "°", CRITERIO,
    f"{CRITERIO_ROCA}: hombros frente a caderas; ideal ≤ 5,9°; Glosario USDF, ALIGNMENT 2b")
AVISO_HOMBROS_FUERA_DEG = _u("AVISO_HOMBROS_FUERA_DEG", (-10.0, -6.0), "°", CRITERIO,
    f"{CRITERIO_ROCA}: giro de los hombros hacia fuera en la curva; ideal ±4°; Glosario USDF, ALIGNMENT 2c")
AVISO_MANO_ALTA_M = _u("AVISO_MANO_ALTA_M", (0.45, 0.40), "m", CRITERIO,
    f"{CRITERIO_ROCA}: mano sobre la cruz; ideal 0,27-0,35 m; por calibrar con jinetes reales")
AVISO_MANOS_SEPARADAS_M = _u("AVISO_MANOS_SEPARADAS_M", (0.25, 0.20), "m", CRITERIO,
    f"{CRITERIO_ROCA}: a dos manos; {manual_fei('p. 23: manos juntas')}")
AVISO_MANOS_NIVEL_M = _u("AVISO_MANOS_NIVEL_M", (0.08, 0.05), "m", CRITERIO, f"{CRITERIO_ROCA}: a dos manos")
AVISO_CODO_M = _u("AVISO_CODO_M", (0.14, 0.11), "m", CRITERIO,
    f"{CRITERIO_ROCA}: codo separado del costado; jinete sintético a dos manos: mediana 2,5 cm, máx. 7,3 cm con "
    f"3 cm de ruido (ideales de alevines e iniciados); a una mano solo se mira el codo izquierdo; {manual_fei('p. 23')}")
AVISO_PIERNA_QUIETA_CM = _u("AVISO_PIERNA_QUIETA_CM", (6.0, 4.5), "cm", CRITERIO,
    f"{CRITERIO_ROCA}: como la mano; ideal ≤ 2,4 cm; {manual_fei('p. 23: piernas quietas')}")
AVISO_NUCA_M = _u("AVISO_NUCA_M", (0.30, 0.36), "m", CRITERIO,
    f"{CRITERIO_ROCA}: nuca sobre la cruz; ideal 0,49-0,63 m; {manual_fei('p. 3: la nuca, el punto más alto')}")
AVISO_NARIZ_ALTA_DEG = _u("AVISO_NARIZ_ALTA_DEG", (25.0, 20.0), "°", CRITERIO,
    f"{CRITERIO_ROCA}: nariz por delante y arriba; ideal ≤ 9°; Glosario USDF, ABOVE THE BIT")
AVISO_CONTRAINCURVADO_DEG = _u("AVISO_CONTRAINCURVADO_DEG", (-8.0, -5.0), "°", CRITERIO,
    f"{CRITERIO_ROCA}: cabeza hacia fuera en la curva; ideal ±2,7°; INCURVACION_TOL_DEG (2°) es para la media")
AVISO_GRUPA_DEG = _u("AVISO_GRUPA_DEG", (6.0, 4.0), "°", CRITERIO,
    f"{CRITERIO_ROCA}: eje cruz-grupa frente al avance en la recta; ideal ±1,2°; Glosario USDF, CROOKEDNESS 2")
AVISO_PRISA_PCT = _u("AVISO_PRISA_PCT", (12.0, 8.0), "%", CRITERIO,
    f"{CRITERIO_ROCA}: tempo sobre la línea base del caballo; TEMPO_TOL_PCT (8 %) es para el ejercicio entero, "
    "la frecuencia en 1,5 s varía ±5 %")
AVISO_ACTIVIDAD_PCT = _u("AVISO_ACTIVIDAD_PCT", (-12.0, -8.0), "%", CRITERIO, f"{CRITERIO_ROCA}: simétrico")
AVISO_IRREGULAR_PCT = _u("AVISO_IRREGULAR_PCT", (28.0, 20.0), "%", CRITERIO,
    f"{CRITERIO_ROCA}: componente a la mitad de la frecuencia del trote; ideal mediana 10 %, p99 32 % sin filtrar")
AVISO_MANO_DERECHA_M = _u("AVISO_MANO_DERECHA_M", (0.10, 0.15), "m", CRITERIO,
    "MANOS_JUNTAS_M: la derecha en las riendas; aviso antes de MANO_DERECHA_MAX_S")
AVISO_CASCOS_VALLA_M = _u("AVISO_CASCOS_VALLA_M", (0.0, 0.15), "m", CRITERIO,
    f"{CRITERIO_ROCA}: tercer casco sobre la valla (los cuatro fuera descalifican, Art. 19, pág. 23)")
AVISO_DESCOLOCADO_M = _u("AVISO_DESCOLOCADO_M", (0.15, 0.10), "m", CRITERIO,
    f"{CRITERIO_ROCA}: pelvis a un lado de la línea media del caballo")
AVISO_CESION_DEG = _u("AVISO_CESION_DEG", (CESION_EJE_TOL_DEG, 7.0), "°", CRITERIO,
    "CESION_EJE_TOL_DEG: eje frente al lado largo en la cesión")
AVISO_TRAVERS_DEG = _u("AVISO_TRAVERS_DEG", (TRAVERS_MIN_DEG, 18.0), "°", CRITERIO,
    "TRAVERS_MIN_DEG: grupa dentro en el travers")
AVISO_PASO_ATRAS_M_POR_PASO = _u("AVISO_PASO_ATRAS_M_POR_PASO", 0.10, "m", CRITERIO,
    f"{CRITERIO_ROCA}: «faltan pasos» con 2 pasos de menos (PASO_ATRAS_ESCALA: con 1 no se descuenta; en vivo la cuenta "
    "falla en ±1), o con 1 de menos si el retroceso es menor que pasos pedidos × 10 cm (un paso atrás mide 20-40 cm; el ideal sintético de 4 pasos retrocede 0,58 m en la ventana y el demo de 2, 0,16 m)")
AVISO_TRANSICION_TARDE_M = _u("AVISO_TRANSICION_TARDE_M", (TRANSICION_TOL_M, 0.0), "m", CRITERIO,
    "TRANSICION_TOL_M (2 m), medido sobre lo recorrido desde la letra menos velocidad × 1,5 s (lo que tarda el Coach "
    "en reconocer el aire nuevo)")
AVISO_ESQUINA_M = _u("AVISO_ESQUINA_M", 1.5, "m", CRITERIO,
    f"{CRITERIO_ROCA}: más lejos del rincón que la ruta ideal de la hoja; {manual_fei('p. 15 y p. 28')}")
AVISO_ANTICIPO_M = _u("AVISO_ANTICIPO_M", (6.0, 9.0), "m", CRITERIO,
    "ESPEC_AMATEUR §3.1: 'Prepara: en K, trote' a 6-9 m de la letra (~2 s al trote)")
