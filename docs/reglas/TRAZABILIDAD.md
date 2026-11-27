# Trazabilidad de las reglas de ROCA

Una fila por regla y por umbral. Cada una lleva su **fuente** (documento y página o artículo), el **código** que la
aplica (fichero:función), el **test** que la comprueba y su **estado**:

- `verificado`: sale tal cual del documento citado.
- `criterio ROCA`: el documento da el criterio en palabras, pero no un número. El número es de ROCA y hay que
  calibrarlo con jueces.
- `pendiente de juez`: la lectura del documento es dudosa (tabla desordenada en el texto extraído, contradicción entre
  artículo y hoja, dato que falta). Hay que mirar el PDF.

Fuentes, con el texto en `docs/documentacionDOMA/txt/`. Las páginas son las del PDF, que coinciden con las marcas
`===== PÁGINA n =====` del texto y con el número impreso al pie.

- **RET**: `12-Reglamento-Equitacion-Trabajo-2026-def` (Reglamento ET 2026, RFHE).
- **FEI**: `fei_manual_jueces_doma_2025` (Manual de jueces FEI 2025). En Equitación de Trabajo es **criterio de
  juicio**, no norma.

Código: `roca/reglas/` (categorías, hojas, penalizaciones, umbrales), `roca/offline/scoring.py`,
`roca/offline/analysis.py`, `roca/offline/segmentation.py`, `roca/metrics/events.py`, `roca/metrics/lateral.py`,
`roca/metrics/audio.py`. Tests: `tests/test_reglas.py`, `tests/test_reglas_verificacion.py` (arreglos V2, V4, V6 y V7 de
`docs/fabrica/VERIFICACION.md` §5), `tests/test_lateral.py` y los antiguos de `tests/`.

## 1. Correcciones R1-R7 (ESPEC_AMATEUR §2.2)

| # | Regla | Fuente | Código | Test | Estado |
|---|---|---|---|---|---|
| R1 | Iniciados, intermedia y alevines van a dos manos; solo domados va a una mano (izquierda). A una mano descalifica poner la derecha por delante de la izquierda, o usarla más de 3 s al acortar las riendas. A dos manos, nunca. | RET Art. 17, 1.2-1.4, pág. 19; Art. 17, 6, pág. 20; Art. 19, pág. 23 | `events.py:detect_two_hands` (`una_mano`), `analysis.py:analyze`, `scoring.py:_descalificaciones` | `test_reglas.py::test_R1_dos_manos_nunca_descalifica`, `::test_R1_una_mano_descalifica_mas_de_3s_o_delante` | verificado |
| R2 | Error de recorrido en doma: -5 el 1.º y el 2.º; el 3.º descalifica. Se detectan tres: círculo a la mano contraria, figura no realizada (giro < 270°) y figura en otro sitio (centro a > 4 m); en iniciados, además, vueltas que faltan en los círculos decrecientes. Solo restan y cuentan para el 3.º los de **evidencia sólida** (ver la fila siguiente). | RET Art. 19, pág. 24-25; "Error de recorrido", pág. 29 | `scoring.py:score_movement` (`errores_recorrido`), `penalizaciones.py:contar` | `test_reglas.py::test_R2_error_de_recorrido_penaliza_y_el_tercero_descalifica` (círculos 3, 8 y 11 al revés), `::test_contar_penalizaciones` | verificado (la regla); criterio ROCA (los umbrales de "figura saltada" y "otro sitio") |
| R2-V7 | Evidencia sólida ("mejor callar que equivocarse"): un error de recorrido solo resta -5 si el tronco del caballo está triangulado en ≥ 80 % de los fotogramas del ejercicio, ningún hueco dura más de 1 s y la medida pasa el umbral con margen claro (giro ≤ 180°; centro a > 6 m; al revés al menos 180° desde la letra; en los decrecientes, ≥ 90° menos de lo pedido). Si no, va a "revisar" sin restar ni contar para el 3.º: la descalificación automática exige tres errores sólidos. Un análisis sin `evidencia_3d` (guardado antes) nunca resta. Cada ejercicio cuenta como mucho un error (al revés y en otro sitio a la vez es una sola figura mal hecha). | VERIFICACION V7 (decisión del orquestador); RET Art. 19, pág. 24-25 | `analysis.py:_evidencia_3d`, `scoring.py:_err_recorrido`, `scoring.py:score`; `geometry.py:circle_metrics` (`turned_deg`, `turned_fit_deg`) | `test_reglas_verificacion.py::test_V7_*` (sólida: resta y el 3.º descalifica; cobertura 60 %, hueco de 2 s, tres dudosos, figura ambigua; margen de cada medida; análisis antiguo) | criterio ROCA; pendiente de juez (uno por ejercicio) |
| R3 | Caricia por delante de las riendas: -5 la 1.ª y la 2.ª; la 3.ª descalifica. | RET Art. 19, pág. 24-25; pág. 29 | `penalizaciones.py:contar`, `scoring.py:score` | `test_reglas.py::test_R3_tercera_caricia_descalifica` | verificado |
| R4 | Caída del jinete o del caballo: **descalificación** ("desde que el caballo toque el suelo con una parte de su cuerpo que no sean los cascos"). "Eliminación" queda para maltrato, comportamiento inapropiado y segunda descalificación por cojera, que ROCA no detecta (`eliminated` siempre False). | RET Art. 19, pág. 24-25; "Caída de jinete o caballo", pág. 29 | `events.py:detect_fall`, `events.py:detect_horse_fall`, `scoring.py:_descalificaciones` (`FALL_RULE`) | `test_multiview.py::test_fall_disqualifies_with_explanation` (antes pedía "eliminación"), `test_reglas.py::test_R4_caida_del_caballo_descalifica` | verificado |
| R5 | Nota máx. 5 por un error grave (romper el aire, galope a mano contraria, perder el trocado): **criterio de juicio FEI**, citado así en la evidencia. | FEI p. 25 ("firewall") | `scoring.py:FIREWALL_RULE`, `score_movement` | `test_reglas.py::test_R5_firewall_citado_como_criterio_fei` | verificado |
| R6 | Descalifican, medidos en 3D: los 4 cascos fuera de la pista, resistencia de más de 15 s, más de 1 minuto en empezar tras la campana (o empezar antes). Con poca confianza van a "revisar". | RET Art. 19, pág. 23; cap. III, 1, pág. 26 | `events.py:detect_out_of_arena`, `detect_resistance`, `start_delay`; `scoring.py:_descalificaciones` | `test_reglas.py::test_R6_cuatro_cascos_fuera_de_la_pista`, `::test_R6_resistencia_mas_de_15s`, `::test_R6_inicio_tras_la_campana` | verificado (la regla); criterio ROCA (márgenes de medida); la hora de la campana es un dato externo |
| R7 | Arrear con la voz o chasquidos: -2 cada vez. Detector **experimental** de chasquidos en el audio de la grabación. Los chasquidos van a "revisar" y no restan hasta validarlo. La voz no se detecta. | RET Art. 19, pág. 25 | `audio.py:detect_clicks`, `analysis.py:analyze` (`audio`), `scoring.py:score` | `test_reglas.py::test_R7_detector_de_chasquidos_sintetico`, `::test_R7_chasquidos_van_a_revisar_sin_restar` | criterio ROCA (experimental) |

## 2. Categorías (RET Art. 17, pág. 18-21)

| Regla | Fuente | Código | Test | Estado |
|---|---|---|---|---|
| Seniors: jinetes de 18 años o más. | RET cap. II, 1.1, pág. 17 | `categorias.py:CATEGORIAS` | `test_reglas.py::test_categorias_y_riendas` | verificado |
| Senior iniciados: a dos manos con 4 riendas; cambios de pie simples o en el aire, siempre iguales. | RET Art. 17, 1.2, pág. 19 | `categorias.py` (`senior_iniciados`) | `::test_categorias_y_riendas` | verificado |
| Senior intermedia: únicamente a dos manos y 4 riendas; hacerlo de otra manera descalifica. ROCA lo marca "revisar": la cámara ve las manos, no las riendas. | RET Art. 17, 1.3, pág. 19 (la hoja, pág. 68, dice "eliminación") | `events.py:detect_one_hand`, `scoring.py:_descalificaciones` | (sin ruta de intermedia: sin test de punta a punta) | pendiente de juez (descalificación o eliminación) |
| Senior domados: dos riendas a una mano. La mano izquierda sale del Art. 19 y de jóvenes jinetes. | RET Art. 17, 1.4, pág. 19; Art. 19, pág. 23; Art. 17, 2, pág. 19 | `categorias.py` (`senior_domados`) | `::test_categorias_y_riendas` | verificado (una mano); pendiente de juez (que sea la izquierda está implícito) |
| Alevines e infantiles: las mismas normas que senior iniciados, a dos manos. | RET Art. 17, 5 y 6, pág. 20 | `categorias.py` | `::test_categorias_y_riendas` | verificado |
| Jóvenes jinetes: a una mano (izquierda) o a dos, sin cambiar durante la prueba. | RET Art. 17, 2, pág. 19 | `categorias.py` (`a_elegir_sin_cambiar`) | — | verificado (sin hoja digitalizada) |
| Juveniles: el Art. 17, 3 permite 2 o 4 riendas; la pág. 20 dice "las mismas normas que seniors iniciados"; la hoja (pág. 56), "ambas manos". | RET Art. 17, 3, pág. 19-20; pág. 56 | `categorias.py` (`juveniles`, `dos_manos`) | — | pendiente de juez (contradictorio) |
| Categoría por defecto: senior iniciados (jinetes amateurs adultos). Sin categoría, `analyze` usa senior iniciados (`CATEGORIA_POR_DEFECTO`), igual que `session.py` y `run_live`. `CATEGORIA_COMPAT` (alevines) solo se usa de forma explícita: para analizar el sintético antiguo de alevines (tests, `pipeline.run_poc`) y en `score` con un análisis guardado antes de la ola 4, sin la clave `hoja`. | decisión del usuario, 27-11-2026 (ESPEC_AMATEUR) | `categorias.py:CATEGORIA_POR_DEFECTO`, `CATEGORIA_COMPAT`; `analysis.py:analyze` | `::test_categorias_y_riendas`, `test_reglas_verificacion.py::test_V6_analyze_sin_categoria_usa_iniciados` | criterio ROCA |
| Categorías sin hoja digitalizada (infantiles, juveniles, jóvenes jinetes, potros de 4 años): no se puntúan; `analyze` lanza el error «Ejercicio…» y la sesión se analiza como libre. | RET Anexo II (hojas no digitalizadas todavía) | `categorias.py:tiene_hoja` (exportada en `roca.reglas`), `analysis.py:tiene_hoja`, `analyze` | `test_reglas_verificacion.py::test_V2_tiene_hoja` | criterio ROCA |

## 3. Hojas del Anexo II

| Regla | Fuente | Código | Test | Estado |
|---|---|---|---|---|
| Escala 0-10 con medios puntos. | RET Anexo I, pág. 50; "Clasificación", pág. 28 | `scoring.py:_round_half` | `test_pipeline.py::test_ideal_ride_has_no_deductions` | verificado |
| Sintético de alevines a dos manos (`IDEAL_PROFILE["dos_manos"]`, y el `DEMO_PROFILE` que lo hereda): las dos manos sobre la cruz, a ~17 cm (antes la derecha iba en la cadera, a 0,41 m y 13 cm más baja: a una mano). El temblor de la derecha sale de un generador propio: el caballo, la verdad (`gt`) y el resto del jinete no cambian, solo manos y codos. **La nota antigua no cambia**: ideal 189,0 (90 %) y demo 161,5 (76,9 %), las 13 notas de ejercicio y las 4 de conjunto iguales; tampoco las de iniciados (324,0 y 282,5). El Coach de alevines con las riendas por defecto pasa de 14 avisos falsos de manos en el ideal (`manos_juntas` 7, `manos_nivel` 7) a 0. | RET Art. 17, 6, pág. 20 (alevines con las normas de iniciados); Art. 17, 1.2, pág. 19 (a dos manos) | `hojas/alevines.py:IDEAL_PROFILE`, `synth.py:simulate_ride` | `test_reglas_verificacion.py::test_V4_sintetico_de_alevines_a_dos_manos`, `::test_V4_coach_sin_avisos_de_manos_en_el_ideal_de_alevines` | verificado |
| Alevines: 13 ejercicios con coef. 1; A-D con coef. 2; E (presentación) con coef. 1; máx. 220; 4'30". La E no se mide: va a "no evaluable" y queda fuera del máximo evaluado (210). | RET Anexo II, pág. 51-52 | `hojas/alevines.py` | `test_reglas.py::test_hojas_maximos_y_coeficientes` | verificado |
| Senior iniciados: 19 ejercicios; coef. 2 en 4, 5, 9, 10, 11, 12, 14, 15 y 17; A-D con coef. 2; E con coef. 1; máx. 370; 7'30". En el texto extraído la columna "C." sale desordenada: los coeficientes se comprueban con el total impreso (28 x 10 + 80 + 10 = 370). | RET Anexo II, pág. 64-65 | `hojas/senior_iniciados.py` | `::test_hojas_maximos_y_coeficientes` | verificado con el total; pendiente de juez mirar la pág. 64 del PDF |
| Iniciados: "deben usar ambas manos para sostener las riendas". | RET hoja de iniciados, pág. 65 | `categorias.py`, `analysis.py` (`riendas`) | `::test_iniciados_ideal_sin_deducciones` | verificado |
| Iniciados: cambios de pie simples o en el aire, todos iguales; los distintos del primero, nota 2. | RET hoja de iniciados, pág. 65 | `scoring.py:_cambios_iguales` | `::test_iniciados_demo_detecta_los_errores_de_los_controles_nuevos` | verificado |
| Iniciados, ej. 9 y 11: tres círculos con 2 m menos de radio cada uno. La hoja no da el primero: ROCA usa 20 m de diámetro (16 y 12 después). El ej. 11 dice "2 metros en cada vuelta", sin "de radio": se lee igual que el 9. | RET pág. 64 | `hojas/senior_iniciados.py:RADIOS_DECRECIENTES` | `test_lateral.py::test_circulos_decrecientes` | pendiente de juez |
| Iniciados, ej. 14 y 17: "hasta la línea de 3/4" y semicírculo de 5 m en travers. ROCA lo lee como la línea a 5 m de la pared por la que se va, con un semicírculo de 5 m de diámetro que vuelve a la pista en K o H. | RET pág. 65 | `hojas/senior_iniciados.py` (`Y_CUARTO`, `R_TRAVERS`) | `test_lateral.py::test_travers_angulo` | pendiente de juez |
| Iniciados, ej. 1: entrada a galope "de trabajo" sin mano: se aceptan las dos. Ej. 1 y 19: la hoja no da los segundos de inmovilidad (alevines pide 4"): no se exige un mínimo. | RET pág. 64-65 | `hojas/senior_iniciados.py` (`gaits`, `min_s=0`) | `::test_iniciados_ideal_sin_deducciones` | pendiente de juez |
| Intermedia y domados: los mismos 22 ejercicios con coef. 1, A-E con coef. 1, máx. 270, 8'00". No hay letras (el jinete diseña la reprise; nota E "música y diseño en reprise"): no hay ruta ni puntos de paso, y se analizan como sesión libre. | RET Anexo II, pág. 66-68 y 69-71 | `hojas/_diseno_libre.py`, `senior_intermedia.py`, `senior_domados.py`; `analysis.py:analyze` (error "Ejercicio ...") | `::test_hojas_maximos_y_coeficientes`, `::test_diseno_libre_va_a_sesion_libre` | verificado |
| Domados: la única hoja del reglamento está en el "Apartado B, concursos internacionales". | RET pág. 69 | `hojas/senior_domados.py` | — | pendiente de juez (¿hay hoja nacional?) |
| Las hojas imprimen "Tercer error ELIMINACIÓN"; el artículo dice descalificación. Se aplica el artículo. | RET pág. 52, 63, 65, 68, 71 frente a Art. 19, pág. 24, y pág. 29 | `penalizaciones.py` | `::test_R2_...` | pendiente de juez (confirmar que manda el artículo) |
| Límite de tiempo de la hoja: si la prueba dura más, va a "revisar". El reglamento no dice la consecuencia en la doma. | RET hojas (4'30", 7'30", 8'00") | `scoring.py:score` | `::test_iniciados_segmenta_y_cabe_en_el_tiempo` | pendiente de juez |
| Ruta y puntos de paso de iniciados para segmentar (una vía puede llevar su propia tolerancia) y ruta en el generador sintético. | RET pág. 64-65 (letras) | `hojas/senior_iniciados.py:build_route`, `BOUNDARIES`; `segmentation.py:segment`; `synth.py:simulate_ride(hoja=...)` | `::test_iniciados_segmenta_y_cabe_en_el_tiempo` | criterio ROCA (trazado entre letras) |

## 4. Penalizaciones, descalificaciones y eliminaciones (RET Art. 19, pág. 23-25)

| Regla | Fuente | Detección | Código | Estado |
|---|---|---|---|---|
| Error de recorrido -5, -5; el 3.º descalifica | Art. 19, pág. 24-25; pág. 29 | 3D | `penalizaciones.py:SANCIONES["error_recorrido"]` | verificado |
| Caricia por delante de las riendas -5, -5; la 3.ª descalifica | Art. 19, pág. 24-25; pág. 29 | 3D | `SANCIONES["caricia"]`, `events.py:detect_caress` | verificado |
| Voz o chasquidos -2 cada vez | Art. 19, pág. 25 | audio (experimental) | `SANCIONES["voz"]`, `audio.py:detect_clicks` | verificado (la regla) |
| Caída de jinete o caballo: descalificación | Art. 19, pág. 24; pág. 29 | 3D | `SANCIONES["caida"]` | verificado |
| A una mano, mano derecha: descalificación | Art. 19, pág. 23 | 3D | `SANCIONES["mano_derecha"]` | verificado |
| Intermedia a una mano: descalificación | Art. 17, 1.3, pág. 19 | 3D, "revisar" | `SANCIONES["una_mano"]` | pendiente de juez |
| 4 cascos fuera de la pista | Art. 19, pág. 23 | 3D | `SANCIONES["fuera_pista"]` | verificado |
| Resistencia > 15 s | Art. 19, pág. 23 | 3D | `SANCIONES["resistencia"]` | verificado (la regla); criterio ROCA ("no avanza") |
| > 1 min en empezar tras la campana, o empezar antes | Art. 19, pág. 23; cap. III, 1, pág. 26 | dato externo (`t_campana_s`) | `SANCIONES["inicio_tarde"]` | verificado |
| Entrar sin autorización, heridas o cojera, exceso de ayudas: descalificación | Art. 19, pág. 23 | no | `SANCIONES`, "no evaluable" | verificado (no medible) |
| Maltrato, comportamiento inapropiado: eliminación | Art. 19, pág. 25 | no | `SANCIONES`, "no evaluable" | verificado (no medible) |

## 5. Controles medibles nuevos (ESPEC_AMATEUR §2.4)

Precisión medida en sintético: hoja de iniciados, 10 semillas x (ideal + demo), con ruido gaussiano de 2 y 4 cm por
punto. Script de medida: ver el informe de `roca-reglas` (ola 4).

| Control | Medida | Fuente para el juicio | Código | Test | Estado |
|---|---|---|---|---|---|
| Cesión a la pierna | Eje frente al lado largo (debe ser casi paralelo), lado del desplazamiento, desplazamiento frente a la figura y flexión de la nuca hacia la pierna que cede | Hoja de iniciados, ej. 4, pág. 64; FEI p. 17 | `lateral.py:cesion`; `scoring.py` (cat. "lateral") | `test_lateral.py::test_cesion_eje_y_lado` | criterio ROCA (umbrales) |
| Travers | Ángulo del eje frente al avance con la grupa dentro; incurvación hacia donde avanza | Hoja de iniciados, ej. 14 y 17, pág. 65; FEI p. 18 (~35°) | `lateral.py:travers` | `test_lateral.py::test_travers_angulo` | verificado (35°); criterio ROCA (tolerancias) |
| Paso atrás | Pasos (cada anterior que retrocede), distancia, desvío lateral, giro del eje y CV de los intervalos | Hoja de iniciados, ej. 6, pág. 64 (4 pasos); FEI p. 14 | `lateral.py:paso_atras` | `test_lateral.py::test_paso_atras_cuenta_los_pasos`, `::test_paso_atras_sin_retroceso_es_none` | criterio ROCA (±1 paso de precisión) |
| Galope a la mano correcta y trocado | Mano del galope (secuencia de apoyos) frente a la mano de la pista. El trocado pedido no es un error. | Hoja de iniciados, ej. 12, 13, 15 y 16, pág. 64-65; FEI p. 9 | `lateral.py:galope_trocado`, `mano_pista`; `gaits` de la hoja | `test_lateral.py::test_galope_trocado`, `test_reglas.py::test_iniciados_trocado_pedido_no_es_error` | verificado |
| Cambio de pie | Cambio de mano del galope en la zona; tipo simple (trote o paso entre medias) o en el aire; no realizado: nota máx. 4,5 | Hoja de iniciados, ej. 10, 12 y 15; RET Art. 17, 1.2; FEI p. 15, 30 y 32 | `lateral.py:cambios_pie`; `analysis.py:_cambio_check` | `test_lateral.py::test_cambios_de_pie_tipo_y_sitio` | criterio ROCA (zona y duración) |
| Círculos decrecientes | Tres vueltas cortadas por el giro del rumbo, diámetro de cada una y decremento del radio | Hoja de iniciados, ej. 9 y 11, pág. 64 | `lateral.py:circulos_decrecientes` | `test_lateral.py::test_circulos_decrecientes` | verificado (2 m); pendiente de juez (primer círculo) |
| Incurvación | Flexión lateral cabeza-cuello frente al sentido del giro: dentro, recta o contra | FEI p. 15 | `lateral.py:incurvacion` | `test_lateral.py::test_incurvacion_en_circulo`, `::test_incurvacion_contraria` | criterio ROCA (todavía no puntúa: dato para el Coach y el informe) |
| Regularidad y tempo | CV robusto de la duración del tranco y frecuencia frente a la referencia del propio caballo | Hoja, nota de conjunto A; FEI p. 25 (ritmo) | `lateral.py:tempo`; `analysis.py` (`regularity`) | `test_lateral.py::test_tempo_frente_a_referencia` | criterio ROCA |

## 6. Umbrales (`roca/reglas/umbrales.py`)

La tabla sale del registro `UMBRALES`. `tests/test_reglas.py::test_umbrales_trazables` falla si un umbral del
registro no aparece aquí. Las escalas "≤a→p" dan p puntos hasta a; "más→p", por encima del último tramo.

| Umbral | Valor | Unidad | Estado | Fuente o justificación | Código |
|---|---|---|---|---|---|
| `NOTA_MAX` | 10 | nota | verificado | Reglamento ET 2026 (RFHE), Anexo I, pág. 50; 'Clasificación', pág. 28: 0-10 con medios puntos | `scoring.py:_round_half` |
| `PASO_NOTA` | 0.5 | nota | verificado | Reglamento ET 2026 (RFHE), Anexo I, pág. 50: 'será admisible la utilización de medios puntos' | `scoring.py:_round_half` |
| `BASE` | 9 | nota | criterio ROCA | criterio de entrenamiento ROCA: sin defectos medibles se parte de 9 ('muy bien', Anexo I) porque la cámara no acredita la expresión que justifica un 10 | `scoring.py:score_movement` |
| `FIREWALL` | 5 | nota | verificado | Manual de jueces FEI 2025, p. 25: un error grave limita la nota a 5 como máximo ('firewall'). En ET es criterio de juicio FEI, no artículo del reglamento | `scoring.py:score_movement` |
| `CAP_CAMBIO_NO_REALIZADO` | 4.5 | nota | verificado | Manual de jueces FEI 2025, p. 30 y 32: cambio de pie no realizado o perdido, 'below 5' | `scoring.py:score_movement` |
| `NOTA_CAMBIO_DISTINTO` | 2 | nota | verificado | Reglamento ET 2026 (RFHE), hoja de iniciados, pág. 65: los cambios hechos de forma distinta al primero tendrán nota 2 | `scoring.py:_cambios_iguales` |
| `PEN_ERROR_RECORRIDO` | 5 | puntos | verificado | Reglamento ET 2026 (RFHE), Art. 19, pág. 25 y 'Error de recorrido', pág. 29: -5 el 1.º y el 2.º | `penalizaciones.py:SANCIONES` |
| `ERRORES_RECORRIDO_DESCALIFICA` | 3 | n.º | verificado | Reglamento ET 2026 (RFHE), Art. 19, pág. 24: el tercer error de recorrido descalifica | `penalizaciones.py:SANCIONES` |
| `PEN_CARICIA` | 5 | puntos | verificado | Reglamento ET 2026 (RFHE), Art. 19, pág. 24-25: -5 la 1.ª y la 2.ª | `penalizaciones.py:SANCIONES` |
| `CARICIAS_DESCALIFICA` | 3 | n.º | verificado | Reglamento ET 2026 (RFHE), Art. 19, pág. 24 y pág. 29: la tercera caricia descalifica | `penalizaciones.py:SANCIONES` |
| `PEN_VOZ` | 2 | puntos | verificado | Reglamento ET 2026 (RFHE), Art. 19, pág. 25: arrear con la voz o chasquidos, -2 cada vez | `scoring.py:score` |
| `MANO_DERECHA_MAX_S` | 3 | s | verificado | Reglamento ET 2026 (RFHE), Art. 19, pág. 23: la mano derecha más de 3 s al acortar las riendas descalifica (solo a una mano) | `events.py:detect_two_hands`, `scoring.py:_descalificaciones` |
| `RESISTENCIA_MAX_S` | 15 | s | verificado | Reglamento ET 2026 (RFHE), Art. 19, pág. 23: resistirse más de 15 s a avanzar o al paso atrás descalifica | `events.py:detect_resistance`, `scoring.py:_descalificaciones` |
| `INICIO_MAX_S` | 60 | s | verificado | Reglamento ET 2026 (RFHE), Art. 19, pág. 23 y cap. III, 1, pág. 26: más de 1 minuto en empezar tras la campana | `events.py:start_delay` |
| `CARICIA_DIST_M` | 0.16 | m | criterio ROCA | criterio de entrenamiento ROCA: mano a menos de 16 cm del cuello (cruz-nuca) y por delante de la otra mano; cubre el ancho de la mano más el error 3D (~3 cm) | `events.py:detect_caress` |
| `CARICIA_MIN_S` | 0.4 | s | criterio ROCA | criterio de entrenamiento ROCA: una caricia dura más que un ajuste de riendas | `events.py:detect_caress` |
| `MANOS_JUNTAS_M` | 0.1 | m | criterio ROCA | criterio de entrenamiento ROCA: la derecha 'en las riendas' si está a menos de 10 cm de la izquierda | `events.py:detect_two_hands`, `scoring.py:_descalificaciones` |
| `MANO_DERECHA_DELANTE_M` | 0.03 | m | criterio ROCA | criterio de entrenamiento ROCA: 'por delante' = más de 3 cm hacia la nuca (error 3D de la mano ~1-2 cm) | `events.py:detect_two_hands` |
| `MANO_DERECHA_DELANTE_MIN_S` | 0.5 | s | criterio ROCA | criterio de entrenamiento ROCA: el Art. 19 no da duración; 0,5 s filtra el ruido de un fotograma | `events.py:detect_two_hands` |
| `CAIDA_DROP_M` | 0.35 | m | criterio ROCA | criterio de entrenamiento ROCA: montado = caderas a menos de 35 cm bajo la cruz | `events.py:detect_fall`, `scoring.py:_descalificaciones` |
| `CAIDA_HORIZ_M` | 1 | m | criterio ROCA | criterio de entrenamiento ROCA: montado = caderas a menos de 1 m del dorso | `events.py:detect_fall`, `scoring.py:_descalificaciones` |
| `CAIDA_MIN_S` | 1 | s | criterio ROCA | criterio de entrenamiento ROCA: fuera del caballo 1 s seguido | `events.py:detect_fall` |
| `CAIDA_CABALLO_TRONCO_M` | 0.8 | m | criterio ROCA | criterio de entrenamiento ROCA: tronco (cruz, dorso, grupa) a menos de 0,8 m del suelo (de pie ~1,5 m): el caballo está en el suelo | `events.py:detect_horse_fall`, `scoring.py:_descalificaciones` |
| `CAIDA_CABALLO_RODILLA_M` | 0.12 | m | criterio ROCA | criterio de entrenamiento ROCA: rodilla o corvejón a menos de 12 cm del suelo (de pie ~0,45 m): toca el suelo con algo que no es el casco (Art. 19, pág. 24) | `events.py:detect_horse_fall` |
| `FUERA_PISTA_MARGEN_M` | 0.15 | m | criterio ROCA | criterio de entrenamiento ROCA: los 4 cascos más de 15 cm fuera del cercado (3 veces el error 3D del casco) es descalificación segura; entre 0 y 15 cm, revisar | `events.py:detect_out_of_arena`, `scoring.py:_descalificaciones` |
| `FUERA_PISTA_MIN_S` | 0.2 | s | criterio ROCA | criterio de entrenamiento ROCA: 0,2 s seguidos, no un fotograma | `events.py:detect_out_of_arena` |
| `RESISTENCIA_AVANCE_M` | 1.5 | m | criterio ROCA | criterio de entrenamiento ROCA: 'no avanza' = no se aleja más de 1,5 m en 15 s; las paradas de la hoja duran mucho menos | `events.py:detect_resistance`, `scoring.py:_descalificaciones` |
| `VISIBLE_MIN_FRAC` | 0.8 | fracción | criterio ROCA | criterio de entrenamiento ROCA: con menos del 80 % de fotogramas reconstruidos la descalificación pasa a 'revisar' | `events.py:detect_resistance` |
| `RECORRIDO_CENTRO_OTRA_LETRA_M` | 4 | m | criterio ROCA | criterio de entrenamiento ROCA: figura en otra letra si el centro del círculo está a más de 4 m del teórico (entre letras hay 14 m; un círculo descentrado normal se queda en 1-2 m) | `scoring.py:score_movement` |
| `RECORRIDO_GIRO_MIN_DEG` | 270 | ° | criterio ROCA | criterio de entrenamiento ROCA: figura saltada si en el ejercicio no se gira ni 270° en torno al centro | `scoring.py:score_movement` |
| `RECORRIDO_COBERTURA_MIN` | 0.8 | fracción | criterio ROCA | decisión del orquestador (VERIFICACION V7): tronco del caballo (cruz, mitad del dorso o grupa) triangulado en ≥ 80 % de los fotogramas del ejercicio para restar un error de recorrido. En la grabación real del 12-11 la triangulación media fue del 18 %: allí todo error de recorrido iría a "revisar" | `analysis.py:_evidencia_3d`, `scoring.py:_err_recorrido` |
| `RECORRIDO_HUECO_MAX_S` | 1 | s | criterio ROCA | criterio de entrenamiento ROCA: trayectoria completa si ningún hueco sin caballo dura más de 1 s; en los huecos la trayectoria se rellena con una recta (`kinematics._nanfill`): al trote son ~3 m, un cuarto de un círculo de 10 m | `analysis.py:_evidencia_3d`, `scoring.py:_err_recorrido` |
| `RECORRIDO_GIRO_MARGEN_DEG` | 90 | ° | criterio ROCA | criterio de entrenamiento ROCA: margen claro bajo `RECORRIDO_GIRO_MIN_DEG` (giro ≤ 180°) y en las vueltas de los círculos decrecientes (≥ 90° menos de lo pedido) | `scoring.py:score_movement` |
| `RECORRIDO_CONTRARIA_MIN_DEG` | 180 | ° | criterio ROCA | criterio de entrenamiento ROCA: al revés con margen claro si gira al menos media vuelta en sentido contrario desde la letra (alrededor del centro teórico o del ajustado) | `scoring.py:score_movement` |
| `RECORRIDO_CENTRO_MARGEN_M` | 2 | m | criterio ROCA | criterio de entrenamiento ROCA: margen claro sobre `RECORRIDO_CENTRO_OTRA_LETRA_M` (centro a > 6 m); el error de posición del 3D real llega a 1-2 m (`horse_xy` hasta 1,2 m fuera de la pista, VERIFICACION §6) | `scoring.py:score_movement` |
| `FALTA_ELEMENTO` | 2 | puntos | criterio ROCA | criterio de entrenamiento ROCA: elemento no detectado (sin pruebas de error de recorrido): 'insuficiente' | `scoring.py:score_movement` |
| `CIRCULO_TOL_PCT` | 5 | % | criterio ROCA | criterio de entrenamiento ROCA: directriz 'trazado y geometría' (hoja de alevines, pág. 51); ±5 % = ±0,5 m en 10 m | `scoring.py:score_movement` |
| `CIRCULO_ESCALA` | ≤10→0.5; ≤15→1; más→1.5 | % -> puntos | criterio ROCA | criterio de entrenamiento ROCA: 0,5 por cada 5 % más de error | `scoring.py:score_movement` |
| `CIRCULO_CENTRO_TOL_M` | 0.75 | m | criterio ROCA | criterio de entrenamiento ROCA: centro a más de 0,75 m del teórico | `scoring.py:score_movement` |
| `CIRCULO_CENTRO_ESCALA` | ≤1.5→0.5; más→1 | m -> puntos | criterio ROCA | criterio de entrenamiento ROCA | `scoring.py:score_movement` |
| `CIRCULO_RMS_TOL_M` | 0.25 | m | criterio ROCA | criterio de entrenamiento ROCA: redondez, RMS radial 0,25 m | `scoring.py:score_movement` |
| `CIRCULO_RMS_ESCALA` | ≤0.5→0.5; más→1 | m -> puntos | criterio ROCA | criterio de entrenamiento ROCA | `scoring.py:score_movement` |
| `LINEA_RMS_TOL_M` | 0.25 | m | criterio ROCA | criterio de entrenamiento ROCA: directriz 'rectitud'; RMS lateral 0,25 m | `scoring.py:score_movement` |
| `LINEA_ESCALA` | ≤0.5→0.5; más→1 | m -> puntos | criterio ROCA | criterio de entrenamiento ROCA | `scoring.py:score_movement` |
| `PARADA_DEFICIT_ESCALA` | ≤2→1; más→1.5 | s -> puntos | criterio ROCA | criterio de entrenamiento ROCA: inmovilidad de 4" (hoja de alevines, pág. 51) no cumplida | `scoring.py:score_movement` |
| `PARADA_CUADRADA_TOL_CM` | 10 | cm | criterio ROCA | criterio de entrenamiento ROCA: 'caballo cuadrado' (hoja de alevines, ej. 6); desfase entre cascos de un bípedo | `scoring.py:score_movement` |
| `PARADA_CUADRADA_ESCALA` | ≤18→0.5; más→1 | cm -> puntos | criterio ROCA | criterio de entrenamiento ROCA | `scoring.py:score_movement` |
| `PARADA_INMOVIL_CM` | 3 | cm | criterio ROCA | criterio de entrenamiento ROCA: oscilación de la cruz en la parada | `scoring.py:score_movement` |
| `PARADA_LETRA_M` | 1.5 | m | criterio ROCA | criterio de entrenamiento ROCA; Manual de jueces FEI 2025, p. 30: ~5 m de la letra es 'max 5'; ROCA descuenta desde 1,5 m | `scoring.py:score_movement` |
| `TRANSICION_TOL_M` | 2 | m | criterio ROCA | criterio de entrenamiento ROCA; Manual de jueces FEI 2025, p. 9: las transiciones 'en la letra' (los hombros a su altura) | `scoring.py:score_movement` |
| `TRANSICION_ESCALA` | ≤4→1; ≤6→1.5; más→2 | m -> puntos | criterio ROCA | criterio de entrenamiento ROCA | `scoring.py:score_movement` |
| `ZONA_ESCALA` | ≤3→1; más→2 | m -> puntos | criterio ROCA | criterio de entrenamiento ROCA: transición fuera del tramo 'entre H y E' de la hoja | `scoring.py:score_movement` |
| `ALARGAMIENTO_RATIO_LARGO` | 1.2 | x | criterio ROCA | criterio de entrenamiento ROCA: galope largo al menos x1,2 la velocidad de trabajo | `alevines.py:MOVEMENTS` |
| `ALARGAMIENTO_RATIO_MEDIO` | 1.15 | x | criterio ROCA | criterio de entrenamiento ROCA: trote y galope medio al menos x1,15 (alargan menos que el largo) | `senior_iniciados.py:MOVEMENTS` |
| `ALARGAMIENTO_ESCALA_RATIO` | 1.1 | x | criterio ROCA | criterio de entrenamiento ROCA: por debajo de x1,1 la deducción sube de 1 a 2 | `scoring.py:score_movement` |
| `HNP_DETRAS10_PCT` | 20 | % | criterio ROCA | criterio de entrenamiento ROCA; Manual de jueces FEI 2025, p. 25: problemas de contacto, cuello encogido; categorías de Kienapfel 2014 (> 10° detrás) | `scoring.py:score_movement` |
| `GAIT_FALLO_PTS` | 1 | puntos | criterio ROCA | criterio de entrenamiento ROCA: además del tope FIREWALL | `scoring.py:score_movement` |
| `REGULARIDAD_CV_PCT` | 6 | % | criterio ROCA | criterio de entrenamiento ROCA: CV robusto de la duración del tranco (directriz 'regularidad') | `scoring.py:score_movement` |
| `REGULARIDAD_ESCALA` | ≤9→0.5; más→1 | % -> puntos | criterio ROCA | criterio de entrenamiento ROCA | `scoring.py:score_movement` |
| `CESION_EJE_TOL_DEG` | 10 | ° | criterio ROCA | criterio de entrenamiento ROCA; Manual de jueces FEI 2025, p. 17: en la diagonal, el caballo 'lo más paralelo posible' al lado largo | `scoring.py:score_movement` |
| `CESION_EJE_ESCALA` | ≤20→0.5; más→1 | ° -> puntos | criterio ROCA | criterio de entrenamiento ROCA | `scoring.py:score_movement` |
| `CESION_DESPLAZ_MIN` | 0.6 | fracción | criterio ROCA | criterio de entrenamiento ROCA: desplazamiento lateral al menos el 60 % del de la figura (D-B: 9,4 m) | `scoring.py:score_movement` |
| `CESION_NUCA_TOL_DEG` | 2 | ° | criterio ROCA | criterio de entrenamiento ROCA; Manual de jueces FEI 2025, p. 17 y hoja de iniciados, ej. 4: nuca ligeramente hacia la pierna que cede; se descuenta si va más de 2° hacia el lado al que se avanza | `scoring.py:score_movement` |
| `TRAVERS_ANGULO_DEG` | 35 | ° | verificado | Manual de jueces FEI 2025, p. 18: travers, ángulo constante de ~35° | `scoring.py:score_movement` |
| `TRAVERS_MIN_DEG` | 15 | ° | criterio ROCA | criterio de entrenamiento ROCA: menos de 15° no se ve lateralización | `scoring.py:score_movement` |
| `TRAVERS_ESCALA_MIN` | ≤8→1; ≤15→0.5 | ° -> puntos | criterio ROCA | criterio de entrenamiento ROCA | `scoring.py:score_movement` |
| `TRAVERS_MAX_DEG` | 50 | ° | criterio ROCA | criterio de entrenamiento ROCA: más de 50° es exceso de lateralización | `scoring.py:score_movement` |
| `TRAVERS_GRUPA_FUERA_PTS` | 2 | puntos | criterio ROCA | criterio de entrenamiento ROCA: grupa fuera en vez de dentro, el ejercicio no se ha hecho | `scoring.py:score_movement` |
| `PASO_ATRAS_ESCALA` | ≤1→0; ≤2→0.5; más→1 | pasos de diferencia -> puntos | criterio ROCA | criterio de entrenamiento ROCA; Manual de jueces FEI 2025, p. 14: los pasos se cuentan por cada anterior que retrocede. El contador acierta ±1 paso (sintético, 2-4 cm de ruido): una diferencia de 1 no se descuenta | `scoring.py:score_movement` |
| `PASO_ATRAS_DESVIO_M` | 0.3 | m | criterio ROCA | criterio de entrenamiento ROCA; Manual de jueces FEI 2025, p. 14: desviar la grupa de la línea recta es falta grave | `scoring.py:score_movement` |
| `PASO_ATRAS_GIRO_DEG` | 10 | ° | criterio ROCA | criterio de entrenamiento ROCA: el eje gira más de 10° (torcido) | `scoring.py:score_movement` |
| `PASO_ATRAS_CV_PCT` | 30 | % | criterio ROCA | criterio de entrenamiento ROCA: pasos irregulares (CV de su duración) | `scoring.py:score_movement` |
| `CAMBIO_ZONA_TOL_M` | 3 | m | criterio ROCA | criterio de entrenamiento ROCA: cambio 'en B' a más de 3 m de la letra (el tranco de galope mide ~3 m) | `scoring.py:score_movement` |
| `CAMBIO_SIMPLE_MAX_S` | 5 | s | criterio ROCA | criterio de entrenamiento ROCA; Manual de jueces FEI 2025, p. 15: el cambio simple tiene 3-5 pasos de paso (~2,5-4 s con las transiciones); más de 5 s sin galope no es un cambio | `lateral.py:cambios_pie` |
| `DECRECIENTES_PASO_M` | 2 | m | verificado | Reglamento ET 2026 (RFHE), hoja de iniciados, ej. 9 y 11, pág. 64: 2 m menos de radio en cada vuelta | `scoring.py:score_movement` |
| `DECRECIENTES_TOL_M` | 0.5 | m | criterio ROCA | criterio de entrenamiento ROCA: el radio baja 2 ± 0,5 m | `scoring.py:score_movement` |
| `DECRECIENTES_ESCALA` | ≤1→0.5; más→1 | m -> puntos | criterio ROCA | criterio de entrenamiento ROCA | `scoring.py:score_movement` |
| `INCURVACION_TOL_DEG` | 2 | ° | criterio ROCA | criterio de entrenamiento ROCA; Manual de jueces FEI 2025, p. 15: el caballo ajusta la incurvación a la curva; contra incurvación si la cabeza va más de 2° hacia fuera | `lateral.py:incurvacion` |
| `TEMPO_TOL_PCT` | 8 | % | criterio ROCA | criterio de entrenamiento ROCA: frecuencia del tranco ±8 % de la referencia del propio caballo (prisa / falta de actividad) | `lateral.py:tempo` |
| `CONJ_A_CV_PCT` | 4.5 | % | criterio ROCA | criterio de entrenamiento ROCA: CV medio del tranco en la prueba | `scoring.py:score_collective` |
| `CONJ_B_TROTE_MS` | 2.9 | m/s | criterio ROCA | criterio de entrenamiento ROCA: trote de trabajo con poca impulsión | `scoring.py:score_collective` |
| `CONJ_C_GALOPE_DETRAS10_PCT` | 25 | % | criterio ROCA | criterio de entrenamiento ROCA | `scoring.py:score_collective` |
| `CONJ_D_TRONCO_DEG` | 8 | ° | criterio ROCA | criterio de entrenamiento ROCA: tronco > 8° adelante en el galope | `scoring.py:score_collective` |
| `CONJ_D_TRONCO_ESCALA` | ≤12→1; más→1.5 | ° -> puntos | criterio ROCA | criterio de entrenamiento ROCA | `scoring.py:score_collective` |
| `CONJ_D_REBOTE_CM` | 0.6 | cm | criterio ROCA | criterio de entrenamiento ROCA: rebote de la pelvis sobre la base de la sesión | `scoring.py:score_collective` |
| `CONJ_D_REBOTE_ESCALA` | ≤1.2→0.5; más→1 | cm -> puntos | criterio ROCA | criterio de entrenamiento ROCA | `scoring.py:score_collective` |
| `CONJ_D_MANO_CM` | 4.5 | cm | criterio ROCA | criterio de entrenamiento ROCA: provisional, calibrar con jinetes reales | `scoring.py:score_collective` |
| `CONJ_D_PIERNA_CM` | 12 | cm | criterio ROCA | criterio de entrenamiento ROCA: talón a más de 12 cm de la vertical de la cadera (provisional) | `scoring.py:score_collective` |
| `CHASQUIDO_BANDA_HZ` | 1500, 6000 | Hz | criterio ROCA | criterio de entrenamiento ROCA: el chasquido de lengua es un impulso de banda ancha con energía de 1,5 a 6 kHz; las pisadas y el viento quedan por debajo | `audio.py:detect_clicks` |
| `CHASQUIDO_SNR_DB` | 14 | dB | criterio ROCA | criterio de entrenamiento ROCA: pico sobre el fondo móvil de 1 s | `audio.py:detect_clicks` |
| `CHASQUIDO_MAX_MS` | 25 | ms | criterio ROCA | criterio de entrenamiento ROCA: un chasquido dura menos de 25 ms | `audio.py:detect_clicks` |

## Avisos en vivo (roca-avisos)

Umbrales del Coach (`roca/live/coach.py`), en la sección "avisos" de `roca/reglas/umbrales.py`. Cada uno es (entrada,
salida): el aviso se activa al pasar la entrada y se apaga al volver tras la salida. En vivo se mira una ventana de
0,6-3 s (no la media de un ejercicio), por eso varios se apartan del umbral de nota equivalente; la fuente dice por
qué. La frase, su fuente documental y su área están en `roca/live/catalog.py` (`FUENTES`, `AREAS`). La prioridad con
hoja usa las escalas de nota de arriba (`coach.py:Coach._points`: coeficiente × deducción, con `FIREWALL`,
`CAP_CAMBIO_NO_REALIZADO`, `CIRCULO_ESCALA`, `CESION_EJE_ESCALA`, `TRAVERS_ESCALA_MIN`, `PASO_ATRAS_ESCALA`,
`TRANSICION_ESCALA`, `CONJ_D_TRONCO_ESCALA`).

| Umbral | Valor (entrada / salida) | Unidad | Estado | Fuente o justificación | Dónde se usa (aviso) | Test |
|---|---|---|---|---|---|---|
| `AVISO_TRONCO_ADELANTE_DEG` | 8 / 6 | ° | criterio ROCA | criterio de entrenamiento ROCA: igual que CONJ_D_TRONCO_DEG (nota D); Manual de jueces FEI 2025, p. 23: tronco alto | `coach.py:THRESHOLDS` → tronco_adelante | `test_coach.py::test_avisos_con_errores_reales_del_demo` |
| `AVISO_TRONCO_ATRAS_DEG` | -8 / -6 | ° | criterio ROCA | criterio de entrenamiento ROCA: simétrico del anterior (la nota no lo mira; tronco atrás es igual de incorrecto) | `coach.py:THRESHOLDS` → tronco_atras | `test_coach.py::test_detecta_tronco_atras` |
| `AVISO_CABEZA_CAIDA_DEG` | 25 / 18 | ° | criterio ROCA | criterio de entrenamiento ROCA: cabeza respecto al tronco; ideal sintético ±6° | `coach.py:THRESHOLDS` → mira_adelante | `test_coach_frases.py::test_frase_con_error_inyectado[mira_adelante]` |
| `AVISO_TALON_DEG` | 3 / 5 | ° | criterio ROCA | criterio de entrenamiento ROCA: la nota descuenta con el talón por encima de la punta (< 0°) de media; en vivo se avisa con el talón casi plano (< 3°): el ideal va a 12 ± 3°; Manual de jueces FEI 2025, p. 23: los talones, el punto más bajo | `coach.py:THRESHOLDS` → talon_abajo | `test_coach.py::test_avisos_con_errores_reales_del_demo; test_coach_real.py` |
| `AVISO_PIERNA_ADELANTE_M` | 0.12 / 0.09 | m | criterio ROCA | criterio de entrenamiento ROCA: igual que CONJ_D_PIERNA_CM | `coach.py:THRESHOLDS` → pierna_atras | `test_coach_frases.py::test_frase_con_error_inyectado[pierna_atras]` |
| `AVISO_PIERNA_ATRAS_M` | -0.12 / -0.09 | m | criterio ROCA | criterio de entrenamiento ROCA: simétrico | `coach.py:THRESHOLDS` → pierna_cincha | `test_coach_frases.py::test_frase_con_error_inyectado[pierna_cincha]` |
| `AVISO_MANO_CM` | 7 / 5.5 | cm | criterio ROCA | criterio de entrenamiento ROCA: CONJ_D_MANO_CM (4,5) es media de la sesión; una ventana de 3 s llega a 5,7 cm en el ideal por la Fusion y a 6,7 en el demo (mano a 2,7 cm de media) | `coach.py:THRESHOLDS` → manos_quietas | `test_coach.py::test_sin_avisos_falsos_en_recorrido_ideal` |
| `AVISO_ASIENTO_CM` | 1.2 / 0.8 | cm | criterio ROCA | criterio de entrenamiento ROCA: cota inferior de la amplitud del rebote al ritmo del trote; ideal 0, demo (rebote 4,5 cm) 1,4-2,5 | `coach.py:THRESHOLDS` → acompana_cadera | `test_coach_frases.py::test_frase_con_error_inyectado[acompana_cadera]` |
| `AVISO_NARIZ_DEG` | -2 / 0 | ° | criterio ROCA | criterio de entrenamiento ROCA: la nota descuenta con la media < 0°; en 0,6 s el ideal baja a 0,0°; Manual de jueces FEI 2025, p. 3 | `coach.py:THRESHOLDS` → nariz_adelante | `test_coach_amateur.py::test_prioridad_caballo_antes_que_jinete` |
| `AVISO_CIRCULO_PCT` | 10 / 7 | % | criterio ROCA | criterio de entrenamiento ROCA: segundo escalón de CIRCULO_ESCALA (10 %); el primero (5 %) no se distingue en 5 s de arco | `coach.py:THRESHOLDS` → circulo_grande, circulo_pequeno | `test_coach_hoja.py::test_circulos_decrecientes` |
| `AVISO_LINEA_M` | 0.75 / 0.5 | m | criterio ROCA | criterio de entrenamiento ROCA: desviación sostenida; la nota usa el RMS de la línea (LINEA_RMS_TOL_M) | `coach.py:THRESHOLDS` → linea_recta | `test_coach_hoja.py::test_ideal_iniciados_sin_correcciones` |
| `AVISO_ALARGAMIENTO_RATIO` | 1.15 / 1.2 | x | criterio ROCA | criterio de entrenamiento ROCA: alevines (galope largo, ALARGAMIENTO_RATIO_LARGO 1,2): se avisa por debajo de x1,15. En iniciados (trote y galope medio, ALARGAMIENTO_RATIO_MEDIO 1,15) se avisa por debajo de x1,10 | `coach.py:THRESHOLDS` → alarga_galope | `test_coach.py::test_avisos_con_errores_reales_del_demo` |
| `AVISO_VELOCIDAD_MS` | 6.5 / 6 | m/s | criterio ROCA | criterio de entrenamiento ROCA (seguridad): más rápido que cualquier galope de la prueba (galope largo ~5 m/s) | `coach.py:THRESHOLDS` → caballo_rapido | `test_coach_frases.py::test_caballo_rapido` |
| `AVISO_JINETE_FUERA` | 1 / 0.8 | x | criterio ROCA | max(caída / CAIDA_DROP_M, distancia / CAIDA_HORIZ_M): el criterio de caída de la nota | `coach.py:THRESHOLDS` → jinete_fuera | `test_coach_frases.py::test_frase_con_error_inyectado[jinete_fuera]`, `test_caida_calla_al_centro_de_la_silla` |
| `AVISO_LATERAL_DEG` | 6 / 4 | ° | criterio ROCA | criterio de entrenamiento ROCA: inclinación lateral del tronco; ideal ±2,4°; Glosario USDF, ALIGNMENT 2b | `coach.py:THRESHOLDS` → hombros_nivelados | `test_coach_amateur.py::test_frase_con_error_inyectado` |
| `AVISO_COLAPSO_DEG` | 8 / 5 | ° | criterio ROCA | criterio de entrenamiento ROCA: hombros frente a caderas; ideal ≤ 5,9°; Glosario USDF, ALIGNMENT 2b | `coach.py:THRESHOLDS` → cadera_colapsada | `test_coach_amateur.py::test_frase_con_error_inyectado` |
| `AVISO_HOMBROS_FUERA_DEG` | -10 / -6 | ° | criterio ROCA | criterio de entrenamiento ROCA: giro de los hombros hacia fuera en la curva; ideal ±4°; Glosario USDF, ALIGNMENT 2c | `coach.py:THRESHOLDS` → mira_dentro | `test_coach_amateur.py::test_frase_con_error_inyectado` |
| `AVISO_MANO_ALTA_M` | 0.45 / 0.4 | m | criterio ROCA | criterio de entrenamiento ROCA: mano sobre la cruz; ideal 0,27-0,35 m; por calibrar con jinetes reales | `coach.py:THRESHOLDS` → manos_altas | `test_coach_amateur.py::test_frase_con_error_inyectado` |
| `AVISO_MANOS_SEPARADAS_M` | 0.25 / 0.2 | m | criterio ROCA | criterio de entrenamiento ROCA: a dos manos; Manual de jueces FEI 2025, p. 23: manos juntas | `coach.py:THRESHOLDS` → manos_juntas | `test_coach_amateur.py::test_manos_a_dos_manos` |
| `AVISO_MANOS_NIVEL_M` | 0.08 / 0.05 | m | criterio ROCA | criterio de entrenamiento ROCA: a dos manos | `coach.py:THRESHOLDS` → manos_nivel | `test_coach_amateur.py::test_manos_a_dos_manos` |
| `AVISO_CODO_M` | 0.14 / 0.11 | m | criterio ROCA | criterio de entrenamiento ROCA: codo separado del costado; recalibrado con el jinete sintético a dos manos (V4): mediana 2,5 cm, máx. 7,3 cm con 3 cm de ruido en los ideales de alevines e iniciados (antes, 0,20 con la mano derecha en la cadera, que sacaba el codo 11,5 cm); a una mano solo se mira el codo izquierdo; Manual de jueces FEI 2025, p. 23. **Los 0,14 m salen solo del jinete sintético: pendiente de calibrar con jinetes reales** (en la pista del 12-11 el codo casi nunca tiene dato) | `coach.py:THRESHOLDS` → codos_pegados | `test_coach_amateur.py::test_frase_con_error_inyectado`, `test_coach_frases.py::test_codo_a_una_mano_solo_el_izquierdo` (V13) |
| `AVISO_PIERNA_QUIETA_CM` | 6 / 4.5 | cm | criterio ROCA | criterio de entrenamiento ROCA: como la mano; ideal ≤ 2,4 cm; Manual de jueces FEI 2025, p. 23: piernas quietas | `coach.py:THRESHOLDS` → pierna_quieta | `test_coach_amateur.py::test_frase_con_error_inyectado` |
| `AVISO_NUCA_M` | 0.3 / 0.36 | m | criterio ROCA | criterio de entrenamiento ROCA: nuca sobre la cruz; ideal 0,49-0,63 m; Manual de jueces FEI 2025, p. 3: la nuca, el punto más alto | `coach.py:THRESHOLDS` → nuca_arriba | `test_coach_amateur.py::test_frase_con_error_inyectado` |
| `AVISO_NARIZ_ALTA_DEG` | 25 / 20 | ° | criterio ROCA | criterio de entrenamiento ROCA: nariz por delante y arriba; ideal ≤ 9°; Glosario USDF, ABOVE THE BIT | `coach.py:THRESHOLDS` → cabeza_alta | `test_coach_amateur.py::test_frase_con_error_inyectado` |
| `AVISO_CONTRAINCURVADO_DEG` | -8 / -5 | ° | criterio ROCA | criterio de entrenamiento ROCA: cabeza hacia fuera en la curva; ideal ±2,7°; INCURVACION_TOL_DEG (2°) es para la media | `coach.py:THRESHOLDS` → incurva_dentro | `test_coach_amateur.py::test_frase_con_error_inyectado` |
| `AVISO_GRUPA_DEG` | 6 / 4 | ° | criterio ROCA | criterio de entrenamiento ROCA: eje cruz-grupa frente al avance en la recta; ideal ±1,2°; Glosario USDF, CROOKEDNESS 2 | `coach.py:THRESHOLDS` → grupa_recta | `test_coach_amateur.py::test_frase_con_error_inyectado`, `test_coach_frases.py::test_grupa_*` |
| `AVISO_PRISA_PCT` | 12 / 8 | % | criterio ROCA | criterio de entrenamiento ROCA: tempo sobre la línea base del caballo; TEMPO_TOL_PCT (8 %) es para el ejercicio entero, la frecuencia en 1,5 s varía ±5 % | `coach.py:THRESHOLDS` → ritmo_tranquilo | `test_coach_amateur.py::test_tempo_e_irregularidad` |
| `AVISO_ACTIVIDAD_PCT` | -12 / -8 | % | criterio ROCA | criterio de entrenamiento ROCA: simétrico | `coach.py:THRESHOLDS` → mas_actividad | `test_coach_amateur.py::test_tempo_e_irregularidad` |
| `AVISO_IRREGULAR_PCT` | 28 / 20 | % | criterio ROCA | criterio de entrenamiento ROCA: componente a la mitad de la frecuencia del trote; ideal mediana 10 %, p99 32 % sin filtrar | `coach.py:THRESHOLDS` → ritmo_regular | `test_coach_amateur.py::test_tempo_e_irregularidad` |
| `AVISO_MANO_DERECHA_M` | 0.1 / 0.15 | m | criterio ROCA | MANOS_JUNTAS_M: la derecha en las riendas; aviso antes de MANO_DERECHA_MAX_S | `coach.py:THRESHOLDS` → suelta_derecha | `test_coach_amateur.py::test_suelta_la_derecha_solo_a_una_mano` |
| `AVISO_CASCOS_VALLA_M` | 0 / 0.15 | m | criterio ROCA | criterio de entrenamiento ROCA: tercer casco sobre la valla (los cuatro fuera descalifican, Art. 19, pág. 23) | `coach.py:THRESHOLDS` → cuidado_pista | `test_coach_amateur.py::test_cuidado_la_pista` |
| `AVISO_DESCOLOCADO_M` | 0.15 / 0.1 | m | criterio ROCA | criterio de entrenamiento ROCA: pelvis a un lado de la línea media del caballo. En vivo la entrada sube con la incertidumbre del dato: max(0,15; 0,10 + 3σ), con σ la `X_std` propagada (V11, ver abajo) | `coach.py:THRESHOLDS` → jinete_descolocado (`Coach._descolocado_thr`) | `test_coach_amateur.py::test_frase_con_error_inyectado`, `test_coach_frases.py::test_descolocado_*`, `test_coach_real.py::test_real_descolocado_con_jinete_centrado` |
| `AVISO_CESION_DEG` | 10 / 7 | ° | criterio ROCA | CESION_EJE_TOL_DEG: eje frente al lado largo en la cesión | `coach.py:THRESHOLDS` → cesion_paralela | `test_coach_hoja.py::test_cesion_mal_angulada` |
| `AVISO_TRAVERS_DEG` | 15 / 18 | ° | criterio ROCA | TRAVERS_MIN_DEG: grupa dentro en el travers | `coach.py:THRESHOLDS` → travers_grupa | `test_coach_hoja.py::test_travers_sin_grupa_dentro` |
| `AVISO_PASO_ATRAS_M_POR_PASO` | 0.1 | m | criterio ROCA | criterio de entrenamiento ROCA: «faltan pasos» con 2 pasos de menos (PASO_ATRAS_ESCALA: con 1 no se descuenta; en vivo la cuenta falla en ±1), o con 1 de menos si el retroceso es menor que pasos pedidos × 10 cm (un paso atrás mide 20-40 cm; el ideal sintético de 4 pasos retrocede 0,58 m en la ventana y el demo de 2, 0,16 m) | `coach.py:THRESHOLDS` → paso_atras_corto | `test_coach_hoja.py::test_paso_atras_corto` |
| `AVISO_TRANSICION_TARDE_M` | 2 / 0 | m | criterio ROCA | TRANSICION_TOL_M (2 m), medido sobre lo recorrido desde la letra menos velocidad × 1,5 s (lo que tarda el Coach en reconocer el aire nuevo) | `coach.py:THRESHOLDS` → transicion_tarde | `test_coach_hoja.py::test_transicion_fuera_de_la_letra` |
| `AVISO_ESQUINA_M` | 1.5 | m | criterio ROCA | criterio de entrenamiento ROCA: más lejos del rincón que la ruta ideal de la hoja; Manual de jueces FEI 2025, p. 15 y p. 28 | `coach.py:THRESHOLDS` → esquina | `test_coach_hoja.py::test_esquina_cortada` |
| `AVISO_ANTICIPO_M` | 6 / 9 | m | criterio ROCA | ESPEC_AMATEUR §3.1: 'Prepara: en K, trote' a 6-9 m de la letra (~2 s al trote) | `coach.py:THRESHOLDS` → prepara_transicion, prepara_parada, prepara_cambio | `test_coach_hoja.py::test_anticipados_en_la_letra` |

### Fuentes corregidas (verificación V6, ola 4)

- `transicion_tarde`: Manual de jueces FEI 2025, p. 4, punto 7. Lo que se pide en un punto de la pista se hace cuando
  el cuerpo del jinete está sobre él; si se llega a la letra en diagonal o en perpendicular, la transición se hace
  cuando la nariz del caballo llega a la pista en la letra. (Antes se citaba solo lo de la nariz, que es la excepción.)
- `incurva_dentro`: Manual de jueces FEI 2025, p. 15 (en los cambios de dirección, la incurvación del cuerpo se ajusta
  a la curva de la línea) y Glosario USDF, BEND, p. 2 («bent toward the wrong direction» es una incurvación
  defectuosa). Se quita CROOKEDNESS 2, que trata del eje frente a la línea (sigue citada en `grupa_recta`).

### Seguridad y rectitud (verificación V1 y V5, ola 4)

Constantes de `roca/live/coach.py` (no son umbrales de la nota, sino del momento de hablar):

| Constante | Valor | Por qué | Test |
|---|---|---|---|
| `SAFETY_RANK` | jinete_fuera > caballo_rapido > cuidado_pista > suelta_derecha > jinete_descolocado | V1: el más grave gana y no espera a que termine uno menos grave (lo corta, con 1,5 s desde el anterior); caída y desbocado cortan cualquier corrección; «Al centro de la silla» se calla mientras el jinete cae. V10: una frase de seguridad lista espera a otra más grave que está en su persistencia | `test_coach_frases.py::test_gravedad_dentro_de_la_seguridad`, `test_caida_calla_al_centro_de_la_silla`, `test_caida_corta_al_centro_de_la_silla_reciente`, `test_seguridad_espera_a_la_mas_grave` |
| `URGENT_GAP_S` | 0 s | V9a: la caída y el desbocado, cuando cortan la frase anterior, no esperan los 1,5 s de `GAIT_GAP_S`. Con una corrección justo antes, la caída salía a 1,60-1,64 s (8/10 en ≤ 1,5 s); ahora 1,04 s (10/10), y el desbocado 1,12-1,16 s con la corrección 0,28 s después de empezar (antes habría salido a ~1,8 s). Además, mientras el jinete cae o con una caída o un desbocado en su persistencia, no sale ninguna corrección (`silencio_caida`, `prioridad`) | `test_coach_frases.py::test_urgente_tras_una_correccion`, `test_ninguna_correccion_mientras_cae` |
| `PERSIST_S["jinete_fuera"]` | 0,5 s | sobre una media de 1 s; con 1 s la caída salía a 1,52 s (ESPEC ≤ 1,5 s); ahora 1,04 s | `test_frase_con_error_inyectado[jinete_fuera]` |
| `PERSIST_S["caballo_rapido"]`, `OVERSPEED_S`, `OVERSPEED_TRACK_S` | 0,4 s; 0,5 s y 0,6 s | velocidad del filtro y de la trayectoria, las dos > 6,5 m/s; con las ventanas de 1 s salía a 1,52 s; ahora 1,16 s | `test_caballo_rapido` |
| `GAIT_PERSIST_S` | 0,5 s | ruptura de aire: con 1 s salía a 2,4-2,6 s del cambio; con 0,7 s, a 1,76-2,28 s (en el límite, V14); con 0,5 s, a 1,56-2,08 s. Avisos falsos iguales: 0 en 33,9 min de ideal con 2, 4 y 6 cm, 0 por la `Fusion` de 2 y 6 cámaras; demo con los mismos 19 avisos. Sin prueba real: la sesión del 12-11 es libre y no entra en ningún ejercicio de la hoja | `test_ruptura_de_aire` |
| `PERSIST_S["acompana_cadera"]` | 0,2 s | la métrica ya es una cota inferior sobre 3 s. Con 0,5 s, 9/10 (en un tramo la cota pasa el umbral a 2,28 s y el aviso salía a 2,8 s); con 0,2 s, 10/10 a 1,48-2,48 s (V14). Avisos falsos iguales (0 en 33,9 min de ideal con 2, 4 y 6 cm; sesión real 0,29/min; demo, los mismos 19). El peor tramo sigue a 0,02 s del límite: lo fija la ventana de 3 s, no la persistencia | `test_frase_con_error_inyectado[acompana_cadera]` |
| `PERSIST_S["mas_impulsion"]` | 0,5 s | media de 1 s con 2 s en recta | `test_mas_impulsion` |
| `PERSIST_S["manos_juntas"]` | 1,8 s, y separadas también en el último estado | una caricia (una mano al cuello 1-2 s) no es «Junta las manos»: con 1 s el demo de alevines, ya a dos manos (V4), lo decía al acabar la caricia de 1,2 s del ej. 10; ahora 2,0 s | `test_coach_amateur.py::test_manos_a_dos_manos`, `test_coach.py::test_avisos_con_errores_reales_del_demo` |
| `GRUPA_CORNER_M`, `GRUPA_EDGE_M` | 4 m; 0,25 m | V5: no se juzga la grupa a menos de 4 m de una esquina del cercado ni con la cruz a menos de 25 cm de la valla (o fuera) | `test_grupa_solo_con_datos_seguros` |
| `GRUPA_STRAIGHT_S`, `GRUPA_HEADING_RANGE_DEG` | 2 s; 8° | V5: solo habla tras 2 s seguidos en recta (rumbo de los últimos 2 s en ≤ 8°) | `test_grupa_espera_dos_segundos_de_recta` |
| cruz y grupa trianguladas, `horse_xy_src` = `cruz_3d` | — | V5: con la grupa sin triangular o la posición sacada del tronco o de una cámara, el rumbo se tuerce y la grupa parece fuera | `test_grupa_solo_con_datos_seguros` |

### Medidas laterales con datos dudosos (verificación V11 y V12, ola 4)

`roca/live/metrics.py` y `roca/live/coach.py`. Con 2 cámaras, «Hombros nivelados» y «Al centro de la silla» salían en
falso: 7-8 por 5,6 min de ideal por la `Fusion` (V12), y 1 en 4 reproducciones de 273-293 s del 12-11 con el jinete
centrado (V11).

| Regla | Valor | Por qué | Test |
|---|---|---|---|
| Las dos caderas para lo lateral (`lat_lean`, `rider_off`) | — | con una sola cadera fiable la «pelvis» es esa cadera, a ~16 cm del centro: el tronco salía ~16° inclinado de lado y el jinete 16 cm descolocado. Era la causa de los falsos de V12 (la verdad, medida así, da lo mismo). Ideal de iniciados por la `Fusion` de 2 cámaras, semillas 7 y 11: de 7 y 8 correcciones a 0; con 6 cámaras, 0 | `test_coach_frases.py::test_una_cadera_no_mide_lo_lateral` |
| `DORSO_EJE_M` (`metrics.py`) | 0,10 m | «Al centro de la silla» solo con caderas, cruz, grupa y dorso triangulados (σ ≤ 5 cm) y el dorso a ≤ 10 cm de la línea cruz-grupa. En la pista la cruz o la grupa mal trianguladas desplazan el eje y el jinete entero (caderas, cuello, rodillas) parece 0,2-0,3 m a un lado durante ~0,5 s (275,8-276,3 s: hasta 0,29 m; el eje cruz-grupa cambia de 1,56 a 1,82 m en 0,25 s y el dorso se sale 0,24-0,4 m) | `test_descolocado_con_el_eje_del_caballo_mal`, `test_descolocado_solo_con_puntos_triangulados`, `test_coach_real.py::test_real_descolocado_con_jinete_centrado` |
| `DESCOLOCADO_SIGMAS` (`coach.py`) | 3 | entrada = max(0,15; 0,10 + 3σ), σ = `X_std` de caderas, grupa y cruz propagada a la desviación. σ mediana: estados de los tests 2,0 cm (umbral 0,16 m), `Fusion` de 2 cámaras 1,9 cm, pista 3,3 cm (~0,20 m) | `test_descolocado_umbral_segun_incertidumbre` |

Coste: con 2 cámaras «Al centro de la silla» y «Hombros nivelados» casi nunca tienen dato. Inyectados en el sintético
y pasados por la `Fusion` de 2 cámaras, con el código anterior el descolocado (0,25 m) salía 3 de 3 veces, pero a
1,52-3,12 s (fuera de los 1,5 s de la ESPEC) y con 7 falsos en 4,2 min; ahora, 0 de 3 y 0 falsos de seguridad. La
inclinación lateral de 12°, 0 de 2 con los dos códigos. Con 6 cámaras, igual que antes: descolocado 1,36-1,44 s (3 de 3). La
caída (`jinete_fuera`) no depende de esto: 1,04 s con 2 y con 6 cámaras (con el código anterior, 2,2-2,3 s por la
`Fusion`).

### Causa antes que síntoma (verificación V14, ola 4)

`coach._CAUSAS`: «Manos a la misma altura» espera mientras la cadera colapsada o la inclinación lateral están activas
(bajar el hombro baja la mano), y «Pierna quieta», mientras la pierna está fuera de sitio (moverla de golpe se ve
también como movimiento). `pierna_cincha` y `cadera_colapsada` pasan de 9/10 a 10/10; `manos_nivel` y `pierna_quieta`
salen igual que antes (10/10, mismos retardos). Test: `test_coach_frases.py::test_causa_antes_que_sintoma` (la causa sale
primero en los 10 tramos).

Mutaciones (`mutar.py` del verificador, ampliado; copia del repositorio): las 16 hacen fallar al menos un test (V1: sin
rango, sin corte, sin espera a la más grave, rango sin uso, sin silencio de caída, persistencia de 1 s; V9a: urgente
con espera de 1,5 s, sin silencio de correcciones; V11: sin dorso, dorso sin umbral, sin sigma, sin triangulación;
V12: una cadera; V14: sin causas; V13: los dos codos a una mano).

Mundo de prueba a dos manos (V4): los tests de `tests/live/` ya no usan `riendas="desconocidas"`; el mundo de alevines
se juzga con las riendas de su categoría (a dos manos). Dos inyecciones se adaptan a ese mundo sin cambiar el error
que prueban: `manos_altas` sube las dos manos 22 cm (subir solo la izquierda es ahora «Manos a la misma altura»), y
`codos_pegados` mantiene +16 cm con el umbral recalibrado (`AVISO_CODO_M`).
