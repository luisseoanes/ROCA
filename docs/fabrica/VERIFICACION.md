# Verificación de la fábrica: ola 4 (reglas y avisos para jinetes amateurs adultos)

**Fecha:** 27-11-2026, 3.ª verificación (tarde, la última de la ola) · **Verificador:** `roca-verificador` ·
**Base:** árbol de trabajo sin commit sobre `3e5f570`. Desde la 2.ª verificación solo han cambiado
`roca/live/coach.py`, `roca/live/metrics.py`, `roca/live/voice.py`, `scripts/fabrica/estado.py`, `web/app.js`,
`tests/live/test_coach_frases.py`, `tests/live/test_coach_real.py` y el nuevo `tests/live/test_voice_corte.py`
(comparado con la copia del árbol de la 2.ª). El árbol no cambió mientras verificaba (copia de las 13:32 frente al
árbol de las 15:19: sin diferencias).

**Resumen: APTO con condiciones para probar en la pista.** Se cierran V9a, V9b, V10, V11, V12, V13 y V15, cada uno
con medida propia y con mutaciones que hacen fallar algún test. V14 se cierra en parte. Ya no queda ningún fallo de
seguridad abierto que retrase la caída:
- la caída suena a 1,04 s en todos los casos medidos, también tras una corrección (10/10);
- con la voz por defecto (`--voz mac`), el `say` en curso se corta en 1–20 ms y la caída empieza a sonar a ~0,3–0,5 s;
- con 2 cámaras por la `Fusion`, la caída sale 6/6 a 0,96–1,08 s.

Lo que queda abierto es menor (V16–V21), y hay un coste que hay que decir claro (V18): **con 2 cámaras ROCA no vigila
«Al centro de la silla»**. En real solo tiene dato el 0,9 % del tiempo, y en el sintético de 2 cámaras no detecta
ninguno de los 3 inyectados.

**Condiciones para la prueba:**
1. Que haya un entrenador presente. Con 2 cámaras, el jinete descolocado lo vigila él, no ROCA (V18). La caída y el
   desbocado sí los avisa ROCA.
2. Que el portátil esté dedicado a ROCA, sin otros procesos pesados. Con otro proceso usando todos los núcleos, el
   detector bajó de 37 a 22 Hz y una reproducción llegó a 0,67 Hz (ver §1).
3. Usar la voz `mac`, la `web` o las dos. Las dos cortan la frase en curso con un aviso de seguridad.
4. Contar con que con 2 cámaras casi no habrá avisos laterales («Hombros nivelados», «Al centro de la silla»). La
   ausencia de avisos no quiere decir que esté bien.

Pasan a `verificado` `roca-avisos` y `roca-voz`. Los fallos que quedan (V16–V21) son de prioridad baja y se pueden
dejar para la ola 5.

---

## 1. Lo que se ha ejecutado (3.ª verificación)

Scripts del verificador en el directorio temporal de la sesión (`scratchpad/v6/`), no en el repositorio. Las
mutaciones se hacen sobre una copia del repositorio (`scratchpad/v6/mut_<n>`), que se borra después.

**Aviso sobre el rendimiento.** Durante una parte de la verificación, otro proceso ajeno a ROCA tuvo ocupados todos
los núcleos del Mac (carga de 22 a 32). Las medidas de Hz y de latencia de abajo están hechas con la máquina en reposo
(carga ~2). Las que se hicieron bajo carga se anotan aparte.

| Comando | Resultado |
|---|---|
| `.venv-dlc/bin/python -m pytest tests -q` (máquina en reposo) | **228 passed, 6 skipped** (los 6 son `tests/ola5`, ajenos a esta ola), 669 s. Coincide con lo declarado |
| Lo mismo bajo carga (mi suite con prioridad baja de zsh, más mis scripts y el proceso ajeno) | 227 passed, 6 skipped, **1 failed**: `test_cli_replay_12_11`, con `min(hz_por_camara)` = 0,67 Hz (pide ≥ 8). Solo y en reposo pasa (17 s). No es un fallo del código, pero sí un riesgo para la pista (condición 2) |
| `.venv-dlc/bin/python scripts/fabrica/estado.py --rapido` | captura 6/0/0, detector 3/0/0, fusión 9/0/0, avisos 9/0/0, **voz 9/0/0** (ya cuenta `test_voice_corte`), integración 14/0/0, **ola4-avisos 66/0/0** (ya cuenta `test_coach_frases`), ola4-reglas 40/0/0, suite antigua 88/0/0; ola 5 pendiente (0/0/6 saltados) |
| `.venv-dlc/bin/python scripts/fabrica/bench_live.py --salida <tmp>` | En reposo: **37,5 / 36,8 Hz** (2 cámaras en paralelo); caballo 18,7 / 18,4 Hz; inferencia p50 25,5 ms, p95 42,6 ms. Bajo carga ajena: 22,2 / 22,6 Hz; caballo 11,1 / 11,3; p95 81,8 ms |
| `.venv-dlc/bin/python -m pytest tests/live/test_coach_frases.py tests/live/test_voice_corte.py -q -s` | 33 passed. Retardos en §3 |
| `scripts/run_live.py sesiones/pista_2026-11-12/session.json --replay --desde 273 --durante 20 --voz none --sin-3d --salida <tmp>`, **4 veces** | Código 0 las 4. En reposo (3): 26,9–27,5 / 28,9–29,9 Hz; imagen→estado p50 60–66 ms, p95 122–132 ms; 521–532 instantes completos y 57–64 parciales. Bajo carga (1): 15,3 / 21,6 Hz, p95 215 ms. **0 avisos en las 4** (antes, «Al centro de la silla» en 1 de 4). «Hombros nivelados» llega a «persistencia» 2 veces por ejecución (7,1° y 6,7°, umbral 6,6°) y se calla por «dato_no_fiable». En los fotogramas de 277,7 y 280,0 s el jinete está a más de 30 m y en una sola cámara, así que no se puede confirmar ni descartar 7° de lado. No hay avisos que contrastar con el vídeo |
| Sesión real entera (8–426 s, detecciones en caché del análisis de después → `Fusion` → `Coach`), libre y reprise (`v5/real_completa.py`) | 2 avisos en 7,0 min (0,29/min): `tronco_atras` a 274,8 s y `mira_dentro` a 370,1 s. **Igual que en la 2.ª** |
| Ideal de iniciados, estados verdad, 6 semillas × ruido de 2, 4 y 6 cm (`v5/falsos.py`) | **0 correcciones** en 33,9 min con cada ruido |
| Ideal de iniciados por la `Fusion` con 6, 4, 3 y 2 cámaras, semillas 7 y 11 (`v5/fusion_falsos.py`) | **0 en todos los casos.** Antes, con 2 cámaras, 7 y 8 |
| Demo de alevines (`test_avisos_con_errores_reales_del_demo -s`), código nuevo y copia de la 2.ª | **19 avisos, la misma lista en los dos** |
| `v5/v1_tras_correccion.py` (tronco 15° atrás desde 2,5, 2,0 y 1,6 s antes de la caída) | **10/10 a 1,04 s** en los tres casos. Antes, 8/10 con 1,6 s, a 1,60–1,64 s |
| `v6/caida_fusion.py` (caída inyectada en el sintético, por la `Fusion` de 2 cámaras, semillas 7 y 11) | **6/6 a 0,96–1,08 s** |
| `v6/lateral.py` (cobertura de las medidas laterales y errores inyectados, código nuevo y copia de la 2.ª) | Ver V18 |
| `v6/mac_corte.py` (`MacSaySpeaker` real, `say` real con Paulina) | Ver V9b |
| `v6/carrera.py` | Ver V16 |
| `v6/web_voz3.js` (node: ejecuta el `togglePlay` y el bloque «Escuchar avisos» reales de `web/app.js` con dobles mínimos) | Ver V15 y V21 |

## 2. Estado de V9a–V15

| # | Estado | Medida propia | Evidencia |
|---|---|---|---|
| **V9a** caída tras una corrección | **cerrado** | `v1_tras_correccion.py`: 10/10 a 1,04 s con la corrección 0,08 s después del inicio de la caída y hasta 1,16 s antes (antes 1,60–1,64 s). Test nuevo: caída justo después de una corrección, 10/10 a 1,04 s, y desbocado 0,3 s antes, 10/10 a 1,12–1,16 s. Las dos cortan la corrección (`corta: tronco_atras`). `test_ninguna_correccion_mientras_cae`: ninguna corrección entre el inicio de la caída y el aviso | `test_coach_frases.py::test_urgente_tras_una_correccion`, `::test_ninguna_correccion_mientras_cae` |
| **V9b** `say` no se cortaba | **cerrado** (V16, baja, abierto) | `mac_cola.py` rehecho con el `say` real (`mac_corte.py`, 6 veces): «Estira el costado, peso centrado» en curso y la caída 1,0 s después. La frase en curso termina **1–20 ms** después de la llegada (`cortada: True`) y el `say` nuevo arranca a la vez (1–20 ms). El arranque de `say` hasta el primer progreso (`--progress`) es de 0,30–0,47 s. Así que la caída **empieza a sonar a ~0,3–0,5 s** de la llegada (antes 2,36 s), como dice `roca-voz` (0,40–0,43 s). El `say` falso de los tests sale por un directorio temporal en el `PATH` y no toca el sistema | `test_voice_corte.py` (4); `v6/mac_corte.py` |
| **V10** corte y gravedad sin test | **cerrado** | Mis 3 supervivientes de la 2.ª ahora fallan: sin corte → `test_caida_calla_al_centro_de_la_silla` (el `assert` ya no va dentro de un `if`); sin espera a la seguridad pendiente → `test_seguridad_espera_a_la_mas_grave`; rango sin usar → lo mismo | §4 |
| **V11** «Al centro de la silla» en falso en real | **cerrado**, con coste (V18) | 4 reproducciones de 273–293 s: 0 avisos. Sesión entera: no sale. En 262–300 s la métrica **ya no llega al Coach** (0 de 1140 estados con dato; antes 52, con un máximo de 0,173 m). Mutaciones del dorso, de la triangulación, de la σ y del umbral fijo: las 4 fallan | §1, §4; V20 |
| **V12** `hombros_nivelados` falso con 2 cámaras | **cerrado**, con coste (V18) | `Fusion` de 2 cámaras: 0 correcciones (antes 7 y 8, semillas 7 y 11; también 0 con la semilla 23, donde antes salían 8). Mutación «una cadera basta» → falla `test_una_cadera_no_mide_lo_lateral` | §1, §4 |
| **V13** codo a una mano sin test | **cerrado** | Test nuevo: a una mano, el codo derecho abierto 20 cm no avisa (0 de 5); el izquierdo, 10/10 a 1,32–1,48 s; a dos manos, el derecho 10/10 a 1,32–1,40 s. Mutación «los dos codos» → falla | `test_codo_a_una_mano_solo_el_izquierdo` |
| **V14** tests en el límite | **cerrado en parte** (V19) | `pierna_cincha` 10/10 (1,52–1,60 s); `acompana_cadera` 10/10, pero el peor a **2,48 s** de 2,5; aires a 1,56–2,08 s (antes 2,16–2,28). Causa antes que síntoma: 10/10 sale primero la causa. Sin más falsos: ideal 0, `Fusion` 0, real 0,29/min, demo con los mismos 19 avisos. Pero volver a 0,5 s (`acompana_cadera`) o a 0,7 s (`GAIT_PERSIST_S`) no hace fallar ningún test | §3, §4 |
| **V15** `web/app.js` | **cerrado** (V21, trivial) | Con el código real de `app.js` en node: pausar llama a `speechSynthesis.cancel()` (1 → 2 → 3 llamadas); clic en la marca de 8,0 s y reproducir dice el aviso de 8,0 s (antes no se decía); clic en una marca mientras se reproduce, lo mismo; la reproducción continua dice cada aviso una vez. Lo de three.js sin internet es anterior y sigue igual | `v6/web_voz3.js` |

## 3. ESPEC_AMATEUR §3.5 y ESPEC_TIEMPO_REAL §3 (3.ª verificación)

| Criterio | Medido | Cumple | Evidencia |
|---|---|---|---|
| Cada frase con test de su error inyectado, ≥ 90 % en ≤ 2,5 s (≤ 1,5 s en seguridad) | Seguridad: `jinete_fuera` 1,04 s (10/10, también tras una corrección y tras «Al centro de la silla»); `caballo_rapido` 1,12–1,16 s; desbocado junto a la valla, el desbocado sale primero a 1,28 s; `jinete_descolocado` 1,36–1,40 s (0,25 m) y 1,52–1,56 s (0,18 m, test del umbral, que admite 2 s). Resto: `pierna_cincha` 10/10; `acompana_cadera` 10/10, el peor a 2,48 s; `mas_impulsion` 1,08–2,08 s; aires 1,56–2,08 s (3 semillas); `codos_pegados` 1,32–1,52 s | **sí** (`acompana_cadera` sigue en el límite, V19) | `test_coach_frases.py -s` |
| 0 avisos falsos/min en el ideal, con estados verdad y por la `Fusion`; ≤ 0,3 con 4 cm | Estados verdad: 0 en 33,9 min con 2, 4 y 6 cm. `Fusion` de 6, 4, 3 y 2 cámaras: 0 | **sí** (y ahora también con 2 cámaras) | §1 |
| Trocado, a dos manos / una mano, refuerzo, prioridad | Tests en verde (sin cambios en esos tests) | sí | suite |
| Real del 12-11: sin None, ≤ 1 aviso/min sin justificar | 60–210 s: 0 avisos (`test_coach_real`). Sesión entera: 0,29/min. 273–293 s en vivo: 0 avisos en 4 | **sí** | §1 |
| ESPEC §3: Hz por cámara con 2 cámaras 1080p (≥ 8; meta 15) | 37,5 / 36,8 Hz (bench, en reposo); 26,9–29,9 Hz en reproducción | **sí** (bajo carga ajena: 22 Hz en el bench y 0,67 Hz en una reproducción con prioridad baja) | §1 |
| Caballo actualizado (≥ 3 Hz; meta 8) | 18,7 / 18,4 Hz | sí | bench |
| Imagen→LiveState p95 (≤ 400 ms; meta 200) | 122–132 ms (reposo); 215 ms (bajo carga) | sí | humo |
| Imagen→voz p95 (≤ 1,5 s; meta 0,8) | Sin avisos en el humo: no hay p95 nuevo. Con `say` real: lanzamiento a 1–20 ms de la llegada + 0,30–0,47 s de arranque. Lo anterior (integrador): ≈ 0,66 s | sí (estimado) | `mac_corte.py` |
| `Fusion`, MPJPE, cobertura, posición con 1 cámara | Sin cambios en `fusion.py` ni en `filter.py`; `test_fusion` y `test_fusion_campo` en verde | sí | suite |
| Separación entre avisos, ruptura de aire del demo | `test_avisos_con_errores_reales_del_demo` en verde; 19 avisos, igual que antes | sí | suite |

## 4. Pruebas de mutación

`scratchpad/v6/mutar.py <mutación> <tests…>`: deshace un arreglo en una copia y pasa `test_coach_frases`,
`test_coach_amateur`, `test_coach_real`, `test_coach` y `test_coach_hoja` (con `-x`). Las de la voz, con
`test_voice` y `test_voice_corte`. **18 mutaciones: 15 detectadas y 3 supervivientes.**

| Mutación | ¿Falla algún test? | Cuál |
|---|---|---|
| V10: `_cuts()` siempre False | **sí** (en la 2.ª no) | `test_caida_calla_al_centro_de_la_silla` |
| V10: sin espera a la seguridad pendiente más grave | **sí** (en la 2.ª no) | `test_seguridad_espera_a_la_mas_grave` |
| V10: el rango no se usa | **sí** (en la 2.ª no) | lo mismo |
| V9a: el urgente que corta espera `GAIT_GAP_S` | sí | `test_urgente_tras_una_correccion[desbocado_0.3s_antes]` |
| V9a: sin silencio de correcciones mientras el jinete cae | sí | `test_ninguna_correccion_mientras_cae` |
| V9a: sin silencio de correcciones con un urgente en persistencia (`urgent_pending`) | **no** (81 passed) | — (V19) |
| V9b: `say()` no llama a `_interrupt()` | sí, 2 tests | `test_seguridad_corta_la_frase_en_curso`, `test_seguridad_corta_a_otra_de_seguridad` |
| V9b: la prioridad 0 no corta | sí, 2 tests | lo mismo |
| V9b: `cortada` siempre False | sí, 2 tests | lo mismo |
| V11: sin la σ (`DESCOLOCADO_SIGMAS = 0`) | sí | `test_descolocado_umbral_segun_incertidumbre` |
| V11: umbral fijo de 0,15 m | sí | lo mismo |
| V11: sin la comprobación del dorso | sí | `test_descolocado_con_el_eje_del_caballo_mal` |
| V11: sin exigir triangulación | sí | `test_descolocado_solo_con_puntos_triangulados` |
| V12: una cadera basta | sí | `test_una_cadera_no_mide_lo_lateral` |
| V13: a una mano, los dos codos | sí | `test_codo_a_una_mano_solo_el_izquierdo` |
| V14: sin `_CAUSAS` | sí | `test_causa_antes_que_sintoma` |
| V14: `acompana_cadera` otra vez a 0,5 s | **no** (81 passed) | — (V19) |
| V14: `GAIT_PERSIST_S` otra vez a 0,7 s | **no** (81 passed) | — (V19) |

## 5. Cambios en tests existentes: ¿alguno debilita?

Comparado con la copia del árbol de la 2.ª verificación:
- **`test_coach_frases.py::test_caida_calla_al_centro_de_la_silla`**: el `if` que envolvía la comprobación de `corta`
  pasa a dos `assert` incondicionales. **Endurece.**
- **`test_coach_frases.py`** solo añade tests (10 funciones nuevas, 11 casos: V9a, V10, V11, V12, V13 y V14; de 18 a 29). No se ha tocado ningún
  umbral, `assert` ni `skip` de los que ya había.
- **`test_coach_real.py`** solo añade `test_real_descolocado_con_jinete_centrado` (ver V20: pasa sin medir nada).
- **`tests/live/test_voice_corte.py`** es nuevo. El `say` falso va en un directorio temporal al principio del `PATH`,
  con `monkeypatch`, y no toca el sistema.
- Ningún otro fichero de `tests/` ha cambiado desde la 2.ª.

## 6. Fallos abiertos, de más a menos grave

**V18 (media, riesgo de producto; no bloquea la prueba con entrenador). Con 2 cámaras ROCA no vigila al jinete
descolocado.** Dueño: `roca-avisos`, con `roca-fusion`. Es el coste declarado de V11/V12, y lo he medido
(`v6/lateral.py`, código nuevo frente a la copia de la 2.ª):

| | «Al centro de la silla» (`rider_lat_off_m`): % del tiempo en marcha con dato | «Hombros nivelados» (`rider_lat_lean_deg`): % con dato | Errores inyectados detectados (3 s) | Falsos por recorrido de 5,6 min |
|---|---|---|---|---|
| Real 12-11, 8–426 s, antes → ahora | 5,2 % → **0,9 %** | 31,4 % → 31,2 % | — | (0,29/min en total, igual) |
| Sintético, 2 cámaras, semillas 7, 11 y 23, antes → ahora | 89–91 % → **0,7–1,5 %** | 97 % → **8,7–10,5 %** | descolocado 0,25 m: 2/3 (a 1,6 y 3,1 s, los dos > 1,5 s) → **0/3**; tronco 14° de lado: 1/3 → **0/3** | 7–8 (`hombros_nivelados` y 1 `jinete_descolocado`) → **0** |
| Sintético, 6 cámaras, semilla 7, antes → ahora | 100 % → 99,2 % | 100 % → 99,3 % | 1,4 s y 1,28 s en los dos casos | igual |

- `rider_collapse_deg` («Cadera colapsada») ya tenía 0 % de dato con 2 cámaras en el sintético, antes y ahora.
- **Valoración.** Para una frase de seguridad, callar es mejor que dar falsos. Antes, con 2 cámaras, tampoco cumplía
  (2 de 3, y fuera de los 1,5 s) y metía 7–8 falsos por recorrido, que en la pista quitan la confianza en la voz. La
  ESPEC §3.5 se cumple en su terreno (estados verdad y 6 cámaras). **Es aceptable para la prueba** si se dice claro:
  - **con 2 cámaras, «Al centro de la silla» no funciona**; la caída (`jinete_fuera`) sí, 6/6 a ≤ 1,08 s;
  - un entrenador tiene que vigilar el asiento;
  - en el material comercial no puede venderse como vigilancia de seguridad con 2 cámaras.
- En real, «Hombros nivelados» conserva el dato (31 %): en la pista las dos caderas suelen verse a la vez. Lo que lo
  calla en real es el resto de la fiabilidad.
- Arreglo sugerido: el montaje de la ESPEC §4.7 (≥ 3 cámaras repartidas). A más largo plazo, un descolocado medido con
  la cadera de una sola vista y la anchura de la pelvis como prior (`roca-fusion`). Que la página del jinete o el
  registro digan al empezar «con 2 cámaras: sin vigilancia del asiento».

**V16 (baja, seguridad, poco probable). Carrera en el corte de `MacSaySpeaker`: el aviso de seguridad se puede perder.**
Dueño: `roca-voz`.
- Dónde: `roca/live/voice.py:105`. `say()` suelta el cerrojo y después llama a `_interrupt()`, que mata el `self._proc`
  que haya en ese momento (`:234-238`).
- Si la frase anterior termina sola justo en ese hueco, el hilo ya ha cogido la de seguridad, ha limpiado `_cut`
  (`:137`) y ha lanzado su `say`. `_interrupt()` mata entonces **la frase de seguridad**. `_speak` ve el código −15 sin
  `_cut` y lanza `RuntimeError` (`:253`), así que el aviso va a `dropped` como «error» y no suena.
- Además, la frase que terminó sola queda en `history` con `cortada=True`.
- Reproducción (`v6/carrera.py`, con un `say` falso en el `PATH`):
  - con 50 ms de retraso en `_interrupt()` (lo que tarda un cambio de hilo del GIL con carga): la caída se pierde
    siempre (`descartado: ('caida', 'error: say terminó con código -15')`);
  - sin retraso, con la caída llegando en el mismo milisegundo en que acaba la anterior: 0/300, y 0/300 con 3 hilos
    compitiendo por el GIL.
- Arreglo sugerido: guardar bajo el cerrojo qué proceso o qué aviso se quiere cortar (un contador de generación) y que
  `_interrupt()` solo mate ese; o que `_speak` reintente un aviso de prioridad 0 que muere con −15 sin `_cut`. Y un
  test con el retraso inyectado.

**V17 (baja). Un aviso de seguridad menos grave puede cortar el final de la caída.** Dueños: `roca-avisos`
(`speech_s`) y `roca-voz` (el corte no mira la gravedad).
- `speech_s("Atención: jinete fuera del caballo")` = 2,54 s (`coach.py:186`, `SPEECH_START_S` = 0,45). Con Paulina a
  190, el audio dura 2,34 s, más 0,30–0,47 s de arranque de `say`: suena hasta 2,64–2,81 s.
- El Coach deja salir otra frase de seguridad menos grave a partir de 2,54 s (`_gap_needed`). `MacSaySpeaker` corta
  con **cualquier** prioridad 0, sin mirar la gravedad. Así, «Media parada, calma al caballo» entre 2,54 y ~2,8 s
  cortaría la última palabra («caballo») de la caída.
- `cooldown_s` = 8 s evita que se repita la misma.
- Arreglo sugerido: `SPEECH_START_S` con el arranque medido de `say` (≈ 0,5 s), o que el altavoz no corte una frase
  de seguridad más grave (necesita el rango en el `Cue`: cambio de contrato, `roca-integrador`).

**V19 (baja). Tests que no protegen los arreglos de V9a y V14, y uno en el límite.** Dueño: `roca-avisos`.
- Sobreviven 3 mutaciones (§4):
  - quitar `urgent_pending` (callar correcciones mientras un desbocado está en su persistencia);
  - volver `acompana_cadera` a 0,5 s;
  - volver `GAIT_PERSIST_S` a 0,7 s.
- El primero no cambia el retardo del urgente (el urgente corta la corrección igual), así que el test natural sería
  «ninguna corrección entre el inicio del desbocado y su aviso».
- `acompana_cadera` sigue con un caso a 2,48 s de los 2,5 s.
- Arreglo sugerido: un test del silencio con el desbocado; que los tests de retardo de `acompana_cadera` y de aires
  pidan un margen (p. ej. ≤ 2,3 s) que falle con las persistencias viejas.

**V20 (baja). `test_real_descolocado_con_jinete_centrado` pasa sin medir.** Dueño: `roca-avisos`.
- `tests/live/test_coach_real.py:121-155`: en 262–300 s ningún estado tiene `rider_lat_off_m` (0 de 1140,
  `v6/ventana_real.py`). `worst` se queda en 0,0 y los dos `assert` pasan siempre.
- El docstring dice que «la desviación nunca pasa de 0,15 m», pero lo que se cumple es que no hay desviación medida.
- No hace daño (la mutación del dorso la detecta otro test), pero puede dar una falsa confianza.
- Arreglo sugerido: decirlo en el docstring y comprobar que el Coach registra el motivo (sin dato); o medir con un
  tramo real que sí tenga dato.

**V21 (trivial). `web/app.js`: pausar justo después de un aviso y reanudar lo repite.** Dueño: el orquestador.
- `web/app.js:450`: tras una pausa se cuenta desde t − 0,05 s. Un aviso dicho en los últimos 50 ms antes de pausar se
  vuelve a decir al reanudar (`web_voz3.js`, caso 6).
- Como pausar ya corta la frase, decirla otra vez es casi lo deseable. Se anota, sin más.

**Seguridad del diff nuevo (desde la 2.ª).** Revisé el diff de `coach.py`, `metrics.py`, `voice.py`, `estado.py`,
`app.js` y los tests (370 líneas de código y 330 de tests). Sin hallazgos:
- `MacSaySpeaker` sigue llamando a `subprocess.Popen` con una lista y `--` antes del texto (sin shell, sin inyección);
  `terminate()` solo afecta al proceso hijo propio;
- no hay `eval`/`exec`, red, `pickle`, rutas absolutas ni dependencias nuevas (`pyproject.toml` sin cambios);
- en `app.js` no hay `innerHTML` nuevo: el texto del aviso va a `SpeechSynthesisUtterance`;
- `estado.py` solo añade `tests/live/test_voice_corte.py` a su tabla fija;
- el `say` falso de los tests se escribe en `tmp_path` y se pone en el `PATH` con `monkeypatch` (se deshace solo).

## 7. Riesgos para la prueba en la pista (actualizados)

- **Cámaras.**
  - Con 2 cámaras bajas ROCA no vigila el asiento (V18). «Hombros nivelados» tiene dato en real el 31 % del tiempo.
    «Cadera colapsada» no tiene dato nunca.
  - Ningún error de recorrido restará con la cobertura del 12-11: todos irán a «revisar» (V7, de la 2.ª).
  - Para que la ola 4 aporte, hace falta el montaje de la ESPEC §4.7.
- **Rendimiento.** Hay que usar un portátil dedicado. Con otro proceso pesado, el detector baja a 22 Hz; con prioridad
  baja y carga, a 0,67 Hz (§1). Antes de empezar conviene comprobar en el estado (cada 2 s) que va a ≥ 15 Hz.
- **Luz.** Igual que antes (lona clara, contraluces).
- **Red.**
  - Con `--voz web`, el móvil y el PC tienen que estar en la misma WiFi o hotspot. Sigue sin probarse en un móvil
    real.
  - El informe necesita internet para three.js (y la voz del informe con él).
- **Audio.**
  - Con `--voz mac` la caída suena a ~0,3–0,5 s de emitirse y corta lo que se esté diciendo.
  - Riesgo residual: V16 (poco probable) y V17 (la última palabra).
  - Un auricular Bluetooth suma 0,1–0,3 s.
- **Licencias.** Sin cambios: SuperAnimal por defecto (`solo_prototipo`, no comercial: vale para la prueba, no para
  vender). No hay dependencias nuevas. Los textos de doma siguen fuera de git.
- **Proceso.** `CLAUDE.md` sigue borrado del índice de git (staged) y en `.gitignore`. La copia de trabajo existe. Lo
  tiene que decidir el usuario.

## 8. Estado por módulo (3.ª verificación de la ola 4)

| Módulo | Estado | Motivo |
|---|---|---|
| captura, detector, fusión | verificado | Sin cambios; bench en reposo igual (37,5 / 36,8 Hz) |
| avisos (`roca-avisos`) | **verificado** | V9a, V10, V11, V12 y V13 cerrados, con mutaciones detectadas; V14 en parte. Abiertos y menores: V18 (coste con 2 cámaras, documentar), V19, V20 y V17 (compartido) |
| voz (`roca-voz`) | **verificado** | V9b cerrado: corte medido con `say` real (1–20 ms + arranque). Abierto y menor: V16 (carrera poco probable) |
| integración (`roca-integrador`) | verificado | Sin cambios. V15 cerrado por el orquestador; V21 trivial |
| reglas (`roca-reglas`) | verificado | Sin cambios desde la 2.ª |

---

# Anexo: 2.ª verificación de la ola 4 (27-11, mediodía), resumida

**Veredicto de entonces: APTO con condiciones.** Se cerraron V2–V8; V1 (caída retrasada por «Al centro de la silla»)
quedó cerrado solo en parte. Fallos abiertos entonces y su estado en la 3.ª verificación:

| # | Qué era | Dueño | Estado en la 3.ª |
|---|---|---|---|
| V9a | Con una corrección justo antes, la caída salía a 1,60–1,64 s (8/10) por los 1,5 s de `GAIT_GAP_S` | `roca-avisos` | cerrado |
| V9b | `MacSaySpeaker` (voz por defecto) no cortaba la frase en curso: la caída sonaba hasta 2,4 s tarde | `roca-voz` | cerrado (queda V16, baja) |
| V10 | Sobrevivían 3 mutaciones (sin corte, sin espera a la seguridad más grave, rango sin usar); `assert` de `corta` dentro de un `if` | `roca-avisos` | cerrado |
| V11 | «Al centro de la silla» en falso en real (276,7 s, 1 de 4 reproducciones) | `roca-avisos` | cerrado, con coste (ver V18) |
| V12 | Con 2 cámaras, el ideal daba 1,25–1,43 correcciones falsas/min (`hombros_nivelados`) | `roca-avisos` | cerrado, con coste (ver V18) |
| V13 | La regla del codo a una mano no tenía test | `roca-avisos` | cerrado |
| V14 | `pierna_cincha`, `acompana_cadera` y `cadera_colapsada` 9/10; aires a 2,16–2,28 s | `roca-avisos` | cerrado en parte (ver V19) |
| V15 | `web/app.js`: pausar no callaba la voz; el aviso del instante al que se salta no se decía | orquestador | cerrado |

Números principales de entonces: suite 212 passed, 6 skipped (ola 5); bench 38,1 / 38,7 Hz por cámara; reproducción
273–293 s ×4: 27–30 Hz, imagen→estado p95 106–132 ms; sesión real entera (caché) 0,29 avisos/min; ideal con ruido de
2, 4 y 6 cm: 0 correcciones en 33,9 min; `Fusion` de 2 cámaras: 7 y 8 correcciones (semillas 7 y 11). Mutaciones de
V2, V4, V5, V7 y V8: todas detectadas. Cambios en tests existentes (R2 con círculos 3, 8 y 11, `inj_hands_high`,
`manos_juntas` a 1,8 s, alevines sin `riendas="desconocidas"`): ninguno debilita. Revisión de seguridad del diff: sin
hallazgos.

---

# Anexo: 1.ª verificación de la ola 4 (27-11, mañana)
**Fecha:** 27-11-2026 · **Verificador:** `roca-verificador` · **Base:** árbol de trabajo sin commit sobre `3e5f570`

**Resumen: APTO para probar en la pista, con condiciones.** Las reglas R1–R7 y la hoja de seniors iniciados
coinciden con el reglamento. Las 8 mutaciones hacen fallar algún test y ningún test antiguo se ha debilitado. El
recorrido de punta a punta funciona en reproducción, en `roca demo` y en modo cámaras con `--esperar-3d`. Antes de
usarlo sin entrenador hay que arreglar dos cosas:
- **V1 (seguridad):** «Al centro de la silla», la frase nueva, retrasa el aviso de caída de 1,6 s a **3,8 s**.
- **V2:** `--categoria infantiles`, `juveniles`, `jovenes_jinetes` y `potros_4` se ofrecen en `run_live`, pero hacen
  fallar el análisis 3D.

Vuelven a `falla` los módulos `roca-avisos` y `roca-integrador`.

> **Aviso de proceso.** Durante la verificación el árbol cambió desde fuera:
> - 07:32: `tests/live/test_coach_hoja.py` y `tests/live/mundo_hoja.py`;
> - 07:39: `docs/producto/informe_avances_2026-11.*`;
> - 08:03–08:04: `tests/ola5/`, `docs/fabrica/ESPEC_OLA5.md` y `scripts/fabrica/estado.py`.
>
> Para no depender del orden, volví a pasar `tests/live`, `test_reglas` y `test_lateral` al final: 134/134. Lo de la
> ola 5 no se verifica aquí. Además, `CLAUDE.md` aparece **borrado del índice de git** (staged) y añadido a
> `.gitignore`; la copia de trabajo sigue igual que en HEAD. No es de la ola 4; lo anoto para el usuario.

---

### 1. Lo que se ha ejecutado

Los scripts del verificador están en el directorio temporal de la sesión (`scratchpad/v4/`), no en el repositorio.

| Comando | Resultado |
|---|---|
| `.venv-dlc/bin/python -m pytest tests -q` | **172 passed**, 2 avisos de DeepLabCut, 488 s. Coincide con lo declarado |
| `.venv-dlc/bin/python -m pytest tests/live tests/test_reglas.py tests/test_lateral.py -q -s` (al final, tras los cambios externos) | **134 passed**, 545 s. Números en §3 |
| `.venv-dlc/bin/python scripts/fabrica/estado.py --rapido` | captura 6/0/0, detector 3/0/0, fusión 9/0/0, avisos 9/0/0, voz 5/0/0, integración 2/0/0; suite antigua 69/0/6 (los 6 saltados son `tests/ola5`, ajenos a esta ola); bench.json: sí. `estado.py` no cuenta los tests nuevos de la ola 4 (`test_coach_amateur`, `test_coach_hoja`, `test_reglas`, `test_lateral`) |
| `.venv-dlc/bin/python scripts/fabrica/bench_live.py --salida <tmp>/bench.json` | 36,7 / 36,0 Hz (2 cámaras en paralelo); caballo 18,4 / 18,0 Hz; inferencia p50 26,4 ms, p95 41,8 ms. Sin cambios frente a la ola 3 |
| `roca live … --replay --desde 60 --durante 150 --voz none --sin-3d --categoria senior_iniciados --modo reprise --nombre-caballo Pista1211` | código 0. 23,5 / 20,5 Hz; imagen→estado p50 86 ms, p95 250 ms; 2637 instantes completos y 1327 parciales; **0 avisos**, 0 refuerzos; línea base no aprendida |
| Lo mismo con `--modo libre` | código 0. 24,1 / 22,0 Hz; p50 80 ms, p95 224 ms; **0 avisos** |
| `roca live … --replay --desde 273 --durante 20 --voz none --sin-3d` (humo de siempre) | 27,1 / 29,1 Hz; p95 117 ms; **1 aviso**: «Endereza, grupa en la línea» a 277,6 s (ver §5, V5) |
| `roca live --camaras <IPHONE.mp4> <SAMSUNG.mp4> --calib <2 json> --voz none --categoria senior_iniciados --jinete Prueba --nombre-caballo Pista1211 --max-s 25 --esperar-3d` | 751/751 frames por cámara, deriva 0,0 / 0,0 s, sin remuestrear; 26,7 / 27,0 Hz; p95 164 ms; 0 avisos. 3D en 208 s, código 0: `reconstruction.npz`, informe de sesión libre (iniciados) y `work/resumen_sesion.json`. 79 errores de onnxruntime/CoreML en el registro (ver §6) |
| `roca demo --web <tmp>/webdemo` (PoC de iniciados, perfil demo) | 280,5/360 = 77,92 %; MPJPE 2,8 cm; 3 ejercicios por debajo de 6; plan de entrenamiento con 3 prioridades |
| Chromium (playwright) sobre el informe de `roca demo` y sobre el de modo cámaras | **0 errores de JS** al cargar y al recorrer las 6 pestañas visibles. Plan y «Qué trabajar en la próxima clase» presentes. Dos `ERR_FILE_NOT_FOUND`: `pferd.js` y `pferd_local.js`, que no copié al directorio temporal. Peticiones externas: three.js desde jsDelivr (`web/index.html:109-110`, anterior a la fábrica; ver §6) |

### 2. Reglas frente a los PDFs

#### 2.1 R1–R7 (texto en `docs/documentacionDOMA/txt/12-Reglamento-Equitacion-Trabajo-2026-def.txt`)

| # | Lo que dice el reglamento (pág. del PDF) | Código | ¿Correcto? |
|---|---|---|---|
| R1 | Art. 17, 1.2 (pág. 19): iniciados «a dos manos con 4 riendas»; 1.3: intermedia «únicamente a dos manos… siendo motivo de descalificación hacerlo de otra manera»; 1.4: domados «con dos riendas a una mano». Art. 17, 6 (pág. 20): alevines «las mismas normas que para senior iniciados». Art. 19 (pág. 23): mano derecha por delante o > 3 s al acortar. El preámbulo (pág. 3) lo liga a «mano izquierda (en categoría senior domados)» | `analysis.py:76` (`una_mano` solo con `UNA_MANO_IZQUIERDA`); `events.py:detect_two_hands`; `coach.py:362` («Suelta la derecha» solo a una mano); intermedia a una mano → «revisar» | sí. La izquierda de domados sale del preámbulo y del Art. 19; está bien marcada `pendiente` |
| R2 | Art. 19 (pág. 24): «Tercer error de recorrido (los dos primeros… 5 puntos cada uno)»; pág. 25 y 29: igual | `penalizaciones.py:contar`, `scoring.py:387` | sí, la regla. Lo que cuenta como error (giro < 270°, centro a > 4 m, vueltas de los decrecientes) es criterio ROCA y se aplica sin «revisar» (§5, V7) |
| R3 | pág. 24: caricia «-5 puntos la primera y segunda vez, acarreando descalificación si se hace una tercera vez»; pág. 29: igual | `SANCIONES["caricia"]`, `scoring.py:384-385` | sí |
| R4 | pág. 24 y 29: la caída «acarrea descalificación… desde que el caballo toca en el suelo con una parte de su cuerpo diferente a los cascos». Pág. 25: eliminación solo por maltrato, comportamiento o la 2.ª descalificación por cojera | `scoring.py:330-345`, `eliminated` siempre False; caída del caballo nueva (`detect_horse_fall`) | sí |
| R5 | Manual FEI 2025, p. 25: «a 'Firewall', i.e. by a mark that shall not exceed five (5)» | `scoring.py:25` `FIREWALL_RULE` = «criterio de juicio FEI…; no es un artículo del reglamento de ET»; catálogo: «Manual FEI… p. 25 (firewall)» | sí |
| R6 | Art. 19 (pág. 23): los cuatro cascos fuera; resistencia > 15 s «hacia adelante o paso atrás»; > 1 minuto tras la campana. Cap. III, 1 (pág. 26): «o la comienzan antes del toque de la campana» | `events.py:detect_out_of_arena`, `detect_resistance`, `start_delay`; «revisar» con margen y poca visibilidad | sí |
| R7 | pág. 25: «Arrear con la voz, chasquidos, -2 puntos cada vez» | `metrics/audio.py` (EXPERIMENTAL), a «revisar» sin restar. No está conectado a `session.py` (hay que extraer el WAV a mano) | sí, «preparado», como pide la ESPEC |

#### 2.2 Hojas de seniors (pág. 64–71)
- **Iniciados (pág. 64–65):**
  - los 19 ejercicios, letras y aires coinciden;
  - coeficiente 2 en 4, 5, 9, 10, 11, 12, 14, 15 y 17 (las directrices de la pág. 64 dan 1, 1, 1, 2, 2, 1, 1, 1, 2, 2, 2, 2 y la pág. 65, 1, 2, 2, 1, 2, 1, 1);
  - conjunto A–D ×2 y E ×1; 28·10 + 80 + 10 = **370 = «Máximo 370 Puntos»**; «Límite de Tiempo 7'30"» = 450 s;
  - «Los jinetes iniciados deben usar ambas manos» y la nota 2 a los cambios distintos del primero: los dos están;
  - el sentido de la ruta es coherente: `test_galope_trocado` exige que en 13 y 16 la mano del galope sea la contraria a la de la pista, y pasa;
  - las dudas están bien marcadas `pendiente de juez`: radio inicial de los decrecientes, «línea de ¾» y mano de la entrada.
- **Intermedia (pág. 66–68) y domados (pág. 69–71):**
  - 22 ejercicios de coeficiente 1 y A–E ×1 = 270; 8'00"; sin letras (la nota E incluye «diseño en reprise»), así que se analizan como sesión libre;
  - la hoja de intermedia dice «eliminación» por ir a una mano y el Art. 17 dice «descalificación»: está anotado;
  - domados solo aparece en el «Apartado B, concursos internacionales» (pág. 69); comprobado: no hay otra hoja de domados en el texto.

#### 2.3 TRAZABILIDAD.md: 12 filas al azar (semilla 20261127) y 8 más con cita externa
- **Cita correcta:**
  - Senior iniciados, Art. 17, 1.2;
  - `MANO_DERECHA_MAX_S` (Art. 19, pág. 23);
  - > 1 min tras la campana (pág. 23 y cap. III, 1, pág. 26);
  - paso atrás: ej. 6, pág. 64 (4 pasos), y FEI p. 14 («the steps are counted as each foreleg moves back»);
  - ej. 14 y 17 («línea de ¾»), bien como `pendiente de juez`;
  - seniors de 18 años (cap. II, 1.1, pág. 17: «que cumplan los 18 años a partir del 1 de enero del año en curso»; la fila dice «18 o más»: matiz menor);
  - pista de 40 × 20 (Art. 15, pág. 15);
  - escala de 0 a 10 con medios puntos (Anexo I, pág. 50; pág. 28);
  - alevines: 220 puntos y 4'30" (pág. 52);
  - juveniles «deben usar ambas manos» (pág. 56);
  - «Tercer error ELIMINACIÓN» en las hojas (pág. 52, 63, 65, 68 y 71);
  - intermedia y domados: 270 puntos.
- **Filas sin cita externa que comprobar:** `AVISO_COLAPSO_DEG`, `MANO_DERECHA_DELANTE_M`, `RECORRIDO_CENTRO_OTRA_LETRA_M`, `AVISO_CABEZA_CAIDA_DEG`, `CAIDA_CABALLO_RODILLA_M`, `GAIT_FALLO_PTS` y `CAIDA_DROP_M` son criterio ROCA y lo dicen.
  - Lo mismo pasa con 109 de los 124 umbrales: criterio ROCA sin calibrar con jueces. Es honesto, pero es mucho.
- **Mal:** la fila «Categoría por defecto» (TRAZABILIDAD.md:46) dice que `analyze` sin categoría usa alevines.
  - El código usa senior iniciados (`analysis.py:58`).
  - El comentario de `categorias.py:69-72` tampoco está al día.
  - Ver V6.

#### 2.4 Fuentes del catálogo: 20 frases comprobadas en el texto
- **Bien citadas:**
  - FEI p. 23 (posición del jinete): talón, tronco, manos juntas, codos y piernas;
  - FEI p. 3 (nariz algo por delante de la vertical) y p. 22 (nuca, el punto más alto);
  - FEI p. 14 (paso atrás: la desviación de la grupa es «serious fault»);
  - FEI p. 17 (cesión en diagonal «as nearly as possible parallel to the long sides»);
  - FEI p. 18 (travers, ~35°);
  - FEI p. 15 (esquina = ¼ de vuelta);
  - FEI p. 7 («without hurrying»);
  - USDF ALIGNMENT 2a, 2b y 2c (p. 1), HURRIED e IRREGULAR (p. 5), TEMPO (p. 10), ABOVE/AGAINST THE BIT (p. 1) y CROOKEDNESS 4 (p. 3);
  - reglamento, preámbulo p. 3 (mano derecha en domados), Art. 19 (pág. 23) y Art. 15 (pág. 15).
- **Imprecisas:**
  - `transicion_tarde` cita FEI p. 4 como «cuando la nariz llega a la letra». La regla general de esa página es «cuando el cuerpo del jinete está sobre el punto»; lo de la nariz solo vale si se llega en diagonal o en perpendicular;
  - `incurva_dentro` cita USDF CROOKEDNESS 2, que trata del eje frente a la línea (grupa fuera), no de la incurvación. La cita de FEI p. 15 sí vale.

### 3. ESPEC_AMATEUR §3.5, criterio a criterio

| Criterio | Medido | Cumple | Evidencia |
|---|---|---|---|
| Cada frase tiene un test sintético con su error inyectado, ≥ 90 % en ≤ 2,5 s (≤ 1,5 s en seguridad) | **Las que tienen test:** 10/10 en todos los casos; retardo máximo 2,4 s (`pierna_quieta`); en seguridad, `jinete_descolocado` 1,40 s, `suelta_derecha` 1,20 s y `cuidado_pista` 0,76 s. Con la hoja, en 3 semillas: cesión 1,64, travers 1,40, paso atrás corto 1,44 y torcido 1,44, círculo 1,06, cambio de pie 1,52, galope a la otra mano 2,04, transición tarde 2,31 y esquina 1,84 s. **Sin test propio, 12 frases:** `jinete_fuera`, `caballo_rapido`, `mantener_galope` (solo indirecto), `mantener_trote`, `vuelve_trote`, `vuelve_paso`, `mas_impulsion`, `mira_adelante`, `pierna_atras`, `pierna_cincha`, `acompana_cadera` y `muy_bien`. **`jinete_fuera`, medido por mí: 0/10 en ≤ 1,5 s; sale a 3,76 s** | **no** (V1, V3) | `test_coach_amateur.py`, `test_coach_hoja.py` (-s); `scratchpad/v4/fuera2.py` |
| 0 avisos falsos/min con el ideal de iniciados, con estados verdad y con la `Fusion` | Verdad, semillas 7, 8 y 9: 0. `Fusion` (6 cámaras): 0 correcciones y 6 anticipados. Con **4 cm** de ruido en los estados verdad, semillas 7, 11 y 23: 0,00/min en 5,6 min (lo medí yo; no hay test) | sí | `test_ideal_iniciados_sin_correcciones`, `test_ideal_iniciados_por_la_fusion`; `scratchpad/v4/medir35.py ruido4` |
| Trocado pedido sin «galope a la mano equivocada» | 0 `galope_mano` en el ideal; la mano sí se mide (`_lead_ctx`). Después del pase: 13 y 16 con `trocado` y `lead_ok`, sin `gait_faults` | sí | `test_trocado_pedido_sin_aviso`, `test_iniciados_trocado_pedido_no_es_error` |
| A dos manos nunca «Suelta la derecha»; a una mano, aviso a ≤ 1,5 s y descalificación solo > 3 s | Iniciados con la derecha a 5 cm de la izquierda todo el recorrido: 0. Domados: 10/10 a 1,20 s. Después del pase: 2,0 s no descalifica, 3,6 s sí y «por delante» sí | sí | `test_suelta_la_derecha_solo_a_una_mano`, `test_R1_*` |
| Refuerzo tras corregir; no se repite antes de 20 s | «Bien» 6,0 s después del aviso (corrige `tronco_atras`); con un segundo error a los 9 s, uno solo | sí | `test_refuerzo_tras_corregir` |
| Prioridad: con dos errores, el de más puntos | Círculo 2.º del ej. 9 de 18 m (2 pts) y tronco 15° atrás (3 pts): sale el tronco y el registro dice que el círculo perdió por «prioridad» | sí | `test_prioridad_por_puntos_recuperables` |
| Real del 12-11: sin None y ≤ 1 aviso/min sin justificar | 60–210 s: 0 avisos (test y `roca live`, en reprise y en libre); talón con dato el 0,6 % del tiempo. 273–293 s: 1 aviso dudoso (V5) | sí (con V5) | `test_coach_real.py`; §1 |

**Mutaciones** (`scratchpad/v4/mutar.py`, una copia del repositorio por mutación): **8/8 hacen fallar algún test.**

| Mutación | Test que falla |
|---|---|
| R1 en el análisis: `una_mano = True` | `test_R1_dos_manos_nunca_descalifica` |
| R1 en vivo: «Suelta la derecha» sin mirar las riendas | `test_suelta_la_derecha_solo_a_una_mano` |
| R2: sin `contar(errores)` | `test_R2_error_de_recorrido_penaliza_y_el_tercero_descalifica` |
| R3: sin límite de caricias | `test_R3_tercera_caricia_descalifica` |
| Trocado en vivo: se exige la mano de la pista | `test_ideal_iniciados_sin_correcciones` (`galope_mano` a 247,5 y 289,2 s) |
| Trocado en el análisis: ir trocado = error | `test_iniciados_ideal_sin_deducciones` |
| Prioridad: orden sin hoja también con hoja | `test_prioridad_por_puntos_recuperables` |
| Lo mismo y, además, la espera por puntos | el mismo |

### 4. ¿Se ha debilitado algún test antiguo?

No se ha quitado ningún `assert` ni se ha bajado ningún umbral, y no hay `skip` nuevos. Cambio por cambio:

- **`test_multiview.py`: `test_fall_eliminates…` pasa a `test_fall_disqualifies…`.** Es lo que dice el reglamento
  (Art. 19, pág. 24, y pág. 29: la caída descalifica). El test es más estricto que antes: pide `disqualified`, que no
  haya `eliminated` y que la regla cite «Art. 19». **Correcto.**
- **`categoria="alevines"` en `test_pipeline`, `test_multiview`, `test_video_pipeline`, `test_engine_3d` y
  `test_reglas`.** Los datos sintéticos de esos tests recorren la ruta de alevines. Sin la categoría, ahora se
  analizarían con la hoja de iniciados y no se encontraría la reprise. **Correcto.**
- **`test_engine_3d`:** la igualdad de `rep["cues"]` añade `"tipo": "aviso"`, un campo nuevo; no se quita nada.
- **`anticipar=False` en el mundo de alevines.** Antes de la ola 4 los anticipados venían desactivados por defecto,
  así que esto deja el comportamiento que estos tests medían. **Correcto.**
- **`riendas="desconocidas"` en el mundo de alevines (`test_coach.py:17`, `test_coach_amateur.py:21`).**
  - Antes de la ola 4 no había reglas de riendas en vivo, así que los `assert` antiguos protegen lo mismo que
    protegían.
  - Pero **el sintético de alevines monta a una mano**, y eso es incoherente con el reglamento: alevines va a dos
    manos (Art. 17, 6, «las mismas normas que senior iniciados»).
  - Medido (`medir35.py manos`): en el ideal de alevines la derecha está a **0,41 m** de la izquierda (p5 0,385,
    p95 0,431) y **13 cm más baja**, en el muslo. En el de iniciados, a 0,17 m y a la misma altura.
  - Con las reglas de su propia categoría (`Coach(categoria="alevines")`, a dos manos), el ideal de alevines da
    **14 avisos falsos en 4,2 min (3,3/min)**: 7 «Junta las manos» y 7 «Manos a la misma altura».
  - `riendas="desconocidas"` tapa esa incoherencia del mundo de prueba. No es un fallo del producto: las reglas de
    manos se prueban a dos manos en el mundo de iniciados.
  - Consecuencia: las 11 frases de `test_frase_con_error_inyectado` se miden sin las reglas de riendas activas. Ver V4.
- **`test_coach_real.py`:** endurecido (F10 de la ola 3). Exige `movement` None en todos los estados, ningún aviso de
  aire, ≤ 2 avisos y el talón con dato < 5 % del tiempo.

### 5. Fallos, de más a menos grave

**V1 (alta, seguridad). «Al centro de la silla» retrasa el aviso de caída de 1,6 s a 3,8 s.** Dueño: `roca-avisos`.
- `roca/live/coach.py:361` (frase nueva `jinete_descolocado`, de seguridad) y `coach.py:316` (`jinete_fuera`):
  - cuando el jinete cae, el desplazamiento lateral pasa el umbral antes que la caída;
  - sale «Al centro de la silla» a 1,2 s;
  - «Atención: jinete fuera del caballo» espera a que termine de sonar la frase anterior (`coach.py:911-913`, `speech_s` = 2,2 s) y sale a **3,76 s**, en las 10 pruebas.
- Sin `jinete_descolocado` en el catálogo, la caída se avisa a 1,56 s (también un poco por encima de 1,5 s).
- Entre dos avisos de seguridad no hay orden de gravedad: la clasificación (`coach.py:929-933`) desempata por el
  exceso sobre el umbral.
- Cómo reproducirlo: `.venv-dlc/bin/python scratchpad/v4/fuera2.py` (inyecta 1,6 m de lado y 1,2 m de bajada en 0,3 s, con
  `detection()` de `test_coach_amateur`).
- Arreglo sugerido:
  - orden de gravedad dentro de la seguridad: `jinete_fuera` > `caballo_rapido` > `cuidado_pista` > `suelta_derecha` > `jinete_descolocado`;
  - que un aviso de seguridad más grave no espere a que termine uno menos grave (que lo corte o que se salte `last_speech_s`);
  - callar `jinete_descolocado` cuando `jinete_fuera` está activo;
  - añadir el test de `jinete_fuera` y el de `caballo_rapido` (≤ 1,5 s).

**V2 (media). `run_live --categoria` ofrece categorías sin hoja y el análisis 3D revienta.** Dueños: `roca-integrador`
(`run_live.py:81`, `choices=sorted(CATEGORIAS)`) y `roca-reglas` (`analysis.py:59`, `_hoja(cat.hoja)`).
- infantiles, juveniles, jovenes_jinetes y potros_4 tienen `digitalizada=False` y su hoja no existe.
- `run_session` solo recoge `RuntimeError("Ejercicio…")` y `ValueError` (`session.py:290-301`), así que el `KeyError`
  sube y en modo cámaras no queda informe.
- Cómo reproducirlo: `run_session({"work_dir": "/nonexistent", "categoria": "infantiles"})` con la reconstrucción falsa
  de `test_engine_3d` → `KeyError: "Hoja desconocida: 'infantiles'"`. Lo mismo con `analyze(..., categoria=c)`.
- Arreglo sugerido: o `choices` solo con las categorías digitalizadas, o que `analyze` trate una categoría sin hoja
  como sesión libre (como intermedia y domados). Y un test.

**V3 (media). 12 de las 51 frases no tienen test con su error inyectado** (ESPEC_AMATEUR §3.5: «cada frase»).
Dueño: `roca-avisos`.
- Faltan `jinete_fuera`, `caballo_rapido`, `mantener_trote`, `vuelve_trote`, `vuelve_paso`, `mas_impulsion`,
  `mira_adelante`, `pierna_atras`, `pierna_cincha`, `acompana_cadera` y `muy_bien`.
- `mantener_galope` solo se prueba de forma indirecta: el demo de alevines pide un aviso de aire en 155–158 s.
- V1 habría salido con el test de `jinete_fuera`.
- Cómo comprobarlo: buscar `"<clave>"` en `tests/live/*.py`.
- Arreglo sugerido: un caso en `CASES` (o `_check`) por frase, con el retardo máximo de la ESPEC.

**V4 (media-baja). El sintético de alevines monta a una mano, contra el Art. 17, 6.** Dueños: `roca-reglas`
(`synth.py`, perfiles de `protocol.py`/`hojas/alevines.py`) y `roca-avisos` (los tests).
- `synth.py:355` solo pone las dos manos sobre la cruz con `dos_manos=True`, y los perfiles de alevines no lo llevan.
- Los tests lo compensan con `riendas="desconocidas"`: 14 avisos falsos de manos en el ideal si no (§4).
- Cómo reproducirlo: `scratchpad/v4/medir35.py manos alev_dos`.
- Arreglo sugerido:
  - `dos_manos: True` en los perfiles de alevines; si cambia la nota antigua, ajustar con justificación en
    `TRAZABILIDAD.md`;
  - quitar `riendas="desconocidas"` de los tests, o dejarlo escrito en TRAZABILIDAD como limitación del mundo de
    prueba.

**V5 (baja-media). «Endereza, grupa en la línea» en real, dudoso.** Dueño: `roca-avisos`.
- Sale a 277,6 s en el humo de 273–293 s, con `body_dev` 19° (umbral 6,6°) al paso.
- `horse_xy` = (21,5, 11,2): **1,2 m fuera de la pista**.
- 0,8 s después empieza el giro de la esquina (el rumbo pasa de 60° a −80° entre 278,2 y 279,4 s).
- En los fotogramas de 276,6, 277,6 y 278,6 s (las dos cámaras, `scratchpad/v4/humo_CAM_*.jpg`) el caballo está a
  más de 30 m, junto a la pared del fondo y casi paralelo a ella: no se puede confirmar un desvío de 19°.
- Es la primera vez que esta regla nueva sale con datos reales.
- Arreglo sugerido:
  - exigir la cruz y la grupa trianguladas (no `tronco_3d`) y `horse_xy` dentro de la pista con margen;
  - no juzgar a menos de 4–5 m de una esquina (`arena`);
  - ≥ 2 s seguidos en recta;
  - calibrar el umbral de 6° con caballos reales.

**V6 (baja). Documentos.**
- Dueño: `roca-reglas`.
  - `docs/reglas/TRAZABILIDAD.md:46` y `roca/reglas/categorias.py:70-73` dicen que `analyze` sin categoría usa
    alevines; el código usa senior iniciados.
- Dueño: `roca-avisos`.
  - `catalog.py` `transicion_tarde`: la cita de FEI p. 4 es imprecisa (ver §2.4).
  - `incurva_dentro`: la cita USDF CROOKEDNESS 2 no corresponde.
- Dueño: el orquestador.
  - `TAREAS.md` no tiene fila para `roca-reglas`.
  - `estado.py` no cuenta los tests de la ola 4.

**V7 (baja, riesgo). Los errores de recorrido se aplican automáticamente.** Dueño: `roca-reglas`.
- Restan −5 y el tercero descalifica (`scoring.py:41-66`, `:182`), sin «revisar», a partir de umbrales de criterio
  ROCA (giro < 270°, centro a > 4 m, vueltas contadas).
- Con 2 cámaras bajas (triangulación media del 18 % en real), un 3D malo puede convertir una figura correcta en «figura
  no realizada».
- No se ha podido probar con una reprise real.
- Arreglo sugerido: «revisar» en vez de restar cuando la cobertura 3D del ejercicio sea baja.

**V8 (informativo).**
- `plan.write_summary` escribe `work/resumen_sesion.json` dentro de `sesiones/<sesión>/work/` cuando se genera un
  informe real. Son datos derivados y no pisa nada, pero no es `live_*`.
- `find_history` recorre con `rglob` todo `sesiones/` (2,6 GB) en cada informe con nombres de jinete y caballo.

**Seguridad del diff (pedida por el orquestador).** Revisé el diff completo frente a HEAD y los 18 ficheros nuevos
(10.560 líneas). Sin hallazgos:
- no hay `subprocess`, `os.system`, `eval`/`exec`, sockets, `urllib` ni `requests`;
- no hay URLs nuevas en el código;
- no hay instrucciones incrustadas en textos ni en docstrings;
- no hay rutas absolutas en `roca/` ni en `tests/`.

Las escrituras van a:
- `<salida>/linea_base.json` y `grabacion/work/` (`run_live.py:190-200`);
- `work/resumen_sesion.json` (`plan.py`);
- `tmp_path` en los tests.

Las lecturas son `json.loads` de ficheros locales, sin `pickle`. Lo único dinámico es un `__import__` fijo de
`roca.reglas.hojas.senior_iniciados` en `tests/live/mundo_hoja.py:33`. En `app.js`, el HTML del plan pasa por
`esc()`. `docs/producto/informe_avances_2026-11.html` (nuevo, fuera de la ola 4) no tiene scripts ni URLs externas.

### 6. Riesgos para la prueba en la pista

- **Cámaras.**
  - Con el montaje del 12-11 (2 móviles bajos), ROCA casi no habla: 0 avisos en 150 s, en reprise y en libre, y 1 en
    20 s en el humo.
  - La línea base del caballo no se aprende (pocos datos de aire estable), así que «prisa» y «falta de actividad»
    no saldrán.
  - Hace falta el montaje de la ESPEC §4.7 (cámaras a ≥ 2,5–3 m, repartidas) para que la ola 4 aporte algo.
  - `horse_xy` sale hasta 1,2 m fuera de la pista: con ese error, «Cuidado, la pista» puede saltar en falso junto a
    la valla, aunque hoy no ha salido.
  - Ni las cámaras físicas ni RTSP se han probado todavía.
- **Luz.** Igual que en la ola 3: lona clara y contraluces, triangulación media del 18–24 %.
- **Red.**
  - El informe web carga three.js desde jsDelivr (`web/index.html:109-110`, de antes de la fábrica). Sin internet en
    la pista, el visor 3D no se ve.
  - `WebSpeaker` sigue sin probarse en un móvil.
- **Audio.**
  - V1: la caída se avisa a 3,8 s. Con un auricular Bluetooth hay que sumar 0,1–0,3 s.
  - Las frases de seguridad se pisan entre ellas en vez de cortarse.
  - R7 (chasquidos) no está conectado a la grabación.
- **Licencias.**
  - El caballo por defecto, en vivo y en el 3D de después, sigue siendo SuperAnimal (`solo_prototipo`, no
    comercial). Vale para la prueba, no para el producto.
  - No hay dependencias nuevas: `scipy.ndimage`/`signal` y `wave` ya estaban.
  - Los textos del reglamento, del manual FEI y del glosario USDF siguen fuera de git (`docs/documentacionDOMA/`).
- **Detector.** En el modo cámaras, onnxruntime/CoreML registró 79 errores `ExecuteKernel` (13 y 4 en las
  reproducciones). El rendimiento no bajó (26,7 / 27,0 Hz) y el repliegue de F7 los absorbe, pero conviene vigilarlo.

### 7. Estado por módulo (ola 4)

| Módulo | Estado | Motivo |
|---|---|---|
| captura, detector, fusión, voz | verificado | Sin cambios en la ola 4; bench igual |
| avisos (`roca-avisos`) | **falla** | V1 (seguridad: caída a 3,8 s), V3 (12 frases sin test) y V5. Lo demás de §3.5 se cumple y las mutaciones se detectan |
| integración (`roca-integrador`) | **falla** | V2 (categoría sin hoja → el 3D revienta). Funciona de punta a punta: reproducción, demo, cámaras con `--esperar-3d`, informe sin errores de JS y plan de entrenamiento |
| reglas (`roca-reglas`, sin fila en TAREAS) | verificado con observaciones | R1–R7 y las hojas coinciden con los PDFs. V4, V6 y V7 son menores |

---

### Anexo: olas 1–3 (resumen del informe del 26-11)

- **Ola 3, ciclo 2: APTO con condiciones.**
- **ESPEC §3:** se cumplía entero:
  - 36 Hz por cámara;
  - imagen→estado p95 ≤ 250 ms en real;
  - `Fusion` 2,5 ms;
  - MPJPE causal 4,12 cm;
  - 0 avisos falsos/min en el ideal;
  - tronco a 1,36 s.
- **Fallos de entonces y su estado en la ola 4:**
  - F10: tests débiles; resuelto con `test_coach_real` endurecido y el test de F8;
  - F11: informe con una reconstrucción vacía; resuelto con el informe mínimo;
  - F12: tronco en el límite; resuelto: ≥ 70 % de datos y nada en curva;
  - F13: menores; la deriva se mide ahora por ajuste.
- **Riesgos que siguen:** cámaras físicas sin probar, retardo sensor→PC sin medir, montaje bajo del 12-11 y
  SuperAnimal por defecto.
