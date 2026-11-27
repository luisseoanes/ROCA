> **Nota (27-11-2026):** después de esta verificación se reorganizó el repositorio. Las rutas `roca/<módulo>.py` que
> se citan aquí están ahora en `roca/core/`, `roca/offline/` o `roca/data/`, y los documentos en `docs/producto/`,
> `docs/tecnico/` y `docs/campo/`. Este informe se deja tal como se escribió.

# Verificación del modo en vivo (ola 3, ciclo 2)

**Fecha:** 26-11-2026 · **Verificador:** `roca-verificador`

**Resumen: APTO para probar en la pista**, con condiciones: cámaras a 2,5–3 m o más, y SuperAnimal solo como
prototipo. Los fallos graves del ciclo 1 (F1 y F2) están resueltos **en el comportamiento**. Las pruebas con el vídeo
real dan 0 avisos sin datos y 0 avisos de reprise en la clase libre, y el 3D se guarda siempre. Quedan tres
pendientes que no bloquean la prueba:
- **F10.** Los tests nuevos de avisos son débiles: con F1 y F4 deshechos siguen 12/12 en verde.
- **F11.** El informe de después revienta si la reconstrucción sale vacía.
- **F12.** «Hombros sobre la cadera» a 180,4 s es un aviso al límite que no se puede comprobar en el vídeo.

---

## 1. Lo que se ha ejecutado (salidas reales)

| Comando | Resultado |
|---|---|
| `.venv-dlc/bin/python scripts/fabrica/estado.py` | 6 módulos `listo`: captura 6/0/0, detector 4/0/0, fusión 9/0/0, avisos 9/0/0, voz 5/0/0, integración 3/0/0; suite antigua 38/0/0; bench.json: sí. `estado.py` solo cuenta los tests originales de cada módulo, no los ficheros nuevos |
| `.venv-dlc/bin/python -m pytest tests -q` | **95 passed**, 2 avisos de DeepLabCut, 88,4 s. Coincide con lo que declara el integrador |
| `.venv-dlc/bin/python -m pytest tests/live -q -s` | **57 passed** en 79 s. Las salidas, en la tabla §2 |
| `.venv-dlc/bin/python scripts/fabrica/bench_live.py --salida <tmp>/bench.json` | 2 cámaras en paralelo: 36,2 / 36,8 Hz. Caballo: 18,1 / 18,4 Hz. Inferencia p50 26,0 ms, p95 42,3 ms. 1 cámara: 44,5 Hz. Calidad: jinete 150/150 a 0,39 / 0,50 px, caballo 150/150 a 1,66 / 2,51 px. Carga media de la máquina: 2,6 al empezar y 3,4 al acabar. Se escribió en `<tmp>` para no pisar `docs/fabrica/bench.json` |

Los scripts del verificador están en el directorio temporal de la sesión, no en el repositorio:
- `c2/mutar.py`: deshace un arreglo en una copia del repositorio y pasa los tests;
- `c2/cache_coach.py`: `Fusion` y `Coach` sobre las detecciones en caché, de forma determinista, con y sin reprise;
- `c2/strip3.py`: tiras de fotogramas;
- `fusion_coach.py`, `frames.py` y `fusion_antes_F3.py`, del ciclo 1.

## 2. ESPEC §3, fila por fila

| Criterio (mínimo) | Medido | Cumple | Evidencia |
|---|---|---|---|
| ≥ 8 Hz por cámara, 2 cámaras 1080p | Bench: 36,2 / 36,8 Hz. Test: 37,0 / 36,2 Hz. En vivo con vídeo real: 28,9 / 29,7 Hz (273–293 s), 23,5 / 21,7 Hz (60–210 s), 26,3 / 25,2 Hz (modo cámaras) | sí (meta 15: sí) | `bench_live.py`; `test_velocidad_dos_camaras_en_paralelo`; `run_live.py` |
| 18 puntos del jinete en cada frame procesado | Jinete en 150/150 frames de las dos cámaras (bench). El detector no ha cambiado desde el ciclo 1 salvo F7, que solo toca el repliegue a CPU; sigue valiendo la medida del ciclo 1 (93–95 % de frames con los 18 puntos cuando el jinete se ve) | sí, con el mismo matiz | `bench_live.py` |
| Caballo actualizado ≥ 3 Hz por cámara | 18,1 / 18,4 Hz | sí (meta 8: sí) | `bench_live.py` |
| Imagen → LiveState p95 ≤ 400 ms | Sintético 111 ms. Real 273–293 s: 99 ms (máx. 364). Real 60–210 s: 238 y 237 ms. Modo cámaras: 189 ms | sí (meta 200: no siempre) | `test_de_punta_a_punta_sintetico`; `run_live.py`. No incluye el retardo sensor→PC de una cámara real (R1) |
| Imagen → inicio de la voz p95 ≤ 1,5 s | No medido con audio real. Imagen→aviso: 90 ms (sintético). F8 ya no deja hueco: la estimación `speech_s` frente a la duración real (arranque de `say` de 0,45 s + audio medido) es de 2,18 s frente a ~1,7 s en «Hombros sobre la cadera», de 2,89 frente a 2,66 en «Mantén el trote, activa la pierna» y de 2,54 frente a ~2,79 en «Atención: jinete fuera del caballo». El peor caso que queda es esperar ~0,25 s en la cola, así que imagen→sonido sale en ≈ 0,8 s | sí, **estimado** | `say -o` + `afinfo`; `coach.speech_s` |
| `Fusion.update` 6 cámaras ≤ 10 ms | p50 2,51 ms, p95 2,59 ms (media 2,35 ms en el test) | sí (meta 3: sí) | `test_precision_y_cobertura_6_camaras`; `fusion_coach.py` |
| MPJPE causal ≤ 4,5 cm | 4,12 cm | sí (meta 4,0: no) | el mismo |
| Cobertura 3D ≥ 97 % | 100,0 % | sí | el mismo |
| Caballo con una cámara ≤ 0,5 m | cám. 4: 0,17 m en el 91 % de los frames; cám. 0: 0,32 m en el 100 % | sí | `test_una_sola_camara_da_posicion_en_pista` |
| Avisos falsos con `IDEAL_PROFILE` ≤ 1/min | Estados verdad: 0/min. `Fusion` real: 0/min | sí (meta 0,3: sí) | `test_sin_avisos_falsos_en_recorrido_ideal`; `fusion_coach.py` |
| Tronco 15° atrás 3 s, aviso ≤ 2,5 s | 1,36 s | sí (meta 1,5: sí) | `test_detecta_tronco_atras` |
| Separación ≥ 4 s, salvo seguridad y aire (≥ 1,5 s) | `Fusion` a 25 Hz: mínimo de 4,52 s entre todos. A 12,5 Hz: 3,44 s entre todos y 4,56 s entre los de figura y postura. Cooldowns respetados | sí | `test_avisos_con_errores_reales_del_demo`; `fusion_coach.py` |
| Ruptura del galope del ej. 8 (155,2–158,1 s), también por `Fusion` | «mantener_galope» a 157,40 s (25 Hz) y a 157,44 s (12,5 Hz) | sí | `fusion_coach.py` |

**Todas las filas de §3 se cumplen.**

## 3. ¿Están resueltos F1–F8? (reproducidos con los escenarios del ciclo 1)

| Fallo | Estado | Evidencia |
|---|---|---|
| **F1.** Avisos de aire sin datos; reprise «encontrada» en una clase libre | **Resuelto** | `run_live.py --replay --desde 60 --durante 150 --voz none --sin-3d`: **0 avisos** (antes 8), `ejercicio` None en los 4013 estados (el `RepriseTracker` ya no se engancha). Con `--sin-reprise`: 0 avisos. Determinista (`cache_coach.py`): 1 aviso, `tronco_atras` a 180,3 s, con y sin reprise. Al deshacer los arreglos del Coach y del tracker vuelven `vuelve_trote` a 93,2 s y 108,2 s, en el «ejercicio 1» de una clase libre: el arreglo es el que lo corrige |
| **F2.** El 3D de después falla fuera de la reprise | **Resuelto en parte** | `reconstruction.npz` se guarda siempre (comprobado). La degradación a sesión libre la probó el integrador con 25 s. Pero con 12 s de grabación (el escenario del ciclo 1) la reconstrucción sale vacía, `analyze` lanza `ValueError` y **no hay informe**: ver F11 |
| **F3.** Sin velocidad ni aire con una cámara baja | **Resuelto** | 273–293 s: velocidad finita en todo el tramo de 281–286 s, cuando solo ve el iPhone (1,4–2,0 m/s, `cascos_1cam`). Antes era None y el Coach pasaba a `halt`. Los 5 tests nuevos **fallan los 5** con `fusion_antes_F3.py` (comprobado en una copia del repositorio) |
| **F4.** Talón y mano no fiables | **Resuelto** | En real, el talón solo tiene dato el 0,1–0,6 % del tiempo y la mano el 0 %. Los 3 «Talón abajo» del ciclo 1 desaparecen y 273–293 s pasa de 1 aviso («Talón abajo», 279,6 s) a 0. Al deshacer F4 + F1 salen 7 avisos (3 «Talón abajo» con −5° a −16°) |
| **F5.** Deriva por fps nominales | **Resuelto** (con ficheros) | Modo cámaras, 12 s: fps medidos 30,05 / 30,03, deriva −18 / −10 ms → remuestreo automático en 3 s; `session.json` con `*_cfr.mp4` y `offset_frames` 0. Tests de `test_sources_grabacion.py` correctos. Sin probar con cámaras físicas (R1) |
| **F6.** `src._recorder` | **Resuelto** | `run_live.py:355` usa `set_recorder` |
| **F7.** Carrera en el repliegue de YOLOX | **Resuelto** | `detect.py:118-130`: copia de CPU bajo `_MODELS_LOCK`; nunca toca `m.session`. `test_detect_hilos.py`: 2/2 |
| **F8.** Voz pisada | **Resuelto** | ver la fila de §3; no hay test (F10) |

### 3.1 ¿Son fuertes los tests nuevos? (mutaciones en una copia del repositorio)

| Arreglo deshecho | `test_coach.py` + `test_coach_real.py` |
|---|---|
| F1 en el Coach (`GAIT_STALE_S` infinito, `measured = True`) | **12/12 en verde** |
| F1 en el tracker (cualquier `horse_xy`, sin límite de saltos, de ruta ni de confirmación) | **12/12 en verde** |
| Los dos a la vez: vuelven `vuelve_trote` ×2 en la clase libre | **12/12 en verde** |
| Los dos + quitar el filtro de None en la evidencia | 1 falla (`test_real_sin_none_en_la_evidencia`) |
| F4 (fiabilidad por segmento, rango del talón, `triang`) | **12/12 en verde** |
| F1 + F4: 7 avisos en 150 s de clase libre | **12/12 en verde** |
| F8 (`last_speech_s = 0`) | **12/12 en verde** |

- **Fusión** (5/5 fallan con el código anterior), **captura** (API nueva, los tests comprueban fps, deriva y
  remuestreo frame a frame), **detector** (barrera que fuerza la carrera) e **integrador** (`test_engine_3d`: npz,
  sesión libre y reprise con nota) tienen tests que protegen su arreglo.
- **Avisos no**:
  - `test_real_sin_none_en_la_evidencia` no prueba nada, porque el propio Coach borra los None de la evidencia
    (`coach.py:398`);
  - `test_real_sin_avisos_de_aire_sin_cobertura` y `test_real_avisos_respaldados` aceptan los avisos de aire de la
    clase libre;
  - el test que añadió el orquestador, `test_no_avisa_de_aire_con_datos_caducados`, empieza a mitad de la reprise
    con un tracker nuevo que nunca llega a saber el ejercicio, así que las reglas de aire no pueden dispararse ni
    con el código antiguo.
- Ver F10.

### 3.2 Tests de aceptación originales: ¿se ha debilitado alguno?

- `tests/live/` sigue sin commit, así que no hay `git diff`. Desde el ciclo 1 solo ha cambiado `test_coach.py`
  (22:52).
- Su contenido es el que se describió en el ciclo 1, más los dos tests del orquestador al final: mismos umbrales
  (≤ 1 aviso/min, ≤ 2,5 s, ≥ 4 s, ≥ 1,5 s, ruptura del ej. 8, cooldowns). No se ha quitado ningún assert.
- `conftest.py`, `test_fusion.py`, `test_voice.py`, `test_engine.py`, `test_contracts.py`, `test_sources.py` y
  `test_detect.py` tienen las mismas fechas que en el ciclo 1.
- **No se ha debilitado nada.**

### 3.3 Cambios del integrador en el código previo del usuario

- `roca/session.py`:
  - lo nuevo es aditivo: `save_reconstruction`, `run_session(save_npz=)`, el `try/except RuntimeError` que solo
    captura los mensajes que empiezan por «Ejercicio» y `work_dir` en la salida;
  - el camino de la reprise no cambia;
  - el resto del diff (`detect_guided_cached`, `smoother`, `dists`, `per_cam_frames`) es trabajo previo del usuario
    sin commit.
- `scripts/run_video.py`: una línea (`save_npz=`). La rama `--solo-3d` sigue con su propio `np.savez_compressed`,
  que duplica `save_reconstruction` (menor).
- `roca/report.py`: `load_cues`, `find_cues`, `cues=` y la marca `free` en `meta`. Aditivo.
- `web/app.js`:
  - `CUES`/`.cue-marks` y el aviso «Sesión libre: sin nota»;
  - `fmt(null)` da «—»;
  - pero `movs.filter((m) => m.note < 6)` (`app.js:465`) cuenta el ejercicio libre como «por debajo de 6»
    (`null < 6` es `true`), como ya anotó el integrador.
- **El carril de después no empeora**:
  - `test_session_end_to_end` (reprise sintética completa, nota a < 2 puntos de la verdad) y
    `test_reprise_completa_sigue_con_nota` pasan;
  - `roca/free_session.py` reutiliza `roca.metrics` y los ayudantes de `analysis.py`, sin copiar código.

## 4. Prueba de humo real y preguntas abiertas

### 4.1 `run_live.py sesiones/pista_2026-11-12/session.json --replay --desde 273 --durante 20 --voz none --sin-3d`

- 596 estados en 20,0 s, **0 avisos** (en el ciclo 1, 1 «Talón abajo» no verificable). 28,9 / 29,7 Hz.
- 561 instantes completos y 35 parciales.
- Imagen→estado: p50 58 ms, p95 99 ms, máx. 364 ms. Fusión p95 1,5 ms.
- Sin errores del detector ni hilos colgados.
- `live_log`:
  - 274–277 s: `cruz_3d`/`tronco_3d` con σ de 3–6 cm;
  - 278–286 s: `cascos_1cam`, velocidad de 1,4–2,5 m/s;
  - 286 s en adelante: `prediccion` y, después, nada.
- El aire de la ventana casi siempre es None: `gait_freq_hz` es None en todo el tramo y la velocidad, de
  1,7–2,1 m/s, cae en la frontera entre paso y trote. En 275–277 s el caballo trota (fotogramas del ciclo 1) y el
  motor no afirma nada: calla en vez de equivocarse, que es lo correcto, pero **en este montaje el aire casi no se
  estima** (medido el 18 % de los estados en 60–210 s).
- `horse_xy` llega a y = 12,5–13,2 m, fuera de la pista de 20 m (±10 m). Es la posición de una sola cámara baja,
  con su error geométrico (R1/§4.7).

### 4.2 60–210 s, con reprise y con `--sin-reprise`

| | Hz | imagen→estado p95 | Avisos | Aire medido |
|---|---|---|---|---|
| con reprise | 23,5 / 21,7 | 238 ms | **0** | 18,2 % |
| `--sin-reprise` | 24,1 / 21,1 | 237 ms | **0** | — |

El integrador obtuvo 1 aviso (180,4 s) con reprise y 0 sin ella. Yo, 0 en los dos casos.

### 4.3 Pregunta: «Hombros sobre la cadera» a 180,4 s. ¿Se ve en el vídeo? ¿Por qué no sale con `--sin-reprise`?

- **No depende de la reprise.**
  - Con las detecciones en caché (determinista) sale igual con y sin reprise: 180,3 s, −9,9°, `activo_s` 1,0.
  - Sale también con el 80 % de los estados: −12,4°, `activo_s` 1,0.
  - Las reglas de postura no miran la reprise (`coach.py:189-200`).
- **El motivo es que el aviso está en el límite.**
  - La regla se activa a 179,3 s y **justo** a 1,0 s de persistencia, el tronco deja de ser fiable (180,4 s).
  - En mis dos ejecuciones en vivo, la regla arranca a 179,3 s y el dato pasa a «no fiable» a 179,87–179,9 s,
    antes de cumplir la persistencia.
  - En vivo, qué frames se procesan cambia de una ejecución a otra, y eso decide si sale o no: es azar, no la opción.
- **En el vídeo no se puede confirmar.** Tiras de fotogramas de 179,2 a 180,55 s cada 0,15 s, en las dos cámaras:
  - el caballo galopa en una curva, a ~4,5 m/s;
  - el jinete se ve **más o menos vertical**, quizá algo detrás de la vertical en algunas fases del tranco;
  - no se aprecian los −10° a −13° sostenidos que mide el motor; sería compatible con el balanceo normal del
    galope y con el rumbo cambiante de la curva (el tronco se mide en la dirección de avance).
- **Conclusión:** es un aviso no verificable y dudoso, y además se dispara por azar. Ver F12.

### 4.4 Pregunta: ¿la caída de 38 a 31 Hz del detector era la carga de la máquina?

**Sí.** `test_velocidad_dos_camaras_en_paralelo`, en la misma máquina y uno detrás de otro:

| Condición | Hz por cámara |
|---|---|
| en reposo (carga 1,4) | **38,2 / 39,0** |
| con 4 procesos de numpy en marcha | **27,5 / 27,1** |

- El bench de este ciclo (carga 2,6–3,4) da 36,2 / 36,8 Hz, y el test dentro de la suite, 37,0 / 36,2 Hz.
- F7 solo actúa cuando hay excepciones y no añade coste en el camino normal: en reposo el detector rinde lo mismo
  que antes de F7 (37,8 / 38,5 Hz en `bench.json` de las 22:07).

### 4.5 Modo cámaras con ficheros (escenario del ciclo 1)

Orden:
`run_live.py --camaras <IPHONE.mp4> <SAMSUNG.mp4> --calib <2 json> --voz none --sin-reprise --max-s 12 --esperar-3d`.

- Grabación: 361 / 361 frames, 0 descartados, remuestreo automático. Imagen→estado p95 189 ms.
- **3D con PROBLEMAS (código 1)**:
  - la reconstrucción se guarda, pero vacía (cobertura 0 %: en los primeros 12 s el caballo apenas se ve, con
    detecciones en el 1–19 % de los frames);
  - `analyze` revienta con `ValueError: array must not contain infs or NaNs` (`kinematics.horse_frame` → `savgol`);
  - no hay informe.
  - Ver F11.
- **Observación:**
  - con ficheros usados como cámaras, la marca `t` es la de lectura, no la del contenido, y el remuestreo por `t`
    desalinea las cámaras unos 4 frames (el frame 200 del `_cfr` sale del frame 198 de un vídeo y del 202 del otro);
  - con los mp4 sin remuestrear, la cobertura 3D es del 4 %, frente al 0 % con los remuestreados;
  - es un artefacto de la prueba con ficheros, no de cámaras reales, pero recuerda que el remuestreo solo es tan
    bueno como el `t` de captura (R1);
  - además, `needs_resample` salta con una deriva de 18 ms en 12 s (umbral de medio frame, entre el primer frame y
    el último), así que en la práctica `auto` remuestreará casi siempre.

## 5. Fallos, de más a menos grave

**F10 (media). Los tests de avisos no protegen F1, F4 ni F8.** Dueños: `roca-avisos` (`test_coach_real.py`) y el
orquestador (los dos tests que añadió a `test_coach.py`).
- `tests/live/test_coach_real.py:67-72` comprueba que no haya None en la evidencia, pero `roca/live/coach.py:398`
  los borra antes. Ese test no puede fallar.
- `tests/live/test_coach.py:121-134` (`test_no_avisa_de_aire_con_datos_caducados`) empieza en
  `find_stable_segment(... "canter")` con un `Coach` nuevo: el tracker nunca sabe el ejercicio y las reglas de aire
  no pueden dispararse, con o sin el arreglo.
- Cómo reproducirlo: `c2/mutar.py F1_sin_evid tests/live/test_coach.py tests/live/test_coach_real.py` (y también
  `F4` y `F8`) en una copia del repositorio. Da 12/12 en verde, con `vuelve_trote` ×2 (y 7 avisos con F1 + F4) en
  la clase libre.
- Arreglo sugerido:
  - en `test_coach_real`: que ningún estado tenga `movement` distinto de None (la sesión del 12-11 no es la
    reprise); que no haya ningún aviso de aire; un máximo de avisos (≤ 2 en 150 s); que los avisos de aire lleven
    `velocidad_ms` y `frecuencia_hz`; que el talón tenga dato menos del 5 % del tiempo;
  - en el test del orquestador: recorrer el demo desde el frame 0 (para que el tracker se enganche) y cortar los
    datos a mitad de la ruptura del ej. 8, o inyectar `m["gait"] = None` con `self.gait = "canter"` y un
    `movement` conocido;
  - un test de F8: dos candidatos seguidos, el segundo a < `speech_s` del primero, que no salga hasta que acabe la
    frase.

**F11 (media). El informe de después revienta con una reconstrucción vacía o casi vacía.** Dueño:
`roca-integrador`.
- `roca/session.py:276-289` solo degrada ante un `RuntimeError` que empiece por «Ejercicio». Con la cobertura al
  0 %, `analyze` lanza `ValueError` en `roca/metrics/kinematics.py:32` (`savgol_filter` con NaN).
  `scripts/run_live.py:399-415` lo anota como «3D con PROBLEMAS», pero no hay informe.
- Cómo reproducirlo: §4.5 (`--max-s 12` desde el principio de la sesión del 12-11).
- Arreglo sugerido: si la cobertura del caballo es menor que un mínimo (p. ej. < 10 % de frames con la cruz), o si
  `analyze_free` también falla, escribir un informe mínimo («sin datos 3D suficientes») con la línea de tiempo y los
  avisos. Y que `check_3d` diga el motivo (la última línea de `run_video.log`). En la clase real, de varios minutos,
  es poco probable; en una prueba corta o con las cámaras mal orientadas, no.
- Cosmético, del mismo dueño: `web/app.js:465` cuenta el ejercicio de la sesión libre entre los de «por debajo
  de 6».

**F12 (baja-media). `tronco_atras` en el límite y no verificable.** Dueño: `roca-avisos`.
- `coach.py:339-346` emite en cuanto `t - t_on ≥ persist_s`, aunque el dato vaya a dejar de ser fiable en el paso
  siguiente. Dentro de la persistencia, la regla tolera huecos (en `dato_no_fiable` se cierra, pero el promedio de
  0,6 s de `LiveMetrics` se forma con pocos estados triangulados: tronco con 50–68 % de puntos triangulados).
- En real, el único aviso del tramo 60–210 s sale o no según la ejecución, y en el vídeo no se ve con claridad.
- Arreglo sugerido:
  - exigir en la persistencia una fracción mínima de estados con la métrica fiable (p. ej. ≥ 70 % del último
    `persist_s`);
  - con el caballo en curva (|giro| > 30°/s), no avisar del tronco atrás/adelante, porque el rumbo instantáneo
    sesga el ángulo;
  - calibrar el umbral con jinetes reales.

**F13 (baja). Menores.**
- `scripts/run_video.py:39-40` duplica `save_reconstruction`.
- `Recorder.stats` (`sources.py`): el umbral de deriva (medio frame, primer frame contra el último) hace que
  `--remuestrear auto` remuestree casi siempre (3 s por cámara y por minuto de vídeo, aproximadamente).
- Del ciclo 1 siguen:
  - `print` en `voice.py:196` y `:302` (aceptable);
  - `_canter_speeds` sin límite (irrelevante);
  - `pending` (máx. 64) descarta en silencio;
  - `WebSpeaker._busy` se lee sin cerrojo.
- Sin hallazgos en:
  - colas sin límite (todas acotadas);
  - retraso acumulado (`next_tick` no recupera);
  - rutas absolutas (ninguna en `roca/live`, `run_live.py` ni `tests/live`, salvo `"/nonexistent"` como `work_dir`
    falso en un test);
  - Ultralytics o AGPL;
  - dependencias nuevas (no hay);
  - futuro en lo causal: la trayectoria nueva de `fusion.py` usa `track.peek(dt)` y solo el paso actual.

## 6. Riesgos para la prueba en la pista

- **R1, cámaras.**
  - `CameraSource` sigue sin probarse con cámaras físicas, Continuity Camera o RTSP; solo con ficheros.
  - La marca `t` se toma al volver de `read()`. El retardo sensor→PC (100–500 ms por WiFi, distinto en cada
    cámara) no entra en las latencias y desincroniza la triangulación (tolerancia de 17 ms) y también el remuestreo
    de F5.
  - Hace falta un flash o una palmada al empezar (ya está en `VISITA_CAMPO.md`) y medir el desfase real antes de
    fiarse del 3D en vivo.
  - **Altura y reparto** (ESPEC §4.7): con el montaje del 12-11 el aire se estima el 18 % del tiempo, el talón el
    0,1–0,6 % y la mano el 0 %. El sistema calla en vez de equivocarse, pero con ese montaje apenas avisará. Con
    cámaras a 1,3 m, `horse_xy` sale hasta 3 m fuera de la pista.
- **R2, luz.**
  - Lona clara y contraluces: el jinete lejano sale oscuro.
  - La triangulación media en real es del 19–24 %.
- **R3, red.**
  - `WebSpeaker` sigue sin probarse en un móvil (iOS y Android con la pantalla apagada).
  - Hace falta la misma WiFi o el hotspot del PC.
  - Sin red externa en ejecución: se cumple.
- **R4, audio.**
  - `say` con Paulina arranca en 0,42–0,48 s.
  - El audio dura 0,87 s («Talón abajo») y 2,34 s («Atención: jinete fuera del caballo»).
  - Con un auricular Bluetooth hay que sumar 0,1–0,3 s.
  - Imagen→sonido real, sin medir.
- **R5, licencias.**
  - El caballo por defecto, en vivo y en el 3D de después (`write_session` → `rider_guided`), es SuperAnimal: marcado
    `solo_prototipo` en el docstring y en un mensaje, pero activo por defecto. Vale para la prueba, no para el
    producto.
  - RTMW/YOLOX de rtmlib son Apache-2.0; conviene revisar los datasets de Cocktail14.
  - `requirements-video.txt` sigue sin la licencia de rtmlib, onnxruntime y opencv (anteriores a la fábrica; no se ha
    añadido ninguna dependencia).

## 7. Estado por módulo

| Módulo | Estado | Motivo |
|---|---|---|
| captura | verificado | F5 y F6 resueltos; tests nuevos sólidos. Falta probar con cámaras físicas (R1) |
| detector | verificado | §3 con margen; F7 resuelto; la caída de 38 a 31 Hz era la carga |
| fusión | verificado | F3 resuelto en real y en sintético; los 5 tests nuevos fallan con el código anterior |
| avisos | **falla** | El comportamiento está bien (F1, F4 y F8 resueltos, 0 avisos sin datos en real), pero los tests no lo protegen (F10). F12 por calibrar. No bloquea la prueba en la pista |
| voz | verificado | sin cambios; sin probar en un móvil (R3) |
| integración | **falla** | F2 resuelto en parte: el npz se guarda siempre, pero el informe revienta con una reconstrucción vacía (F11). No bloquea la prueba en la pista |
