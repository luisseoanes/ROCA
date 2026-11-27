# Verificación del modo en vivo (ola 3)

**Fecha:** 26-11-2026 · **Verificador:** `roca-verificador`

**Resumen: NO APTO para probar en la pista.** Todos los criterios de la ESPEC §3 se cumplen en el sintético y
en el benchmark, y la suite da 75/75. Pero con el vídeo real del 12-11 el Coach da avisos de aire **sin ningún
dato** (velocidad, frecuencia y aire de la ventana a `None`, cobertura 3D del 0 %). Eso incumple la regla dura de
la ESPEC §4.4: «nunca se avisa con métricas `None`». Además, el 3D que se lanza al terminar falla en cualquier
sesión que no sea la reprise completa. Los dos arreglos son acotados (ver F1 y F2).

---

## 1. Lo que se ha ejecutado (salidas reales)

| Comando | Resultado |
|---|---|
| `.venv-dlc/bin/python scripts/fabrica/estado.py` | 6 módulos `listo`: captura 6/0/0, detector 4/0/0, fusión 9/0/0, avisos 7/0/0, voz 5/0/0, integración 3/0/0; suite antigua 38/0/0; bench.json: sí (79 s) |
| `.venv-dlc/bin/python -m pytest tests -q` | **75 passed** en 74,6 s |
| `.venv-dlc/bin/python -m pytest tests/live -q -s` | **37 passed** en 65 s (salidas copiadas en la tabla §2) |
| `.venv-dlc/bin/python scripts/fabrica/bench_live.py --salida <tmp>/bench_verif.json` | 2 cámaras en paralelo: 36,4 / 37,0 Hz; caballo 18,2 / 18,5 Hz; inferencia p50 25,1 ms, p95 43,6 ms; 1 cámara 45,9 Hz. Calidad: jinete 150/150 frames a 0,39 / 0,5 px, caballo 150/150 a 1,66 / 2,5 px. Se escribió en `<tmp>` para no pisar `docs/fabrica/bench.json` del detector |

Los scripts propios del verificador están en el directorio temporal de la sesión (no en el repositorio):
`fusion_coach.py` (Coach alimentado por la `Fusion` real), `voice_sim.py` (cola real de la voz con las duraciones
de `say`), `rider_pts.py` (puntos del jinete por frame), `frames.py` y `strip.py` (fotogramas del vídeo).

## 2. ESPEC §3, fila por fila

| Criterio (mínimo) | Medido | Cumple | Evidencia |
|---|---|---|---|
| ≥ 8 Hz por cámara, 2 cámaras 1080p | 36,4 / 37,0 Hz (bench); 36,4 / 35,8 Hz (test); de punta a punta real: 28,1 / 29,9 Hz (273–293 s) y 24,1 / 21,4 Hz (60–210 s), con la fuente limitada a 30 fps | sí (meta 15 sí) | `bench_live.py`; `test_velocidad_dos_camaras_en_paralelo`; `run_live.py --replay` |
| 18 puntos del jinete en cada frame procesado | Jinete en todos los frames (no 1 de cada k). Con el jinete a la vista: IPHONE 363/392 frames con los 18 puntos a conf ≥ 0,3 (93 %), SAMSUNG 199/209 (95 %); 60/60 en 8400–8460. Los frames sin jinete son tramos fuera de campo | sí, con matiz: 5–7 % de los frames con el jinete visible traen < 18 puntos | `rider_pts.py` (frames 8190–8790, detector secuencial) |
| Caballo actualizado ≥ 3 Hz por cámara | 18,2 / 18,5 Hz detectado (no propagado) | sí (meta 8 sí) | `bench_live.py` |
| Imagen → LiveState p95 ≤ 400 ms | Sintético 112 ms; real 273–293 s 107 ms (máx. 364); real 60–210 s 236 ms; modo cámaras con ficheros 185 ms | sí; meta 200 ms no siempre | `test_de_punta_a_punta_sintetico`; `run_live.py`. **No incluye** el retardo de captura de una cámara real (sensor → `read()`), ver R1 |
| Imagen → inicio de la voz p95 ≤ 1,5 s | No medido con audio real. Imagen→aviso p95: 48 ms (1 aviso) y 109 ms (8 avisos). Arranque de `say -o` medido: 0,41–0,48 s. Simulación con la cola real y la secuencia de avisos del demo por `Fusion`: imagen→sonido p50 = p95 = 0,52 s, 0 descartados. Peor caso calculado: un aviso de aire 1,5 s después de la frase más larga (2,16–2,34 s de audio) espera ~1,1 s → ~1,6 s | sí, **estimado**; el peor caso pasa de 1,5 s | `voice_sim.py`; `latencias.json` |
| `Fusion.update` 6 cámaras ≤ 10 ms | Solo: p50 2,38 ms, p95 2,47 ms. Dentro del motor (hilos que compiten por el GIL): p50 7,4 ms, p95 10,3 ms | sí (el criterio es la llamada sola; meta 3 ms sí) | `test_precision_y_cobertura_6_camaras`; `fusion_coach.py`; `latencias.json` del test del motor |
| MPJPE causal ≤ 4,5 cm | 4,17 cm | sí (meta 4,0 no) | `test_precision_y_cobertura_6_camaras` |
| Cobertura 3D ≥ 97 % | 100,0 % | sí | el mismo |
| Caballo con una cámara ≤ 0,5 m | cámara 4: 0,17 m en el 92 % de los frames; cámara 0: 0,30 m en el 100 % | sí. En real deja de valer con cámaras bajas, ver F3 | `test_una_sola_camara_da_posicion_en_pista` |
| Avisos falsos con `IDEAL_PROFILE` ≤ 1/min | Estados verdad: 0/min. Con la `Fusion` real: 0/min (semillas 7 y 11) | sí (meta 0,3 sí) | `test_sin_avisos_falsos_en_recorrido_ideal`; `fusion_coach.py` |
| Tronco 15° atrás 3 s, aviso ≤ 2,5 s | 1,36 s | sí (meta 1,5 sí) | `test_detecta_tronco_atras` |
| Separación ≥ 4 s, salvo seguridad y aire (≥ 1,5 s) | Demo con estados verdad: test en verde. Demo por `Fusion`: mínimo 1,92 s entre cualquier par y 4,52 s entre figura/postura; cooldowns sin violar. A 12,5 Hz: 4,24 / 4,56 s | sí | `test_avisos_con_errores_reales_del_demo`; `fusion_coach.py` |
| Ruptura del galope del ej. 8 (155,2–158,1 s), también por `Fusion` | Estados verdad: avisado (test). Por `Fusion`: «mantener_galope» a 157,40 s (25 Hz) y 157,44 s (12,5 Hz), 0,7 s antes de que retome el galope | sí, con 0,7 s de margen | `fusion_coach.py` (no hay test para el camino por `Fusion`) |

**Todas las filas de §3 se cumplen.** El NO APTO viene del comportamiento con datos reales, que §3 no mide
(sección 4).

## 3. Tests de aceptación: ¿se ha debilitado alguno?

`tests/live/` no tiene commit, así que no hay `git diff`. Se ha revisado el contenido de cada fichero frente a la
ESPEC y las fechas de modificación: `conftest.py`, `test_fusion.py`, `test_voice.py` y `test_engine.py` no se han
tocado desde que se crearon (21:09–21:10). Solo cambiaron los cuatro que declara el orquestador:

- `test_sources.py` (`_idx` lee el canal verde): **no debilita.** El índice se sigue comprobando exacto, y el
  defecto era del códec `mp4v`.
- `test_detect.py` (`_reference` descomprime una vez): **no debilita.** Los umbrales (90 %, 12 px, 80 %, 20 px) no
  cambian.
- `test_contracts.py` (≥ 4 de 6 cámaras ven el caballo): **aflojamiento menor y justificado.** En `F//2` las
  cámaras dan `[22, 22, 23, 23, 0, 24]` puntos del caballo: la cámara 4 no lo ve, así que el valor exacto sería
  ≥ 5. Es un test del mundo sintético, no de un módulo, y no afecta a ningún criterio.
- `test_coach.py`: la separación de 4 s ya no se aplica a los avisos de aire, que pasan a exigir ≥ 1,5 s entre
  cualquier par. A cambio se ha añadido el test de la ruptura del ej. 8. Es una **relajación**, y coincide con
  ESPEC §3/§4.4 (decisión del usuario del 26-11). Como verificador no puedo confirmar esa decisión, solo que el
  test y la ESPEC concuerdan.

Fuera de la propiedad declarada en `TAREAS.md`: `roca-fusion` modificó `roca/smoothing.py` (extrajo
`kf_q`/`kf_predict`/`kf_update`). La suite antigua sigue en verde (38/38), pero el fichero no figura en su fila.
Los cambios del integrador en `roca/report.py` (`load_cues`, `find_cues`, `cues=`) y `web/app.js` (`CUES`,
`.cue-marks`) se distinguen bien de los cambios previos del usuario.

## 4. Prueba de humo real

### 4.1 `run_live.py ... --replay --desde 273 --durante 20 --voz none --sin-3d`

595 estados, 1 aviso, 20,0 s de reloj. Hz 28,1 / 29,9. 549 instantes completos y 46 parciales. Imagen→estado p50
60 ms, p95 107 ms. Sin errores del detector ni hilos colgados. Reproduce lo que declaró el integrador.

Contraste con el vídeo (fotogramas extraídos con OpenCV):
- **275–277 s.** El caballo **trota** (bípedos diagonales a la vez, tira de 276,0–276,6 s en SAMSUNG). El motor
  dice `walk` a 275–276 s, `canter` a 277 s y `walk` a 278–280 s. Las frecuencias medidas van de 1,17 a 2,34 Hz,
  a ambos lados del umbral de 2,05 Hz. **Problema 4 del integrador: confirmado.**
- **279,6 s, «Talón abajo».** El caballo viene de frente al iPhone y el pie mide unos 15–20 px: el talón no se
  puede juzgar en la imagen. `heel_down_deg` vale entre −13° y −35° durante **todo** el tramo (talón muy por
  encima de la punta, impropio de un jinete montado). Eso apunta a un sesgo de la medida, no a un error real.
  **Problema 5: confirmado y agravado.** El aviso es, como mínimo, no verificable y probablemente falso.
- **281–286 s.** Solo el iPhone ve al binomio. A 284 s está a ~5 m, en movimiento rápido (tira 283,5–284,1 s), y
  aun así la cobertura es del 5–9 % (solo los 4 cascos) y la velocidad `None`/0,0. El motor pasa a `halt` y lo
  mantiene hasta el final (287–293 s, con cobertura 0 %). **Problema 4 («mantiene el último aire»): confirmado.**
  Ver F1 y F3.
- `hand_jitter_cm` vale 10–32 cm, frente a un umbral de 6,5 cm, y `rider_lean_deg` salta a +14° a 278 s: el 3D
  real con dos cámaras a 9 m una de otra y el binomio a 20–30 m es ruidoso.

### 4.2 Tramo largo: `--desde 60 --durante 150` (medido por el verificador)

4109 estados, **8 avisos en 2,5 min (3,2 por min)**. Hz 24,1 / 21,4; imagen→estado p95 236 ms; 1396 de 4109
instantes parciales.

| t (s) | Aviso | Evidencia | Contra el vídeo |
|---|---|---|---|
| 66,4 | Talón abajo | heel −2,8° | no verificable |
| **80,97** | **Vuelve al trote** | aire `canter`, `velocidad_ms` None, `frecuencia_hz` None; en `live_log`: `aire_ventana` None y cobertura 0 % desde 78 s | caballo casi invisible al fondo (A). **Aviso sin datos** |
| **95,97** | **Vuelve al trote** | igual: velocidad y frecuencia None, `activo_s` 8,0 | caballo lejos, en A. **Aviso sin datos** |
| 109,9 | Talón abajo | heel −21,4° | sesgo, como en 4.1 |
| 114,4 | Manos quietas sobre la cruz | 15,9 cm | ruido del 3D, poco creíble |
| 172,5 | Mantén el trote, activa la pierna | aire `walk`, 1,36 m/s | a 172,5 s el caballo va rápido junto al iPhone (patas en el aire): **contradice el vídeo** |
| 177,9 | Vuelve al trote | `canter`, 1,70 Hz | dudoso |
| 188,8 | Mantén el trote, activa la pierna | `walk`, 0,8 m/s | dudoso |

La sesión del 12-11 es un entrenamiento libre (hay palos de slalom en la pista), no la reprise. Aun así,
`RepriseTracker` se cree en los ejercicios 1 y 2: se alimenta de `horse_xy` de una sola cámara, que salta 8 m en
1 s (80–83 s). Así se activan las reglas de aire.

### 4.3 Modo `--camaras` con ficheros como cámaras (medido por el verificador; no estaba probado)

`run_live.py --camaras <IPHONE.mp4> <SAMSUNG.mp4> --calib ... --voz none --sin-3d --max-s 12`: funciona.
Graba 360/361 frames sin descartes, escribe los csv `frame,t,t_wall,descartado`, `session.json` con
`offset_frames` 0/0 y calibraciones copiadas, y `cues.json`. Imagen→estado p95 185 ms.

Después, con `scripts/run_video.py <grab>/session.json --web <tmp>/web` (lo mismo que lanza `launch_3d`):
**falla** con `RuntimeError: Ejercicio 1: no se encontró el inicio (0.6, 0.0)` (`roca/segmentation.py:31`). No
deja `reconstruction.npz` ni informe. Con `--solo-3d` sí deja la reconstrucción, pero no hay informe web. Ver F2.

## 5. Fallos, de más a menos grave

**F1 (grave). Avisos de aire sin datos y con un aire que ya no se mide.** Dueño: `roca-avisos`.
- `roca/live/coach.py:188`: `_gait_rules` juzga con `self.gait`, el aire con antirrebote. Ese valor no se borra
  cuando `m["gait"]` pasa a `None`.
- `coach.py:339`: las reglas de aire se saltan el silencio de transición (`not gait_rule`). Ese silencio era lo
  único que callaba el caso `m["gait"] is None and self.gait is not None` (`coach.py:285`).
- `roca/live/metrics.py:453`: `RepriseTracker.update` recibe `horse_xy` de cualquier fuente (una sola cámara,
  predicción), con saltos de metros, y «encuentra» ejercicios de la reprise en un entrenamiento libre.
- Reproducir: `run_live.py sesiones/pista_2026-11-12/session.json --replay --desde 60 --durante 150 --voz none
  --sin-3d --salida <tmp>` → `cues.json`: `vuelve_trote` a 80,97 s y 95,97 s con `velocidad_ms` y
  `frecuencia_hz` None. Los avisos de 172,5 s contradicen el vídeo.
- Arreglo sugerido:
  - que una regla de aire solo sea candidata si `m["gait"]` (la ventana actual) no es None y coincide con
    `self.gait`;
  - que `self.gait` se olvide tras ~1 s sin aire medido;
  - alimentar `RepriseTracker` solo con la cruz triangulada (o `SRC_SINGLE` con `X_std` pequeño) y descartar
    saltos imposibles (> 8 m/s);
  - una opción `reprise=False` (y `--sin-reprise` en `run_live.py`, dueño `roca-integrador`) para las clases
    libres, que serán lo habitual en la pista;
  - añadir un test: estados con cobertura 0 % tras un tramo de galope dentro de un ejercicio → 0 avisos.

**F2 (grave para la prueba). El 3D de después falla si la sesión no es la reprise.** Dueño: `roca-integrador`.
- `scripts/run_live.py:284-297` (`launch_3d`) lanza `run_video.py` sin `--solo-3d` y sin plan B. `run_session`
  revienta en `analyze → segment` (`roca/session.py:262`) y no queda ni la reconstrucción. El error solo aparece
  en `run_video.log`.
- Reproducir: §4.3.
- Arreglo sugerido: que `launch_3d` reintente con `--solo-3d` si el primer intento termina con error, o que
  `run_live.py` tenga `--solo-3d`, y que el resumen final diga si el 3D terminó bien. El fallo de raíz está en
  `roca/session.py`/`segmentation.py` (código previo, del usuario): la reconstrucción debería guardarse antes de
  analizar.

**F3 (alta). Con una sola cámara y cámaras bajas se pierde la velocidad y el aire, y el aviso de seguridad
`caballo_rapido` queda ciego.** Dueño: `roca-fusion` (y `roca-integrador` para la ESPEC).
- `roca/live/fusion.py:145` rechaza el corte de la cruz con su plano (z = 1,6 m) si `ratio > MAX_PLANE_RATIO`.
  Con las cámaras a 1,3 m (LEEME de la sesión), el plano de la cruz casi pasa por la cámara y se rechaza a
  partir de ~9 m.
- La velocidad y el rumbo solo salen de la cruz (`fusion.py:242-243`). En la pista: 5–9 % de cobertura (los
  4 cascos) con el caballo a 5 m de un solo iPhone, velocidad None, y el Coach pasa a `halt`.
- Cumple la letra de la ESPEC (§4.3) y el test sintético (cámaras más altas), pero no el montaje real.
- Arreglo sugerido: si falta la cruz, alimentar la trayectoria con el centro de los cascos (que sí se cortan con
  el suelo) con una sigma mayor. Y en la ESPEC/VISITA_CAMPO, pedir cámaras a ≥ 2,5–3 m de altura.

**F4 (media). `heel_down_deg` no es fiable en real y genera «Talón abajo».** Dueño: `roca-avisos`.
- `roca/live/metrics.py:45` y `point_ok` (`:75`) aceptan puntos con `X_std` ≤ 8 cm. Para un segmento
  talón-punta de ~25 cm, eso es un error angular de hasta ~18°. En real `heel_down_deg` va de −13° a −35° todo el
  rato, y salen 3 «Talón abajo» en 170 s, ninguno verificable en la imagen.
- Lo mismo vale para `hand_jitter_cm` (10–32 cm en real).
- Arreglo sugerido: un umbral de fiabilidad por métrica, proporcional a la longitud del segmento (p. ej.
  `X_std` ≤ 2–3 cm en talón y punta). Además, exigir que al menos dos cámaras vean el pie (`n_views` ≥ 2) y
  descartar valores fuera de lo físico (heel < −20°).

**F5 (media). Grabación con fps nominales: deriva entre cámaras en el 3D de después.** Dueños: `roca-captura`
(`Recorder`) y `roca-integrador` (`write_session`).
- `roca/live/sources.py:96` crea el mp4 con `self.fps` pedido. `scripts/run_live.py:260` calcula
  `offset_frames` solo con el `t` del primer frame. Si una cámara da 25 fps reales en vez de 30, o descarta
  frames (`descartado=1`), el frame k del mp4 deja de estar en k/30 s y el desfase crece sin límite (10 s por
  minuto a 25 fps).
- `CameraSource` avisa de la desviación > 10 %, pero nada la corrige. No reproducible sin cámara física;
  confirmado leyendo el código. **Problema 3 del integrador: confirmado.**
- Arreglo sugerido: re-muestrear por marca de tiempo al cerrar (como se hizo a mano con la sesión del 12-11,
  ver su LEEME), o escribir el mp4 con los fps medidos y un `session.json` que use los csv.

**F6 (baja). `run_live.py:320` asigna `src._recorder`.** Funciona: grabación correcta en §4.3. Es el cambio de
contrato pendiente. **Problema 2: confirmado, sin efecto práctico.** Dueño: `roca-captura` (`set_recorder()`).

**F7 (baja). Carrera en el repliegue a CPU de YOLOX.** `roca/live/detect.py:277-283` intercambia
`m.session` del modelo **compartido** entre cámaras sin cerrojo. Si dos hilos entran a la vez, el segundo puede
guardar la sesión de CPU como si fuera la de CoreML y dejar YOLOX en CPU para siempre (~3× más lento, 24 → 75 ms).
No observado. Arreglo: un cerrojo, o una sesión de CPU por llamada sin tocar `m.session`. Dueño: `roca-detector`.

**F8 (baja). Margen de la voz.** `GAIT_GAP_S` = 1,5 s (`coach.py`) es menor que las frases largas (2,16–2,34 s
de audio + 0,42 s de arranque de `say`). Un aviso de aire justo detrás de «Hombros sobre la cadera» o de «Atención:
jinete fuera del caballo» espera ~1,1 s en la cola, y imagen→sonido queda en ~1,6 s (> 1,5 s). No ocurre en el
demo. Arreglo: acortar las frases de más de 1,5 s o que el Coach conozca la duración de la anterior. Dueños:
`roca-avisos` y `roca-voz`.

**F9 (baja). Menores.**
- `roca/live/voice.py:196` y `:302` usan `print` (aceptable, son mensajes para el usuario).
- `coach.py:255`: `_canter_speeds` crece sin límite (floats, irrelevante en una clase).
- `engine.py:70`: `pending` (máx. 64) descarta en silencio.
- `WebSpeaker.say` lee `_busy` sin cerrojo.
- `roca/smoothing.py` lo editó `roca-fusion` fuera de su fila (§3).
- No se han encontrado: colas sin límite de memoria (anillos, cola del Recorder de 2 s, cola de 1 de la voz:
  todas acotadas), retraso acumulado (anillos cortos y `next_tick` que no recupera), rutas absolutas, Ultralytics
  ni dependencias nuevas. Tampoco hay nada que mire el futuro: métricas, Coach y Kalman solo usan el pasado; la
  `peek` de la fusión predice al instante actual.

## 6. Riesgos para la prueba en la pista

- **R1, cámaras.**
  - `CameraSource` sigue sin probarse con cámaras físicas, Continuity Camera ni RTSP (solo con ficheros, §4.3).
  - `t` se toma al volver `read()`. El retardo sensor→PC de un móvil por RTSP/WiFi (100–500 ms, distinto en cada
    cámara) no entra en las latencias medidas y **desincroniza las cámaras entre sí**: la tolerancia de la fusión
    es de 17 ms, así que casi todo saldría como «cámara vieja» o mal triangulado.
  - No hay sincronización por flash o palmada en vivo. Hace falta medir el desfase real de cada cámara antes de
    la prueba.
  - Altura de las cámaras: ver F3.
- **R2, luz.** Pista cubierta con lona clara y contraluces fuertes (fondo abierto): el jinete lejano sale oscuro.
  En real la cobertura triangulada media fue del 18–23 %.
- **R3, red.**
  - `WebSpeaker` sin probar en un móvil real (no se ha comprobado `speechSynthesis` en iOS/Android con la pantalla
    apagada).
  - Hace falta la misma WiFi o el hotspot del PC.
  - Sin red externa en ejecución: cumple (solo la descarga inicial de rtmlib en `~/.cache/rtmlib`).
- **R4, audio.** `say` con Paulina: 0,41–0,48 s de arranque. Con un auricular Bluetooth hay que sumar
  ~0,1–0,3 s. Imagen→sonido real sin medir.
- **R5, licencias.**
  - El caballo por defecto es SuperAnimal (`--caballo guided`, `horse="guided"`), marcado `solo_prototipo` en el
    docstring y en un mensaje de `run_live.py:107`, pero **activo por defecto**. Vale para la prueba; no para el
    producto. Hace falta el modelo propio (`onnx:`), cuya decodificación solo se ha probado con una sesión falsa.
  - Los pesos de RTMW (`cocktail14`) y YOLOX (`humanart`) de rtmlib son Apache-2.0, pero conviene revisar las
    licencias de los datasets de entrenamiento de Cocktail14 antes de venderlo.
  - `requirements-video.txt` no anota la licencia de rtmlib, onnxruntime ni opencv (ya estaban antes de la
    fábrica; no se añadió ninguna dependencia nueva).

## 7. Estado por módulo

| Módulo | Estado | Motivo |
|---|---|---|
| captura | verificado | tests en verde; modo cámaras con ficheros, correcto; F5 (deriva) y F6 pendientes, no bloquean la prueba |
| detector | verificado | §3 cumplido con margen; F7 menor |
| fusión | verificado | §3 cumplido; F3 es una mejora necesaria para el montaje real, compartida con la ESPEC |
| avisos | **falla** | F1 (avisos con métricas None, incumple §4.4) y F4 |
| voz | verificado | tests en verde; sin móvil real (R3) |
| integración | **falla** | F2 (el 3D de después falla fuera de la reprise); `--sin-reprise` para F1 |
