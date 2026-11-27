# Especificación: modo en vivo de ROCA

**Objetivo.** Mientras se graba la clase, ROCA ve al caballo y al jinete con **varias cámaras a la vez**. Cuando
una cámara no ve un punto, lo completan las otras: se **triangula en el momento**. Con eso decide qué
corrección de doma dar y **se la dice por voz al jinete**. Todo lo que se graba se procesa después con el
pipeline 3D completo que ya existe, para el informe final.

Este documento es la referencia de todos los agentes de la fábrica. Si algo no está aquí ni en
`roca/live/contracts.py`, se pregunta al integrador (anotándolo en `TAREAS.md`), no se inventa.

---

## 1. Dos carriles

| | En vivo (este trabajo) | Después (ya existe) |
|---|---|---|
| Entrada | N cámaras en directo, o vídeos reproducidos como si fueran directo | Los vídeos grabados |
| Detección | Ligera, 1 de cada k frames | Completa, todos los frames |
| 3D | Triangulación frame a frame + Kalman **causal** | Triangulación + Butterworth/Kalman-RTS |
| Salida | Avisos por voz + registro `cues.json` | `reconstruction.npz`, nota e informe web |
| Código | `roca/live/` + `scripts/run_live.py` | `roca/offline/session.py`, `scripts/run_video.py` |

El carril en vivo **no modifica** el carril de después; solo lo lanza al terminar y le pasa los avisos dados
para que aparezcan en la línea de tiempo del informe.

## 2. Arquitectura

```
 cámara 0 ─┐                         ┌─ hilo detector 0 ─┐
 cámara 1 ─┼─ FrameSource ─ latest ──┼─ hilo detector 1 ─┼─▶ Detection2D (la última de cada cámara)
 cámara N ─┘      │                  └─ hilo detector N ─┘                 │
                  ▼                                                        ▼
              Recorder (todos los frames                     Fusion.update()  ~25 Hz
              + marcas de tiempo, a disco)                         │  LiveState
                                                                   ▼
                                                             Coach.update()  ──Cue──▶ Speaker(s)
                                                                   │                  ├ MacSaySpeaker (altavoz/auricular del PC)
                                                                   ▼                  └ WebSpeaker (página en el móvil del jinete)
                                                      registro jsonl + cues.json
                                       al terminar ──▶ scripts/run_video.py (3D completo) + avisos en el informe
```

- **Un hilo por cámara para detectar**: onnxruntime y OpenCV sueltan el GIL, así que los hilos escalan. Si no
  escalan, el agente detector puede usar procesos; el contrato no cambia.
- **Se descartan frames, nunca se acumula retraso**: `latest()` entrega solo el más reciente. El Recorder sí
  guarda todos.
- **La fusión corre a ritmo fijo** (por defecto 25 Hz) con la última detección de cada cámara cuya `t` esté a menos de
  `sync_tol_s` (por defecto 0,5 frames, ~17 ms a 30 fps) de la más reciente. Las más viejas no se triangulan
  con las demás: se usan como observación de una sola cámara o se ignoran.

## 3. Presupuestos y metas (los criterios que comprueba el verificador)

| Medida | Mínimo para aceptar | Meta |
|---|---|---|
| Frames procesados por cámara, 2 cámaras 1080p a la vez, en este Mac (CPU/CoreML) | **≥ 8 Hz** | ≥ 15 Hz |
| Puntos del jinete (18) en cada frame procesado | sí | sí |
| Puntos del caballo actualizados (cruz, grupa, nuca, nariz, 4 cascos) | ≥ 3 Hz por cámara | ≥ 8 Hz |
| Latencia imagen → LiveState (p95) | ≤ 400 ms | ≤ 200 ms |
| Latencia imagen → inicio de la voz (p95) | ≤ 1,5 s | ≤ 0,8 s |
| `Fusion.update` con 6 cámaras | ≤ 10 ms | ≤ 3 ms |
| Error 3D causal en sintético (6 cámaras, 25 fps, `roca.data.synth`) | MPJPE ≤ 4,5 cm | ≤ 4,0 cm |
| Cobertura 3D en sintético (puntos con dato / total) | ≥ 97 % | ≥ 99 % |
| Posición del caballo con UNA sola cámara (sintético) | error medio ≤ 0,5 m | ≤ 0,25 m |
| Avisos falsos con el recorrido ideal (`IDEAL_PROFILE`) | ≤ 1 por minuto | ≤ 0,3 por minuto |
| Detección de un error inyectado (tronco 15° atrás durante 3 s) | aviso en ≤ 2,5 s | ≤ 1,5 s |
| Separación entre avisos | ≥ 4 s siempre, salvo seguridad y aire (decisión del usuario, 26-11); un aviso de aire, ≥ 1,5 s después del anterior | — |
| Ruptura de aire avisada (demo, ejercicio 8, galope roto 155,2–158,1 s), también pasando por `Fusion` | sí, antes de que retome el aire | — |

Los números del detector se miden con `scripts/fabrica/bench_live.py` sobre `sesiones/pista_2026-11-12`
(2 cámaras, 1920×1080, 30 fps) y se guardan en `docs/fabrica/bench.json`. El resto lo comprueban los tests de
`tests/live/`.

## 4. Módulos

### 4.1 `roca/live/sources.py` — captura (agente `roca-captura`)

```python
class FileSource:      # reproduce vídeos como si fueran directo
    def __init__(self, paths: list[str], offsets: list[int] | None = None, start_frame: int = 0,
                 stop_frame: int | None = None, speed: float | None = 1.0, names: list[str] | None = None,
                 recorder: "Recorder | None" = None): ...
class CameraSource:    # cámaras reales: índice de OpenCV (USB, Continuity Camera) o URL RTSP/HTTP
    def __init__(self, specs: list[int | str], fps: float = 30.0, size: tuple[int, int] | None = None,
                 names: list[str] | None = None, recorder: "Recorder | None" = None): ...
class Recorder:
    def __init__(self, out_dir: str, names: list[str], fps: float, size_per_cam: list[tuple[int, int]]): ...
    def write(self, frame: Frame) -> None: ...   # no bloquea al lector: cola + hilo escritor
    def close(self) -> dict: ...                 # {"videos": [...], "timestamps": [...csv]} 
def open_session_source(session_json: str, speed: float | None = 1.0, start_s: float = 0.0,
                        duration_s: float | None = None) -> FileSource: ...
```

- `FileSource` cumple `FrameSource`. `offsets` en frames, igual que `session.json` (`offset_frames`):
  el frame `i` de la cámara `c` es el instante `t = (i - offsets[c]) / fps` del reloj de la sesión. `start_frame` y
  `stop_frame` solo recortan, en frames de la cámara 0, y no cambian `t`. Los frames con `t < 0` no se entregan.
  `open_session_source(start_s=100)` empieza en `t = 100 s`.
- Al llegar al final de cualquier vídeo, la fuente termina (`finished`).
- `speed=1.0`: reproduce al ritmo real del reloj de pared (un hilo lector por cámara). `speed=None`: sin pausas,
  determinista, y `latest()` entrega **todos** los frames en orden (para tests y para medir).
- `CameraSource`: un hilo por cámara con `cv2.VideoCapture`, buffer de 1 (`CAP_PROP_BUFFERSIZE`); `t` sale del
  reloj de pared común (`time.monotonic()` menos el arranque). Debe avisar si los fps reales se alejan más de un
  10 % de lo pedido.
- `Recorder`: graba un mp4 por cámara (`mp4v`/`avc1`) y un csv `frame,t,t_wall` por cámara, para poder sincronizar
  y procesar en 3D después. Escribe en un hilo: nunca frena la captura. Si la cola pasa de 2 s, avisa y descarta
  (y lo anota en el csv).
- `open_session_source` lee un `session.json` existente (rutas, `offset_frames`, `start_frame`).

### 4.2 `roca/live/detect.py` — detector 2D rápido (agente `roca-detector`)

```python
class FastDetector:   # cumple LiveDetector; una instancia por cámara
    def __init__(self, cam: int, fps: float, rider_mode: str = "lightweight", horse: str = "guided",
                 horse_every: int = 3, device: str = "cpu", backend: str = "onnxruntime", min_conf: float = 0.3): ...
    def __call__(self, frame: Frame) -> Detection2D: ...
def build_detectors(n_cams: int, fps: float, cfg: dict | None = None) -> list[FastDetector]: ...
```

- **Jinete**: rtmlib con modo ligero (RTMPose/RTMW en `lightweight` o `balanced`; elegir el más preciso que cumpla
  el presupuesto) y con el **seguimiento** de `roca/detectors/rider.py` (caja del frame anterior; búsqueda de personas
  solo cuando se pierde). Reutilizar `select_rider`, `box_from_keypoints`, `body_ok`, `on_horse` y `apply_mapping`;
  no copiarlos.
- **Caballo**: recorte guiado bajo el jinete, como `roca/detectors/guided.py`, pero solo **1 de cada
  `horse_every` frames**. Entre medias se **propagan** los puntos del caballo con el desplazamiento de las caderas del
  jinete y se marcan con confianza reducida (×0,6) y `meta["horse_propagated"]=True`.
  SuperAnimal es solo para el prototipo (licencia no comercial): el código tiene que admitir otro modelo
  (`horse="onnx:<ruta>"`) sin cambios en el resto.
- Probar los proveedores de onnxruntime disponibles (`CoreMLExecutionProvider` está instalado) y quedarse con el más
  rápido que dé los mismos puntos (±2 px).
- Entregar `scripts/fabrica/bench_live.py` (ver §3) y guardar el resultado en `docs/fabrica/bench.json`.

### 4.3 `roca/live/filter.py` y `roca/live/fusion.py` — triangulación en vivo (agente `roca-fusion`)

```python
class CausalKalman:   # mismo modelo físico que roca/core/smoothing.py, solo hacia delante, un paso cada vez
    def __init__(self, q: np.ndarray, gate: float = 5.0, max_gap_s: float = 0.6, init_var_v: float = 25.0): ...
    def step(self, y: np.ndarray, sigma: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """y (J,3) con NaN, sigma (J,) m -> X (J,3), std (J,), rejected (J,) bool"""
class Fusion:         # cumple FusionProto
    def __init__(self, rig: list[Camera], dists: list, fps: float, thr_px: float = 12.0,
                 sync_tol_s: float | None = None, min_conf: float = 0.3, q_scale: float = 1.0): ...
    def update(self, dets: list[Detection2D]) -> LiveState: ...
def load_session_rig(session_json: str) -> tuple[list[Camera], list, float]: ...   # rig, distorsiones, fps
```

- Corregir la distorsión con `roca.core.calibration.undistort_points` y triangular con `roca.core.triangulation.triangulate`
  (RANSAC + triangulación óptima de dos vistas). **No reescribir la triangulación.**
- Sigma de cada observación con la misma idea que `roca.core.smoothing.observation_sigma` y Q con `q_for_names`.
- **Respaldo con una sola cámara** (lo que una cámara no puede triangular):
  - **Cascos**: rayo cortado con el suelo, z = 0,05 m.
  - **Cruz**: rayo cortado con el plano z = altura de la cruz. Esa altura se aprende en línea de los frames
    triangulados; 1,60 m hasta tenerla.
  - **Demás puntos**: si el filtro tiene una posición reciente (< 0,6 s), corte del rayo con el plano que pasa por
    esa posición y es perpendicular al eje de la cámara.
  - Todo con sigma mayor y `source = SRC_SINGLE`.
- `horse_xy`: la cruz proyectada al suelo. Si falta, el centro de los cascos.
  `horse_speed` y `heading` salen de la velocidad del filtro en la cruz.
- Sin estado global: dos `Fusion` en paralelo no se afectan.

### 4.4 `roca/live/metrics.py`, `catalog.py` y `coach.py` — avisos de doma (agente `roca-avisos`)

```python
class LiveMetrics:    # ventanas deslizantes sobre LiveState (por defecto 2 s), sin mirar el futuro
    def __init__(self, fps: float, window_s: float = 2.0): ...
    def update(self, st: LiveState) -> dict: ...   # métricas actuales; cada valor None si no hay datos fiables
CATALOG: dict[str, dict]   # key -> {"text", "priority", "category", "cooldown_s", "why"}
class Coach:          # cumple CoachProto
    def __init__(self, fps: float, catalog: dict | None = None, min_gap_s: float = 4.5,
                 persist_s: float = 1.0, thresholds: dict | None = None): ...
    def update(self, st: LiveState) -> list[Cue]: ...
    log: list[dict]   # cada candidato evaluado: t, key, valor, umbral, emitido o motivo de descarte
```

- **Métricas mínimas**, reutilizando las definiciones de `roca/metrics/posture.py`, `gait.py` y `geometry.py`:
  - inclinación del tronco del jinete;
  - estabilidad de la mano;
  - talón abajo;
  - pierna adelantada o atrasada;
  - posición de la nuca del caballo (nariz frente a la vertical);
  - velocidad;
  - aire estimado (paso/trote/galope por velocidad y por la frecuencia del rebote);
  - radio del círculo actual (ajuste de círculo a la trayectoria de los últimos 3–6 s);
  - distancia a la pista de trabajo y a la siguiente letra.
- **Fiabilidad**: una métrica de puntos con `source == SRC_SINGLE`, con `X_std` > 8 cm o con menos de la mitad de la
  ventana con datos devuelve `None`. **Nunca se avisa con métricas `None`.**
- **Catálogo**: unas 20 frases. Cortas (≤ 6 palabras), en positivo, en español, con lo que hay que hacer: "Hombros
  atrás", "Manos quietas", "Talón abajo", "Mira adelante", "Agranda el círculo", "Mantén el trote", "Nariz adelante,
  cede la mano", "Prepara la parada"… Textos propios, no copiados del reglamento.
- **Reglas**:
  - el error debe persistir `persist_s` con histéresis (umbral de salida más bajo que el de entrada);
  - como mucho un aviso cada `min_gap_s`, salvo los de **seguridad y aire**. Romper el aire es lo que más penaliza
    en la doma y dura pocos segundos: un aviso de aire puede salir aunque haya pasado menos de `min_gap_s`, siempre
    que hayan pasado ≥ 1,5 s desde el anterior (para no pisar la frase; decisión del usuario del 26-11);
  - cada frase tiene su `cooldown_s` (no repetir la misma en 15 s);
  - prioridad seguridad > aire > figura > postura;
  - nada en los 2 s siguientes a una transición o en paradas, salvo seguridad;
  - umbrales iniciales iguales a los de `roca/offline/scoring.py` y modificables en `thresholds`.
- **Seguimiento de la reprise** (opcional en la v1): en qué ejercicio va según `protocol.BOUNDARIES`, para avisos
  anticipados ("prepara la transición en K").

### 4.5 `roca/live/voice.py` — voz (agente `roca-voz`)

```python
class NullSpeaker:      said: list[Cue]                       # tests y modo silencioso
class MacSaySpeaker:    def __init__(self, voice: str = "Paulina", rate: int = 190, to_file_dir: str | None = None): ...
                        # `say` de macOS, sin internet. to_file_dir: escribe .aiff (`say -o`) en vez de sonar (tests)
                        # history_keys() -> list[str]: claves dichas, en orden; close() espera a lo pendiente
class WebSpeaker:       def __init__(self, host: str = "0.0.0.0", port: int = 8770): ...
                        # port=0 elige uno libre; atributos .port (real), .url (con la IP local), .clients (nº de SSE abiertos)
class MultiSpeaker:     def __init__(self, speakers: list): ...
def build_speakers(spec: str) -> Speaker:   # "mac", "web", "mac+web", "none"
```

- Todos cumplen `Speaker`: `say()` no bloquea. Hay una cola de 1: si llega un aviso mientras habla, se queda el más
  prioritario y, a igualdad, el más reciente. Un aviso que lleva más de 2 s esperando se descarta.
- `MacSaySpeaker`: `subprocess.Popen(["say", "-v", voz, "-r", ritmo, texto])` con un hilo que espera a que termine.
  Las voces disponibles son Paulina (es_MX) y Mónica (es_ES). Si `say` no existe, error claro.
- `WebSpeaker`: servidor HTTP propio con `http.server` y `ThreadingHTTPServer`, sin dependencias nuevas:
  - `GET /jinete`: página para el móvil del jinete con un botón grande "Activar voz" (los navegadores exigen un
    toque para hablar), estado de conexión y último aviso;
  - `GET /eventos`: Server-Sent Events con `{"t","key","text","priority"}`; la página lo dice con
    `speechSynthesis` (`lang` `es-ES`/`es-MX`) y un pitido corto antes;
  - `GET /estado`: JSON con clientes y últimos avisos.
  - Debe aguantar varios móviles a la vez y reconexiones sin perder el servidor.
  - Imprime la URL con la IP local para abrirla en el móvil (misma WiFi o hotspot del PC).

### 4.6 `roca/live/engine.py` y `scripts/run_live.py` — integración (agente `roca-integrador`)

```python
def run_live(source: FrameSource, detectors: list, fusion, coach, speaker, out_dir: str,
             fusion_hz: float = 25.0, on_state=None, max_s: float | None = None) -> dict: ...
```

```
python scripts/run_live.py sesiones/pista_2026-11-12/session.json --replay --desde 60 --durante 120 --voz mac+web
python scripts/run_live.py config_pista.json --camaras 0 1 --voz web --grabar sesiones/2026-12-03
    [--sin-3d]  # por defecto, al terminar lanza scripts/run_video.py sobre lo grabado
```

- Salidas en `out_dir`:
  - `live_log.jsonl`: un estado resumido cada 0,2 s (t, horse_xy, velocidad, aire, cámaras, cobertura, latencia);
  - `cues.json`: los avisos dados y los descartados, con su evidencia;
  - `latencias.json`: p50/p95 de imagen→estado y de imagen→voz, y Hz por cámara;
  - `session.json` listo para `run_video.py` (en modo cámaras, con los vídeos y csv del Recorder).
- Al terminar (Ctrl+C o fin del vídeo): cierra todo ordenadamente y lanza el 3D completo en segundo plano, salvo
  con `--sin-3d`.
- Informe: `roca/offline/report.py` y `web/app.js` muestran los avisos de `cues.json` en la línea de tiempo del recorrido
  (marca + texto). Es el único cambio en código existente fuera de `roca/live/`, y lo hace solo el integrador.
- Vista en vivo opcional (`--ver`): ventana de OpenCV con las cámaras, los puntos y el último aviso.
- `--sin-reprise`: clase libre; el Coach no sigue la hoja (`Coach(reprise=False)`). Es lo habitual en la pista.
- El 3D de después nunca se pierde: `run_video.py` guarda `work/reconstruction.npz` antes de analizar y, si la
  trayectoria no sigue la reprise, hace un informe de **sesión libre, sin nota** (`roca/offline/free_session.py`) en vez de
  fallar. Al cerrar, el Recorder remuestrea a fps constantes si alguna cámara se ha desviado o ha perdido frames
  (`--remuestrear auto`), y `session.json` usa esos vídeos con `offset_frames` 0. `--esperar-3d` espera al 3D y
  dice si ha dejado reconstrucción e informe.

### 4.7 Colocación de las cámaras (requisito del montaje)

- **Altura ≥ 2,5–3 m**, repartidas **alrededor** de la pista (esquinas y laterales), **nunca dos en el mismo
  extremo**. Separación entre cámaras vecinas de al menos un tercio de la distancia al caballo.
- Motivo, medido con la sesión del 12-11 (2 móviles a 1,3 m de altura, los dos en C, separados 9,3 m):
  - el plano de la cruz casi pasa por cámaras a 1,3 m: con una sola cámara la cruz no se puede situar (rayo
    rasante) y la posición sale de los cascos o del tronco, con 1,35–1,57 m de error en el sintético con una
    cámara a 1,3 m (`roca-fusion`);
  - con las dos cámaras en el mismo extremo el ángulo entre rayos es pequeño en media pista y el caballo se pierde
    al pasar junto a ellas: en 60–210 s el aire solo se estima el **34 %** del tiempo, y el talón y la mano casi
    nunca pasan la fiabilidad (`roca-avisos`, F4: pie con σ ≤ 2,5 cm y triangulado);
  - el error de una sola cámara crece como (distancia/altura)²: subir de 1,3 a 3 m lo divide por ≈ 5.

## 5. Reglas para todos los agentes

1. **Propiedad de ficheros.** Cada agente solo crea o edita los ficheros de su fila en `TAREAS.md`. Los demás se
   leen, no se tocan. `roca/live/contracts.py` solo lo cambia el integrador.
2. **Reutilizar antes que copiar**: triangulación, distorsión, esqueletos, seguimiento del jinete, Kalman y
   métricas ya existen en `roca/`.
3. **Tests primero**: los tests de aceptación de `tests/live/test_<módulo>.py` son el contrato de calidad. Se pueden
   **añadir** tests, nunca debilitar ni borrar los existentes. Para dar un módulo por terminado:
   `python -m pytest tests/live/test_<módulo>.py -q` en verde y la suite antigua (`tests/`) en verde.
4. **Entornos**:
   - `.venv` (Python 3.14, sin rtmlib) para los tests sin modelos;
   - `.venv-dlc` (Python 3.12, con rtmlib, onnxruntime, DeepLabCut y torch) para todo lo que use detectores.
   - Los tests que necesiten modelos o vídeos reales se marcan con `pytest.importorskip("rtmlib")` y comprueban que
     el vídeo existe.
5. **Licencias** (es un producto comercial): no usar Ultralytics/YOLOv8+ (AGPL) ni modelos o datasets no
   comerciales en código que vaya al producto. SuperAnimal y PFERD se admiten solo detrás de una opción marcada
   `solo_prototipo`. Cada dependencia nueva va a `pyproject.toml` con su licencia en un comentario.
6. **Idioma**: código, comentarios, textos y documentación en español, con el mismo estilo que el resto de `roca/`.
7. **Git**: los agentes **no hacen commits** ni tocan ramas. El commit lo decide el usuario y no lleva línea de
   coautor.
8. **Nada de red externa** en tiempo de ejecución (la pista puede no tener internet). La primera descarga de modelos
   de rtmlib es la excepción y queda en `~/.cache/rtmlib`.
9. **Honestidad en los informes**: cada agente termina con lo que funciona, lo que no, los números medidos y los
   comandos para reproducirlos. Un criterio no cumplido se dice tal cual, sin redondear.
