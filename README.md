# ROCA

Captura 3D multicámara de caballo y jinete, **avisos de doma por voz en el momento** y puntuación asistida de
pruebas de doma (Equitación de Trabajo, reglamento RFHE 2026). Pensado para **jinetes amateurs adultos** que
entrenan (categorías senior).

```
En vivo:   cámaras → detección 2D rápida → triangulación causal → avisos de doma → voz al jinete
Después:   vídeos grabados → keypoints 2D → triangulación robusta → métricas → nota por reglas → informe web
```

## Instalación

```bash
python3.12 -m venv .venv-dlc && .venv-dlc/bin/pip install -e ".[dlc,dev]"   # todo (detectores incluidos)
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"                  # solo núcleo y tests sin modelos
```

Las dependencias están en `pyproject.toml`, con su licencia. Los `requirements-*.txt` solo remiten a él. La orden
`roca` agrupa todas las herramientas (`roca` sin argumentos las lista):

```bash
roca live sesiones/pista_2026-11-12/session.json --replay --desde 273 --durante 20 --voz mac   # modo en vivo
roca video sesion/session.json        # análisis de después: 3D, nota e informe
roca demo                             # recorrido sintético de punta a punta
roca estado --rapido                  # estado de la fábrica de agentes
```

Los scripts siguen funcionando también directamente (`python scripts/run_live.py ...`).

Este repositorio contiene la **base del sistema** y un **proof of concept** que funciona sin vídeo:
un recorrido sintético (caballo + jinete con errores conocidos) atraviesa el pipeline real
(cámaras simuladas con ruido, oclusiones y falsos positivos → calibración → triangulación →
análisis → nota) y se visualiza en una web con visor 3D.

Plan hacia el producto (modelo propio con pocos datos, sistema en vivo con avisos por audio, instalación y
piloto): [docs/producto/HOJA_DE_RUTA.md](docs/producto/HOJA_DE_RUTA.md).

## Uso rápido

```bash
python scripts/run_poc.py            # genera web/data/ (≈1 min, la triangulación es lo más lento)
# abre web/index.html en el navegador (funciona con doble clic, sin servidor)
python -m pytest -q                  # tests
```

Para enviar la demo en **un solo archivo** (incluye estilos, código, datos y Three.js; funciona sin conexión):

```bash
python scripts/build_standalone.py   # genera dist/ROCA.html (~14 MB con la pista real)
```

### Demo completa

`dist/ROCA.html` tiene cinco secciones:

| Sección | Qué muestra |
|---|---|
| Informe de la prueba | Recorrido sintético de seniors iniciados, con nota, mejoras, análisis y la línea de tiempo con los avisos que da el modo en vivo |
| Pista real | Vídeo real de los dos móviles del 12-11 con el 3D reproyectado encima y la misma escena en la pista 3D, sincronizados |
| En vivo | Velocidad y latencia del modo en vivo con ese vídeo, y los avisos con errores conocidos, que se pueden escuchar |
| Validación con mocap | PFERD |
| Cómo funciona | Cada paso con su cifra medida y la cadena de ajuste fino |

Para regenerarla (con `.venv-dlc`, que trae ffmpeg):

```bash
python scripts/run_poc.py                    # informe + avisos del modo en vivo sobre el recorrido
python scripts/run_live.py sesiones/pista_2026-11-12/session.json --replay --desde 90.3 --durante 30 \
    --voz none --sin-3d --salida sesiones/pista_2026-11-12/live_demo
python scripts/demo_pista.py                 # 3D, reproyección y vídeos del tramo (T = 90,3–120,3 s)
python scripts/build_standalone.py           # dist/ROCA.html
```

La pista real (`web/data/pista_local.js` y `web/data/pista_video/`) es vídeo de personas reales. Se queda fuera de
git y solo viaja dentro de `dist/`.

Opciones: `--profile ideal` (ejecución de referencia, todo 9), `--cams 4..8`, `--seed N`.

## Vídeo real

El mismo pipeline acepta vídeos reales: sólo cambia el origen de las detecciones 2D.

Entorno: Python 3.10-3.12 (DeepLabCut y onnxruntime no publican paquetes para versiones más nuevas).
El PoC y los tests funcionan también con Python 3.13+.

```bash
source .venv-dlc/bin/activate        # instalado como en "Instalación"

# 1. Calibración intrínseca, una vez por cámara y óptica
python scripts/make_charuco.py --out charuco.png  # imprimir al 100% y medir
python scripts/calibrate_intrinsics.py --video cam1_tablero.mp4 --name CAM1 \
    --square-m 0.08 --marker-m 0.06 --out sesion/calib/cam1_intr.json

# 2. Calibración extrínseca con las letras, cada vez que se montan las cámaras
python scripts/calibrate_extrinsics.py --intrinsics sesion/calib/cam1_intr.json \
    --frame-from sesion/videos/cam1.mp4 --click --out sesion/calib/cam1.json

# 3. Sesión: describir cámaras, vídeos, sincronización y detectores (ver roca/offline/session.py)
python scripts/run_video.py sesion/session.json --solo-3d       # reconstrucción y caché de detecciones
python scripts/preview_detections.py sesion/session.json --camera CAM1 --out cam1_preview.mp4
python scripts/run_video.py sesion/session.json                 # análisis, nota e informe web
```

Detectores: **jinete** RTMW de cuerpo completo (COCO-WholeBody, 133 puntos, vía rtmlib, backend
onnxruntime: cuerpo + talón y punta del pie + centro de la mano; `"model": "body"` para RTMPose COCO-17);
**caballo** DeepLabCut
SuperAnimal-Quadruped sin reentrenar (`"type": "superanimal"`; no tiene menudillos, que se estiman
por geometría, y el pecho es aproximado) o un modelo propio con los 26 puntos de ROCA
(`"type": "dlc_project"`) ajustado con PFERD (y, para producción, frames propios de pista).
Sesiones sin jinete: `"rider": {"type": "none"}`.

**Caballo guiado por el jinete** (`"horse": {"type": "rider_guided"}`, recomendado con jinete). El detector de
cajas de SuperAnimal falla con el caballo lejos, de frente o a contraluz, pero el jinete se detecta casi siempre.
Este modo busca primero a las personas, pasa SuperAnimal (con su detector MobileNet, 6 veces más rápido) sobre un
recorte ampliado alrededor de cada una y se queda con la que tiene un caballo debajo, así que una persona a pie se
descarta sola (`roca/detectors/guided.py`). En la pista del 12-11-2026 (clip de 15 s, 2 móviles) el caballo pasó de
tener 3D en 4 frames a tenerlo en 133, y la detección es 8 veces más rápida. No sirve para un caballo sin jinete.

Jinete, cómo se busca: al inicio de cada vídeo, búsqueda completa de personas. Si hay alguien montado, se le
sigue con una caja sacada del frame anterior o de la zona del caballo, y la búsqueda completa sólo vuelve cuando
se le pierde. Si al inicio no hay jinete (sólo caballo, como en PFERD), esa cámara no procesa el jinete (sólo
una comprobación cada 5 s). Una **caída** (caderas del jinete fuera del caballo ≥ 1 s en la reconstrucción 3D
de todas las cámaras) elimina la prueba con la evidencia en el informe. Si el jinete desaparece de todas las
cámaras ≥ 2 s sin evidencia de caída, el informe pide revisarlo en el vídeo en lugar de eliminar.

## PFERD: entrenamiento y validación con datos reales

[PFERD](https://github.com/Celiali/PFERD) (Li et al., *Scientific Data* 2024) tiene 5 caballos grabados
con 10 cámaras calibradas y sincronizadas y mocap de 132 marcadores. ROCA lo usa para dos cosas:

1. **Entrenar** el detector del caballo (mapeo PFERD → 26 puntos de ROCA en `training/pferd_mapping.json`).
2. **Validar** el pipeline de vídeo real de extremo a extremo (calibración, detección 2D, triangulación
   y suavizado) contra el mocap, con el mismo código que una sesión de pista (`roca/offline/session.py`).

```bash
# Datos (Harvard Dataverse, doi:10.7910/DVN/2EXONE) -> data/PFERD/dataset/<ID_n>/{CAM_DATA,KP2D_DATA,VIDEO_DATA}
python scripts/download_pferd.py --demo                   # ID_1, caballo de test (~7 GB)
python scripts/download_pferd.py --subjects ID_3 ID_5     # entrenamiento (~56 GB)
python training/pferd_to_dlc.py inspect --dataset data/PFERD/dataset
python training/pferd_to_dlc.py convert --dataset data/PFERD/dataset --subjects ID_1,ID_3,ID_5 --every 40 \
    --out data/pferd_dlc/labeled-data                       # la receta reserva ID_1 entero para la prueba
roca entrenar todo --receta training/recetas/r0_pferd.yaml --salida entrenos/r0_pferd --dispositivo cuda
roca modelo-instalar entrenos/r0_pferd/paquete/roca_modelo_r0_pferd_<fecha>.zip --activar   # en el Mac

# Validación sobre el caballo no visto (ID_1), tramo al trote, 6 cámaras
python scripts/validate_pferd.py --source gt --noise-px 3 --dropout 0.1          # calibración + triangulación
python scripts/validate_pferd.py --source detector --horse superanimal --clip 450 750 --cams 23350,23348,23416,23417,23603,21386
python scripts/validate_pferd.py --source detector --horse dlc_project --config modelos/<proyecto>/config.yaml --clip 450 750 ...
python scripts/pferd_overlay.py                              # vídeo con el esqueleto sobre las 6 cámaras (local)
python scripts/pferd_report.py                               # métricas -> web/data/pferd.js; visor 3D -> pferd_local.js
```

Pestaña **Datos reales (PFERD)** de la web: métricas (se suben a git) y, en la copia local, un visor
con dos vistas a elegir: **esqueleto 3D** (reconstrucción frente a mocap, con reproducción) y **vídeo** de
las 6 cámaras con el esqueleto proyectado. El visor y los vídeos contienen datos derivados de PFERD y no
se suben a git ni se incluyen en `dist/ROCA.html`. Para enviar todo en un archivo (uso interno, ~9 MB, con
los vídeos recomprimidos e incrustados): `python scripts/build_standalone.py --incluir-local` → `dist/ROCA_completo.html`.

Resultados actuales (caballo de test ID_1, 10 s al trote, 6 cámaras):

| Detector | Error 3D medio | Comentario |
|---|---|---|
| 2D exacto (proyección del mocap) | 0,22 cm | Calibración + triangulación; sólo queda el suavizado |
| Simulado 3 px / 8 px | 2,2 / 6,7 cm | En PFERD 1 px ≈ 0,9 cm (1080p, cámaras a ~15 m) |
| SuperAnimal sin ajustar | 23 cm | Nariz, nuca, rodillas, corvejones y cascos 6–10 cm; cruz, dorso, grupa, hombros y caderas 37–57 cm por **sesgo de definición** (su "neck_base" no es la cruz; su "thai" es el muslo, no la cadera). Lo corrige el ajuste con PFERD |

`roca entrenar` sigue una receta versionada (`training/recetas/`). Una sola orden, que se reanuda si se corta,
hace todo esto:
- revisa las etiquetas y divide sin fugas (caballos enteros a la prueba, tomas enteras a la validación);
- prepara el proyecto DeepLabCut con aumentos y simetrías y entrena;
- exporta a ONNX, comprobado frente a PyTorch;
- evalúa ese ONNX en el caballo no visto frente a SuperAnimal;
- empaqueta el resultado con huellas sha256 y el linaje de licencias.

El código está en `roca/entrenamiento/`. Guía paso a paso para el PC con GPU NVIDIA (Windows), con tiempos:
[docs/tecnico/ENTRENAMIENTO_PC.md](docs/tecnico/ENTRENAMIENTO_PC.md).

Licencia de los datos de PFERD: sólo investigación no comercial y sin redistribución (los datos y los
modelos entrenados con ellos se quedan en `data/` y `modelos/`, ignorados por git). Para un producto
comercial hay que entrenar con datos propios.

Sincronización: por hardware (genlock/timecode → `"offset_frames"` por cámara) o con un flash
visible por todas las cámaras al inicio (`"sync": {"method": "flash"}`).

Suavizado temporal: `"smoother": "butterworth"` (por defecto) o `"kalman"`, que pondera cada punto por su
fiabilidad (cámaras que coinciden, error de reproyección), rechaza saltos imposibles y da la incertidumbre
de cada punto (`roca/core/smoothing.py`). Compararlos en PFERD: `validate_pferd.py ... --smoother kalman`.

En la pista, antes de desmontar: `python scripts/check_field.py grabacion/toma1 --write-session grabacion/toma1/session.json`
(fps, resoluciones, flash visto por todas, nitidez y exposición; deja el `session.json` con los desfases).
Lista completa de la visita: [docs/campo/VISITA_CAMPO.md](docs/campo/VISITA_CAMPO.md).

## Reentrenamiento eficiente (multivista)

Con las cámaras calibradas, cada etiqueta manual rinde por todas las cámaras y muchas etiquetas salen
solas. Guía completa con el porqué y los papers: [docs/tecnico/REENTRENAMIENTO.md](docs/tecnico/REENTRENAMIENTO.md).

```bash
python scripts/select_frames.py sesion/session.json --n 40 --out sesion/seleccion.json      # qué etiquetar
python scripts/label_tool.py prepare sesion/session.json --selection sesion/seleccion.json --out etiquetado/s1
python scripts/label_tool.py serve etiquetado/s1        # navegador: 2 clics por punto, se proyecta a las 6 cámaras
python scripts/label_tool.py export etiquetado/s1 --horse data/etiquetado/labeled-data --rider data/etiquetado/rider \
    --caballo Lucero                                         # licencia «propia» por defecto (queda en fuente.json)
python scripts/make_pseudolabels.py sesion/session.json --out data/pseudo/labeled-data    # etiquetas sin clics
roca entrenar todo --receta training/recetas/r1_pista.yaml --salida entrenos/r1_pista     # desde la ronda 0
```

Para calibrar la nota: pestaña **Comparar con juez** del informe (notas del juez por ejercicio, acuerdo con
ROCA, exportar JSON) y `python scripts/compare_judges.py jueces/*.json` para juntar reprises y jueces.

## Modo en vivo

Mientras se graba, ROCA sigue al binomio con varias cámaras, triangula en el momento lo que una sola cámara no ve
y dice al jinete por voz la corrección más importante. Funciona con `say` en el Mac o con una página que el móvil
del jinete abre en la WiFi de la pista. Al terminar, lanza el 3D completo y el informe muestra los avisos dados en
la línea de tiempo.

```bash
roca live --camaras 0 1 --calib c0.json c1.json --voz mac+web --grabar sesiones/2026-12-03   # en la pista
roca live sesiones/pista_2026-11-12/session.json --replay --desde 60 --durante 150 --voz none # reproducción
```

Diseño, presupuestos y criterios de aceptación: [docs/fabrica/ESPEC_TIEMPO_REAL.md](docs/fabrica/ESPEC_TIEMPO_REAL.md).
Reglas y avisos para amateurs adultos: [docs/fabrica/ESPEC_AMATEUR.md](docs/fabrica/ESPEC_AMATEUR.md). Montaje de cámaras
(≥ 2,5–3 m de altura, alrededor de la pista): [docs/campo/VISITA_CAMPO.md](docs/campo/VISITA_CAMPO.md).

## Estructura

```
roca/
  core/        geometría y base: pista, cámara, calibración, triangulación, suavizado, esqueleto, vídeo
  detectors/   detectores 2D de caballo y jinete
  metrics/     métricas de doma sobre la reconstrucción 3D
  offline/     análisis de después: sesión, pipeline, análisis, nota, informe, consejos, hoja de ejercicios
  live/        modo en vivo: captura, detección rápida, fusión causal, avisos y voz
  data/        PFERD, etiquetado, multivista y generador sintético
  cli.py       orden `roca`
scripts/       herramientas (todas accesibles con `roca <subcomando>`); scripts/fabrica/: utilidades de la fábrica
training/      ajuste fino del detector del caballo (entrenar_caballo.py y recetas/)
tests/         suite (tests/live/: aceptación del modo en vivo)
web/           informe web y herramienta de etiquetado
docs/          producto/ · tecnico/ · campo/ · fabrica/ · reglas/ (índice en docs/README.md)
sesiones/      una carpeta por grabación (vídeos y trabajo fuera de git)
```

Las rutas antiguas (`roca.triangulation`, `roca.session`…) siguen funcionando para scripts y cuadernos antiguos;
el código nuevo usa las nuevas (`roca.core.triangulation`, `roca.offline.session`…).

| Ruta | Qué hace |
|---|---|
| `roca/core/arena.py` | Pista 40×20, letras y puntos de control topográficos |
| `roca/core/skeleton.py` | 26 keypoints de caballo (mapeables a hSMAL/PFERD) y 18 de jinete (con talón y punta del pie) |
| `roca/core/camera.py` | Modelo pinhole, proyección, **calibración extrínseca con las letras** (homografía + LM) |
| `roca/core/triangulation.py` | **RANSAC por pares** vectorizado con triangulación óptima de dos vistas (corrección epipolar), relleno de huecos y filtro Butterworth |
| `roca/core/smoothing.py` | Suavizado Kalman + RTS en 3D con incertidumbre por punto y rechazo de saltos |
| `roca/data/multiview.py` | Pseudo-etiquetas multivista, selección de frames para etiquetar, proyección con distorsión, triangulación de clics |
| `roca/data/labeling.py` | Estado y geometría de la herramienta de etiquetado multivista |
| `roca/data/dlc_io.py` | Escritura de etiquetas para DeepLabCut (caballo) y COCO keypoints (jinete) |
| `roca/offline/protocol.py` | Hoja de ejercicios (Anexo II, alevines): textos, directrices, coeficientes, controles medibles y ruta |
| `roca/offline/segmentation.py` | Divide la trayectoria en los 13 ejercicios |
| `roca/metrics/` | Pisadas y aires (paso/trote/galope y mano), transiciones, paradas, figuras, nuca (HNP), jinete, eventos sancionables |
| `roca/offline/analysis.py` | Aplica las métricas a cada ejercicio |
| `roca/offline/scoring.py` | Notas 0-10 por reglas trazables (Anexo I, coeficientes, *firewall* FEI, Art. 19) |
| `roca/offline/advice.py` | Oportunidades de mejora ordenadas por puntos recuperables + ejercicios de entrenamiento |
| `roca/data/synth.py` | Generador sintético: cinemática, rig de cámaras y detecciones 2D simuladas |
| `roca/offline/pipeline.py` | Orquestación del PoC; `triangulate_session` es el mismo código para vídeo real |
| `roca/core/video.py` | Lectura de vídeo (OpenCV) y sincronización por flash |
| `roca/core/calibration.py` | Calibración intrínseca ChArUco, corrección de distorsión, extrínseca con letras, E/S de cámaras |
| `roca/detectors/` | RTMW / RTMPose (jinete), DeepLabCut SuperAnimal / modelo propio (caballo), traducción de esqueletos |
| `roca/offline/session.py` | Pipeline con vídeo real: `session.json` → detecciones (con caché) → 3D → nota |
| `roca/data/pferd.py` | Lectura de PFERD (cámaras, keypoints, mocap), mapeo a ROCA, sesiones y detector de referencia |
| `roca/entrenamiento/` | Ajuste fino: recetas, linaje de licencias, revisión y división de etiquetas, proyecto DeepLabCut, exportación ONNX comprobada, evaluación frente a SuperAnimal y paquete con huellas |
| `roca/detectors/onnx_pose.py` | Inferencia del modelo del caballo en ONNX (recorte y decodificación idénticos a DeepLabCut), común al vivo, la evaluación y la instalación |
| `training/` | `entrenar_caballo.py` (la orden del PC con GPU), recetas, conversión PFERD → DeepLabCut y mapeo de marcadores |
| `scripts/instalar_modelo.py` | Instala en el Mac el paquete entrenado: huellas, paridad CPU/CoreML, velocidad y activación para el vivo |
| `scripts/validate_pferd.py` | Validación del pipeline de vídeo real contra el mocap de PFERD |
| `scripts/download_pferd.py`, `scripts/pferd_report.py`, `scripts/pferd_overlay.py` | Descarga de PFERD (reanudable, con MD5), resumen de validaciones y visor para la web, vídeo con el esqueleto |
| `scripts/select_frames.py`, `scripts/label_tool.py`, `scripts/make_pseudolabels.py` | Reentrenamiento eficiente: qué etiquetar, etiquetado multivista en el navegador, pseudo-etiquetas |
| `scripts/check_field.py`, `scripts/compare_judges.py` | Comprobación de vídeos en la pista; acuerdo de la nota con los jueces |
| `roca/offline/report.py` | Exporta `web/data/report.js` y `motion.js` |
| `web/` | Front: visor Three.js, hoja de puntuación, mejoras, análisis, comparar con juez, calidad 3D |
| `web/label/` | Interfaz de la herramienta de etiquetado (la sirve `scripts/label_tool.py serve`) |
| `docs/tecnico/ARQUITECTURA.md` | Diseño del sistema real, hardware y hoja de ruta |
| `docs/producto/ROCA_Propuesta_Tecnica.pdf` | Documento de propuesta con capturas (`scripts/capturas_web.py` + `scripts/build_doc.py` lo regeneran) |

## Resultados del PoC (6 cámaras 4K, 50 fps)

- Error 3D medio (MPJPE) **≈2.8 cm**, aire correcto en ≈95% de los frames, error del ángulo de la nuca ≈2°.
- La nota calculada desde la reconstrucción coincide con la calculada desde el movimiento real.
- Se detectan todos los errores sembrados: círculo de 10 m hecho de 11.8 m, transición tardía en M,
  ruptura del galope en el círculo de 20 m (nota limitada a 5), galope largo insuficiente,
  parada final corta y no cuadrada, nariz >10° detrás de la vertical en el galope, tronco del
  jinete inclinado, rebote al trote y una caricia por delante de las riendas (−5).

**Importante:** la nota es orientativa. Los umbrales son provisionales y se deben calibrar con
hojas de jueces reales. La posición de la nuca se penaliza por regla explícita y no se aprende de
las notas de los jueces (ver `hnp_elite_calentamiento_vs_concurso_preprint.pdf`).

## Documentación de referencia

Documentos de terceros usados como base. No se incluyen en el repositorio por derechos de autor y para
ejecutar el proyecto no hacen falta. Se guardan en local en `docs/documentacionDOMA/` (excluida de git), con el texto
extraído en `docs/documentacionDOMA/txt/` (`swift scripts/fabrica/pdf2txt.swift <pdf> <txt>`), que es lo que leen los
agentes para citar artículo y página.

- `12-Reglamento-Equitacion-Trabajo-2026-def.pdf`: pruebas, tabla 0-10, hojas de ejercicios, penalizaciones.
- `fei_manual_jueces_doma_2025.pdf`, `usdf_glosario_juicio_2015.pdf`: criterios de juicio.
- `hiperflexion_revision_sistematica_2024.pdf`, `hnp_*.pdf`: posición cabeza-cuello y bienestar.
