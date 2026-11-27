# ROCA: instrucciones para agentes

ROCA analiza la doma con cámaras: detección 2D de caballo y jinete, triangulación 3D, métricas, nota orientativa
e informe web. Es un **producto comercial**: cuidado con las licencias (ver abajo).

## Estructura
- `roca/`: biblioteca. Pipeline de después (vídeo grabado → 3D → nota): `session.py`, `pipeline.py`,
  `triangulation.py`, `smoothing.py`, `analysis.py`, `scoring.py`, `report.py`. Detectores en `roca/detectors/`.
- `roca/live/`: **modo en vivo** (en construcción por la fábrica de agentes).
- `scripts/`: herramientas de línea de órdenes. `scripts/fabrica/`: utilidades de la fábrica.
- `tests/`: suite (`tests/live/` = tests de aceptación del modo en vivo).
- `docs/`: documentación en español. `docs/fabrica/` = especificación, tablero y verificación del modo en vivo.
- `sesiones/pista_2026-11-12/`: primera grabación real (2 móviles, 1920×1080, 30 fps, calibrada y sincronizada).

## Entornos
- `.venv/bin/python` (3.14): numpy, scipy, opencv. Sin modelos.
- `.venv-dlc/bin/python` (3.12): además rtmlib, onnxruntime (con CoreML), DeepLabCut y torch. **Usar este para todo
  lo que detecte.**
- Tests: `.venv-dlc/bin/python -m pytest tests -q`. Estado de la fábrica:
  `.venv-dlc/bin/python scripts/fabrica/estado.py --rapido`.
- Máquina: macOS (Apple Silicon, sin GPU NVIDIA). El entrenamiento se hace en otro PC (docs/ENTRENAMIENTO_PC.md).

## Fábrica del modo en vivo
- Especificación: `docs/fabrica/ESPEC_TIEMPO_REAL.md`. Es la fuente de verdad.
- Contratos: `roca/live/contracts.py`. Solo los cambia `roca-integrador`.
- Tablero: `docs/fabrica/TAREAS.md`. Cada agente solo toca su fila y los ficheros que le pertenecen.
- Orquestación: skill `/fabrica`.

## Reglas
1. Español en código, comentarios, mensajes y documentos, con el estilo del código existente: docstrings que
   explican el porqué, unidades en los nombres (`_m`, `_deg`, `_s`).
2. Reutilizar lo que existe en `roca/` antes de escribir algo nuevo. No duplicar la triangulación, el Kalman, los
   esqueletos ni el seguimiento del jinete.
3. Los tests de aceptación no se debilitan ni se borran. Se pueden añadir tests.
4. Licencias: nada AGPL (Ultralytics/YOLOv8+) ni no comercial en el producto. SuperAnimal y PFERD solo detrás de
   opciones marcadas `solo_prototipo`. Cada dependencia nueva va a `requirements-video.txt` con su licencia en un
   comentario.
5. Git: los agentes no hacen commits, ni cambian de rama, ni hacen push. Los commits los pide el usuario y no llevan
   línea de coautor.
6. No borrar ni sobrescribir datos de `sesiones/`, `data/` ni `etiquetado/`. Las salidas de pruebas van a carpetas
   temporales o a `sesiones/<sesion>/live_*`.
7. Sin red externa en ejecución, salvo la primera descarga de modelos de rtmlib.
8. Informar con números medidos y comandos reproducibles. Lo que no se cumple se dice tal cual.
