# Especificación (ola 5): optimizar los tiempos y conectar el modelo con ajuste fino

**Preparada el 27-11-2026 para lanzarla la semana siguiente** (`/fabrica ola 5`). Amplía `ESPEC_TIEMPO_REAL.md` y
`ESPEC_AMATEUR.md`, que siguen vigentes. Si se contradicen, manda esta en tiempos y modelo.

**Contexto.** El sistema es APTO para probar en la pista, con condiciones. Mientras se instalan las cámaras en el
club, se trabaja en lo que no depende de ellas:
1. que el **3D de después** esté listo en cuanto termina la clase (hoy: **~2 h para 7 min** de vídeo con 2 cámaras
   en este Mac, con el detector completo en CPU);
2. que la **corrección llegue antes** al oído del jinete (hoy: imagen→estado p95 de 230–240 ms en tramos largos, y
   imagen→sonido ≈ 0,66–0,8 s, de los que ≈ 0,45 s son el arranque de `say`);
3. **conectar el modelo del caballo con ajuste fino** que está en el otro PC, en el carril de después y en el vivo.

---

## 1. Metas (las comprueban los tests de `tests/ola5/` y los benchmarks)

| Medida | Hoy | Mínimo | Meta | Cómo se mide |
|---|---|---|---|---|
| 3D de después, 2 cámaras 1080p a 30 fps, en este Mac | ~2 h para 7 min (17× la duración) | **≤ 1× la duración** (7 min de vídeo → ≤ 7 min) | ≤ 0,5× | `scripts/fabrica/bench_ola5.py --offline` |
| Calidad del 3D rápido frente al de hoy (detecciones completas de la sesión del 12-11) | — | jinete ≤ 3 px y caballo ≤ 5 px de mediana; cobertura 3D ≥ 95 % de la actual | ≤ 1 / 3 px | `test_offline_rapido.py` |
| Reutilizar las detecciones del vivo | No se guardan | El 3D solo detecta los frames que el vivo no procesó | — | `test_offline_rapido.py` |
| Imagen → LiveState p95 (60–210 s reales, 2 cámaras) | 230–240 ms | **≤ 200 ms** | ≤ 150 ms | `roca live ... --replay` → `latencias.json` |
| Imagen → inicio del sonido p95 (`say`, frases del catálogo) | ≈ 0,66–0,8 s | **≤ 0,5 s** | ≤ 0,3 s | `bench_ola5.py --voz` (sonido real, medido con el micrófono o con la marca de inicio del reproductor) |
| Modelo con ajuste fino en ONNX frente al mismo modelo en PyTorch | — | ≤ 2 px de mediana | ≤ 1 px | `test_modelo_propio.py` |
| Modelo con ajuste fino frente a SuperAnimal (error 3D en PFERD con 10 cámaras) | SuperAnimal: ver `data/validacion/` | **no peor** | mejor en menudillos, cruz y cadera | `roca pferd-validar` |
| Vivo con el modelo propio (ONNX + CoreML) | — | ≥ 8 Hz por cámara con 2 cámaras | ≥ 15 Hz | `bench_ola5.py --vivo` |

Todas las medidas se repiten **3 veces y con la máquina en reposo** (sin otros procesos pesados): en la ola 1 la carga
de otros procesos bajó el detector de 38 a 27 Hz. Se anota el valor mediano y el rango.

## 2. Modelo con ajuste fino (agente `roca-detector`)

**Entrada que aporta el usuario:** el proyecto DeepLabCut entrenado en el otro PC, copiado a
`modelos/<proyecto>/` (excluido de git): `config.yaml`, `dlc-models-pytorch/**/snapshot-*.pt` y el detector de cajas
si lo hay. Mientras no esté, los tests que lo necesitan **se saltan** (no fallan) y el agente deja todo preparado y
probado con un modelo de juguete.

1. **Carril de después:** `"horse": {"type": "dlc_project", "config": "modelos/<proyecto>/config.yaml"}` ya existe
   (`roca/detectors/horse.py::DLCProjectHorse`). Comprobar que funciona con el modelo real y añadirlo a
   `roca pferd-validar` para compararlo con SuperAnimal (error 3D por punto, con 10 cámaras).
2. **Exportar a ONNX:** `scripts/fabrica/exportar_onnx.py --config modelos/<proyecto>/config.yaml --out modelos/caballo.onnx`.
   - Escribe `caballo.onnx` y `caballo.json`, con `bodyparts`, tamaño de entrada, normalización y `mapping` a
     HORSE_KP, en el formato que ya lee `roca/live/detect.py::OnnxHorse`.
   - Dependencia nueva: `onnx` (Apache-2.0) en `pyproject.toml`, extra `[dlc]`, con su licencia en un comentario.
3. **Vivo:** `FastDetector(horse="onnx:modelos/caballo.onnx")` con CoreML. Hasta ahora la decodificación solo se probó
   con una sesión falsa: validarla con el modelo real, con una tolerancia de ≤ 2 px frente a PyTorch.
4. **Licencia:** si el ajuste fino parte de SuperAnimal o usa datos de PFERD, el modelo es **no comercial**. Se marca
   `solo_prototipo` en `caballo.json` (`"licencia": "..."`) y `run_live` lo avisa al arrancar.

## 3. 3D de después más rápido (agentes `roca-detector` e integrador)

1. **Detector rápido también después** (`roca-detector`): un detector de vídeo `roca/detectors/rapido.py`
   (`"type": "rapido"` en `session.json`) que envuelve `FastDetector` para recorrer un vídeo entero.
   - Con caballo en cada frame (`horse_every=1`).
   - Seguimiento del jinete y, si conviene, lotes de varios frames por llamada.
   - Pasa a ser el defecto de `session.json` nuevo. El detector completo (`superanimal` / `rider_guided`) queda como
     opción de máxima calidad.
2. **Reutilizar lo que detectó el vivo** (`roca-integrador`):
   - `run_live` guarda `detecciones_vivo/<cam>.npz` (`frames`, `kp`, `conf` para caballo y jinete, con el índice de
     frame **del vídeo grabado**).
   - El 3D de después las carga y solo detecta los frames que faltan, con la caché que ya existe en
     `roca/offline/session.py`.
3. **Paralelo por cámara:** después, las cámaras se detectan en paralelo (hilos o procesos). Medir qué escala mejor
   en este Mac.
4. **Lanzamiento al terminar:** el 3D empieza **en cuanto acaba la grabación** (ya lo hace), y `run_live` imprime una
   estimación de cuándo estará el informe.

## 4. Menos retraso en vivo (agentes `roca-voz` e integrador)

1. **Voz** (`roca-voz`): las frases del catálogo son fijas (51), así que se pueden **preparar antes**.
   - Al arrancar se generan todas con `say -o` en una caché local (`~/.cache/roca/voz/<voz>/<clave>.aiff`) y se
     reproducen con un reproductor **ya abierto**, sin arrancar `say` cada vez.
   - Las frases con huecos (`Prepara: en {letra}, {aire}`) se preparan para todas las letras y aires de la hoja.
   - Medir alternativas: `afplay`, AVFoundation por PyObjC (licencia MIT; solo si hace falta y se anota), un proceso
     reproductor persistente...
   - `WebSpeaker`: la página del jinete descarga y guarda las frases en el móvil al pulsar «Activar voz».
   - Hay que medir el **inicio real del sonido**, no solo cuándo se lanza la orden.
2. **Motor** (`roca-integrador`): perfilar `run_live` en el tramo 60–210 s (`cProfile` o `py-spy`, si está) y quitar
   esperas. Candidatos:
   - la espera de hasta 0,1 s para "instantes completos";
   - la competencia por el GIL entre la fusión y los detectores (dentro del motor, `Fusion.update` pasa de 2,4 a
     7,4 ms);
   - copias de imágenes;
   - el ritmo de la fusión (25 Hz).
   Cada cambio, con su medida antes y después.

## 5. Reglas comunes

Las de `CLAUDE.md` y `ESPEC_TIEMPO_REAL.md` §5:
- español;
- reutilizar antes que copiar;
- los tests no se debilitan;
- nada de git en los agentes;
- licencias anotadas en `pyproject.toml`;
- sin red externa en ejecución. Instalar `onnx` es la excepción, una vez y anotada.

**No se puede empeorar nada de lo verificado:** las suites `tests/`, `tests/live/` y `tests/ola5/` en verde, sin
avisos falsos nuevos, y la latencia y la precisión de las olas 1–4 iguales o mejores.

## 6. Tablero de la ola 5

| # | Agente | Ficheros | Tests | Depende de | Estado |
|---|---|---|---|---|---|
| 5.1 | `roca-detector` | `roca/detectors/rapido.py` (nuevo), `roca/live/detect.py`, `scripts/fabrica/exportar_onnx.py` (nuevo), `scripts/fabrica/bench_ola5.py` (nuevo; partes `--offline` y `--vivo`), `scripts/validate_pferd.py` (opción del modelo propio), `pyproject.toml` (`onnx`) | `tests/ola5/test_offline_rapido.py` (parte detector), `tests/ola5/test_modelo_propio.py` | — | pendiente |
| 5.2 | `roca-voz` | `roca/live/voice.py`, la parte `--voz` de `bench_ola5.py` | `tests/ola5/test_voz_rapida.py` | — | pendiente |
| 5.3 | `roca-integrador` | `roca/live/engine.py`, `scripts/run_live.py`, `roca/offline/session.py` (reutilizar detecciones y defecto `rapido`), `scripts/run_video.py` | `tests/ola5/test_offline_rapido.py` (parte reutilización), las latencias de §1 | 5.1 | pendiente |
| 5.4 | `roca-verificador` | `docs/fabrica/VERIFICACION.md` | todas las de §1 y las suites completas | 5.1–5.3 | pendiente |

**Olas internas:**
- 5.1 y 5.2 en paralelo, porque no comparten ficheros.
- Después, 5.3.
- Después, 5.4. Los fallos vuelven a su dueño, como en las olas anteriores.

**Antes de lanzar, el usuario:**
1. copia el modelo con ajuste fino a `modelos/<proyecto>/`;
2. confirma si se puede instalar `onnx` (pip, una vez).

Sin el modelo, la ola se puede lanzar igual: 5.1 deja el camino preparado y probado con un modelo de juguete.

## 7. Interfaces que piden los tests (`tests/ola5/`)

```python
# roca/detectors/rapido.py  (roca-detector)
class RapidoVideoDetector:
    def __init__(self, fps: float, horse: str = "guided", horse_every: int = 1, device: str = "auto", **kw): ...
    def detect_video(self, path: str, frames: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """-> horse_kp (F,26,2), horse_conf (F,26), rider_kp (F,18,2), rider_conf (F,18), píxeles con distorsión."""
# session.json: "detectors": {"type": "rapido", ...}   (documentado en el docstring de roca/offline/session.py)

# scripts/fabrica/exportar_onnx.py --config modelos/<proyecto>/config.yaml --out <ruta>.onnx
#   escribe <ruta>.onnx y <ruta>.json {"bodyparts", "input_size", "normalizacion", "mapping"?, "licencia"}

# roca/live/voice.py  (roca-voz)
MacSaySpeaker(voice="Paulina", rate=190, to_file_dir=None, precarga=False, silencio=False, cache_dir=None)
    .en_cache(clave) -> bool        # la frase del catálogo está preparada
    .history[i]["fuente"]           # "cache" (frase preparada) | "say" (frase nueva, se genera al momento)
    # silencio=True: mismo camino de reproducción, a volumen 0 (para los tests)

# roca/live/engine.py  (roca-integrador)
#   run_live(..., out_dir) escribe out_dir/detecciones_vivo/<cam>.npz con
#   frames (índice del vídeo grabado, creciente), horse_kp, horse_conf, rider_kp, rider_conf
```

Estado de la ola: `roca estado` incluye ahora `ola5-detector`, `ola5-voz` y `ola5-modelo`.
