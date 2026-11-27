# Sesión 12-11-2026: pista cubierta, dos teléfonos

Dos teléfonos en el extremo C (la cabecera de la pista), a unos 1,3 m de altura, mirando hacia A:

| Cámara | Teléfono | Objetivo | Focal calibrada | Posición (x, y, z) |
|---|---|---|---|---|
| `CAM_IPHONE` | iPhone 16 (vídeo de Luis) | ultra gran angular 2,22 mm f/2.2 (14 mm eq., de los metadatos) | 718 px | (37,6; 6,5; 1,3) m |
| `CAM_SAMSUNG` | Galaxy S25 SM-S931B (vídeo de Santiago) | no consta en los metadatos | 866 px (≈16 mm eq.) | (37,8; −2,8; 1,3) m |

Coordenadas de pista (`roca/arena.py`): A en (0, 0) y C en (40, 0); K-E-H en y=+10 y F-B-M en y=−10. Las dos
cámaras están separadas 9,3 m.

## Sincronización (`sync.json`)

- **Metadatos.** El iPhone guarda la hora de inicio (07:20:40, `com.apple.quicktime.creationdate`) y el Samsung la
  de fin (`creation_time` = 07:29:10). Restando la duración del Samsung (444,5 s), empezó hacia las 07:21:45,
  unos 65 s después que el iPhone.
- **Audio.** La correlación cruzada en 21 ventanas da **64,684 s** sin deriva entre relojes. Es el valor que se usa.
- **Frecuencias reales.** El iPhone graba a 29,975 fps y el Samsung a 29,995 fps, con algún frame irregular.
  Si se alinearan por número de frame, al final habría unos 9 frames de error. Por eso los dos vídeos de `videos/`
  están **re-muestreados por marca de tiempo a 30,000 fps exactos** sobre un reloj común: T=0 es el arranque del
  Samsung, y el frame *i* de una cámara es el frame *i* de la otra (12.900 frames, 430 s, `offset_frames` = 0).
  Comprobado con el audio de los vídeos ya unificados: 2,5 ms de desfase mediano.
- Precisión: ±17 ms, que es medio frame. Además puede haber un sesgo de 10–20 ms, porque el sonido llega con distinto
  retardo a cada teléfono y cada uno tiene su propio retardo entre audio y vídeo. En las próximas grabaciones
  conviene un flash o una palmada visible al principio (docs/campo/VISITA_CAMPO.md).
- Estabilidad: el iPhone está fijo desde el segundo 3 y el Samsung se reacomoda 3–5 px hasta T≈40 s.
  `start_frame` = 240 (T=8 s). El iPhone se recoge hacia T≈430 s, así que `stop_frame` = 12780.

`videos/UNIFICADO_lado_a_lado.mp4`: las dos cámaras juntas con contador de tiempo y de frame, para revisar.

## Calibración (`calib/`)

No había tablero ChArUco, así que es una **autocalibración** con lo que se ve en la pista:

1. **Intrínsecos.** Focal del iPhone a partir de los metadatos (14 mm eq. → 713 px de partida, 718 px tras el
   ajuste). Focal del Samsung estimada con los datos, al no constar en sus metadatos. Distorsión prácticamente nula
   en los dos: ambos corrigen el gran angular por software.
2. **Pose de cada cámara por separado.** Letras A, B y H (centro de la placa, a una altura común que también se
   ajusta) y bases de las paredes del fondo (x=0) y lateral izquierda (y=−10). Píxeles en `calib/puntos.json`.
3. **Ajuste conjunto.** Añade 11 palos del slalom emparejados entre cámaras como puntos del suelo (z=0),
   33 puntos SIFT comunes y 900 puntos del jinete en frames simultáneos. El jinete lleva poco peso: con dos cámaras
   tan juntas, mucho peso en puntos en movimiento tuerce la orientación relativa (ver más abajo).

Resultado (`calib/ajuste_conjunto.json`):

| Comprobación | iPhone | Samsung |
|---|---|---|
| Letras (error de reproyección) | A 4,8 px · B 3,5 px · H 0,2 px | A 3,0 px · B 3,9 px |
| Bases de pared | fondo 2,2 px · lateral 1,4 px | fondo 0,9 px · lateral 4,9 px |
| Puntos del jinete | 2,2 px de mediana | |

Comprobaciones independientes de la geometría 3D:
- Los logotipos pintados del fondo y la placa A, triangulados con las dos cámaras, caen en la pared del fondo
  (x ≈ 0, y = −5,2 / 0,0 / +5,8 m).
- El jinete queda a 1,6–2,8 m de altura.
- Las alturas de las placas salen en torno a 1,2 m.

Imágenes de verificación: `calib/verificacion_*.jpg`, con la cuadrícula de la pista, las letras y los palos
proyectados sobre cada cámara.

### Validación con el pipeline de ROCA (clip de 15 s, T=40–55 s)

`session_validacion.json` usa `videos/clip_T40/` (los frames 1200–1649 de los vídeos unificados). Se procesó con
SuperAnimal (caballo) y RTMW (jinete), y el resultado está en `work_validacion/reconstruction.npz`:

- Reproyección media de 4,4 px; mediana de 4,2 px en el caballo y 4,1 px en el jinete.
- **Cascos a 0,00 m de altura** (p10–p90: −0,09 a 0,16 m), **cruz a 1,54 m** y **grupa a 1,52 m**.
  Son medidas físicamente correctas que no se usaron para calibrar.
- Cobertura del 13 %: con solo dos cámaras, cada punto tiene que verse bien en ambas. El caballo lejano y los
  puntos tapados por el propio caballo se pierden. Con 4–6 cámaras alrededor este problema desaparece.

### Caballo guiado por el jinete (18-11-2026)

El detector de cajas de SuperAnimal casi no encontraba al caballo en esta pista: en el clip, el caballo solo tenía
3D en 4 de 450 frames. Con `"horse": {"type": "rider_guided"}` (ver README) y la triangulación óptima de dos vistas:

| | Clip de 15 s | Sesión completa (7 min) |
|---|---|---|
| Frames con caballo en 3D (10+ puntos) | 133 de 450 | 2911 de 12.540 (23 %) |
| Frames con jinete en 3D | — | 4306 (34 %) |
| Reproyección media | 4,1 px | 2,7 px |
| Alturas mediana: cascos / cruz / nuca | 0,06 / 1,44 / 2,0 m | 0,18 / 1,56 / 2,03 m |

El límite ahora es la geometría: en cada cámara el caballo no está a la vista la mitad del tiempo y el 3D exige
las dos a la vez. Los cascos a 18 cm de mediana en la sesión completa reflejan el error de profundidad al fondo de
la pista con cámaras bajas. Vista previa del clip: `PREVIEW_caballo_guiado.mp4`.

Tiempo en este Mac: 2 h 05 min para las dos cámaras. Después se añadió la búsqueda espaciada cuando no hay nadie a
la vista, que en esta sesión debería reducirlo bastante.

### Etiquetado (preparado)

`seleccion.json` contiene los 40 frames más útiles para etiquetar, unas 4 veces más difíciles que la media.
El proyecto está en `etiquetado/pista_2026-11-12/`, prellenado con las detecciones para que solo haya que corregir:

```bash
source .venv-dlc/bin/activate
python scripts/label_tool.py serve etiquetado/pista_2026-11-12      # abre http://127.0.0.1:8765
python scripts/label_tool.py export etiquetado/pista_2026-11-12 --horse data/etiquetado/labeled-data --rider data/etiquetado/rider
```

Estas etiquetas manuales son **datos propios** y sirven para el producto.

Pseudo-etiquetas: `data/prototipo_no_comercial/pseudo_pista_2026-11-12/labeled-data`, con 72 imágenes y solo los
12 puntos que SuperAnimal define bien. **Derivan de SuperAnimal (licencia no comercial): solo para el prototipo,
nunca para el modelo del producto.**

### Limitaciones

- **Cámaras bajas y juntas.** A 1,3 m de altura, un píxel equivale a mucho en profundidad en el fondo de la pista:
  a 25 m, ~0,7 m en el suelo. Con solo 9 m entre cámaras, la profundidad 3D en la mitad lejana de la pista tiene
  bastante más error que la posición lateral. Para medir figuras o pisadas en toda la pista hace falta más altura
  (2–3 m) y cámaras repartidas alrededor (docs/campo/VISITA_CAMPO.md).
- **Pared derecha y placa H.** Solo la ve el iPhone y la base de esa pared no es fiable: tablones inclinados y en
  sombra. Por eso no se usa. La H se calcula con la misma altura que A y B, y si en realidad está más baja, el
  suelo cerca de la pared derecha en la vista del iPhone puede tener unos 10–20 cm de error.
- **Palos más cercanos.** Los dos palos a ~7 m de las cámaras quedan a 10–27 px, unos 20–25 cm. Son sensibles a la
  altura exacta de las cámaras.
- **Medidas de la pista.** Se asume 20×40 con las letras sobre la valla. Con medidas reales (láser) de la valla y
  las letras, la calibración mejoraría directamente.

## Uso

```bash
source .venv-dlc/bin/activate
python scripts/run_video.py sesiones/pista_2026-11-12/session_validacion.json --solo-3d   # clip de 15 s (T=40-55 s)
python scripts/run_video.py sesiones/pista_2026-11-12/session.json                        # sesión completa
```

El detector del caballo (SuperAnimal) va a ~1,5–2 s/frame en la CPU de este Mac. La sesión completa
(2 × 12.540 frames) son ~12 h aquí; con la GPU del PC (docs/tecnico/ENTRENAMIENTO_PC.md) es mucho menos.
Para probar más rápido: `"stride": 2` en `session.json`.

`calib/metodo/` guarda los scripts usados (en bruto, con rutas de trabajo temporales) para rehacer la calibración.
