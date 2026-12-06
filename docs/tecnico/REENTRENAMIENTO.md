# Reentrenamiento eficiente de los detectores (caballo y jinete)

ROCA tiene 6 cámaras calibradas, y eso cambia cómo se etiqueta. Un punto marcado en 2 cámaras se triangula
y se proyecta en las otras 4. Además, los puntos en los que coinciden varias cámaras se pueden usar como
etiquetas sin que nadie haga clic. Con esto bastan **150–200 frames etiquetados a mano por sesión, en
1–2 días**. Sin ello harían falta 500–1000 frames y alrededor de una semana.

## Rondas

| Ronda | Datos | Etiquetado manual | Resultado esperado |
|---|---|---|---|
| 0. PFERD | Mocap de PFERD (`training/pferd_to_dlc.py`) | ninguno | Desaparece el sesgo de definición de SuperAnimal (de 23 cm a menos de 5–8 cm en PFERD) |
| 1. Pista | 150–200 frames elegidos, marcados en 2 vistas y proyectados a 6 | 1–2 días | ~1.000 imágenes adaptadas a los caballos, la luz y los arreos reales |
| 2. Pseudo-etiquetas | Puntos con 3+ cámaras de acuerdo, proyectados a todas | ninguno | Miles de imágenes más, sobre todo de los casos en que una cámara fallaba |
| 3. Repetir 1–2 | Con el modelo nuevo, sobre sesiones nuevas | ~0,5 días por sesión | Hasta que el error deje de bajar |

Cada ronda es una receta de `training/recetas/` y parte del modelo anterior (`inicio: roca` con
`paquete_inicio: <.zip de la ronda anterior>`). Así no vuelve a empezar desde SuperAnimal y bastan ~25 épocas en
lugar de 60. Cómo se entrena, evalúa y lleva al Mac cada ronda: [ENTRENAMIENTO_PC.md](ENTRENAMIENTO_PC.md).

## Paso a paso

```bash
# 0. Sesión ya detectada (las detecciones quedan en caché)
python scripts/run_video.py sesion/session.json --solo-3d

# 1. Elegir qué frames etiquetar: donde las cámaras no coinciden, con posturas variadas y algunos al azar
python scripts/select_frames.py sesion/session.json --n 40 --out sesion/seleccion.json

# 2. Etiquetar en el navegador. Viene prellenado con el detector: sólo se corrige lo que esté mal
python scripts/label_tool.py prepare sesion/session.json --selection sesion/seleccion.json --out etiquetado/s1
python scripts/label_tool.py serve etiquetado/s1          # http://127.0.0.1:8765
#    --caballo: nombre del caballo (la división reserva caballos enteros para la prueba)
#    --licencia: propia (por defecto), cc-by, revisar o no_comercial. Queda en fuente.json y viaja con el modelo
python scripts/label_tool.py export etiquetado/s1 --horse data/etiquetado/labeled-data --rider data/etiquetado/rider \
    --caballo Lucero

# 3. Pseudo-etiquetas del resto de la sesión. Su licencia se hereda del detector que las produjo: con
#    SuperAnimal o «guided» son no_comerciales (solo prototipo), aunque las imágenes sean propias
python scripts/make_pseudolabels.py sesion/session.json --out data/pseudo/labeled-data --caballo Lucero

# 4. Reentrenar desde el modelo anterior, con PFERD incluido para que no olvide lo aprendido. En el PC:
#    en training/recetas/r1_pista.yaml, paquete_inicio = .zip de la ronda 0 y un caballo de la pista a la prueba
python training/entrenar_caballo.py todo --receta training/recetas/r1_pista.yaml --salida entrenos/r1_pista

# 5. En el Mac
roca modelo-instalar roca_modelo_r1_pista_<fecha>.zip --activar
```

Las carpetas de etiquetas llevan un `fuente.json` con:
- la licencia;
- el tipo (manual, pseudo o mocap);
- el caballo, la toma y la cámara de cada carpeta.

Una carpeta sin `fuente.json` se trata como `no_comercial`. Así, nada sin licencia declarada acaba por error en un
modelo comercial. La receta puede declararlo en la fuente (`licencia:`, `caballo:`); si contradice al manifiesto,
la orden se para.

### Herramienta de etiquetado

- Cada punto vive en 3D. Un clic en una vista corrige el punto sobre ese rayo y conserva la profundidad.
  Con un segundo clic en otra cámara se triangula, y las 6 vistas se actualizan.
- Con un solo clic, las demás cámaras muestran la **línea epipolar**: el punto tiene que estar sobre ella.
  Esto ayuda mucho con las patas tapadas o cruzadas.
- Los puntos naranjas son del detector. Si están bien no se tocan. Al marcar el frame como revisado
  (Espacio) se dan por buenos.
- Teclas: ←/→ cambia de frame, ↑/↓ cambia de punto, X marca el punto como no visible, F amplía una vista,
  C encuadra el caballo y R muestra la imagen completa.
- Exporta a DeepLabCut (caballo, 26 puntos) y a COCO keypoints (jinete, 18 puntos).

### Pseudo-etiquetas: qué se acepta

Un punto 3D se convierte en etiqueta si cumple todo esto:
- lo ven **3 o más cámaras inlier**;
- tiene una reproyección de **8 px o menos**;
- está a **5 cm o menos** de la trayectoria suavizada.

Se proyecta con la distorsión real de cada cámara. Las vistas en las que el detector no dio el punto, o
lo dio lejos, quedan marcadas como **difíciles**. La mitad de los frames exportados se eligen por tener
más vistas difíciles, porque son las que más enseñan. Con `--eval` sobre una sesión de PFERD se mide el
error frente a los keypoints reales (docs/tecnico/ENTRENAMIENTO_PC.md, paso 6).

### Jinete

- El detector por defecto es **RTMW** (COCO-WholeBody, 133 puntos), que da talón, punta del pie y
  centro de la mano. Funciona sin ajustar. Primero hay que validarlo con la grabación piloto, poniendo
  cinta reflectante en hombro, cadera, rodilla y tobillo.
- Si hace falta ajustarlo, las etiquetas exportadas (`rider_manual.json`, `rider_pseudo.json`) están en
  formato COCO keypoints. Con ellas se ajusta RTMW en MMPose, se exporta a ONNX y se usa con
  `"rider": {"type": "rtmpose", "pose": "<modelo>.onnx", "pose_input_size": [192, 256]}`. El ajuste en
  MMPose no está automatizado en este repositorio.
- Las métricas nuevas del jinete son talón abajo, talón respecto a la cadera, línea
  hombro–cadera–talón, desnivel de manos y movimiento de la pierna. Aparecen en *Análisis → Posición del
  jinete*. Los umbrales de "Talón subido" y "Pierna adelantada/atrasada" son provisionales.

### Suavizado con incertidumbre

`"smoother": "kalman"` en el session.json activa un filtro de Kalman con suavizado RTS en 3D. Pesa cada
punto según su fiabilidad, descarta los saltos imposibles y devuelve la desviación típica de cada punto.
Esa desviación se usa para filtrar pseudo-etiquetas (`--max-std`) y para elegir frames. Hasta medirlo con
PFERD (`validate_pferd.py --smoother kalman`), el valor por defecto sigue siendo Butterworth.

## Calibrar la nota con jueces

En la pestaña **Comparar con juez** del informe se copian las notas del juez. La pestaña muestra la
diferencia media, el sesgo, el porcentaje de notas a ±0,5 y la correlación, y permite exportar un JSON.
`scripts/compare_judges.py` junta varias reprises, calcula el sesgo por ejercicio y, cuando hay varios
jueces en la misma reprise, el **acuerdo entre jueces**. Esa es la referencia realista: no se le puede
pedir a ROCA más acuerdo con un juez del que tienen los jueces entre sí.

## Base bibliográfica

- Ye et al., *SuperAnimal pretrained pose estimation models*, Nature Communications 2024: el ajuste
  desde SuperAnimal es 10–100 veces más eficiente en datos.
- Biderman et al., *Lightning Pose*, Nature Methods 2024, y su versión multivista con EKS no lineal
  (arXiv 2510.09903): pérdidas multivista y temporales, y suavizado de Kalman con incertidumbre.
- Feng et al., *Rethinking the Data Annotation Process for Multi-view 3D Pose Estimation*, WACV 2023:
  pseudo-etiquetas reproyectadas desde la triangulación, y el error de triangulación como criterio de
  aprendizaje activo.
- Kocabas et al., *Self-Supervised Learning of 3D Human Pose using Multi-view Geometry*, CVPR 2019.
- Liu y Ferrari, *Active Learning for Human Pose Estimation*, ICCV 2017. Taketsugu y Ukita, WACV 2024.
  El muestreo aleatorio es una base difícil de batir, y por eso una parte de la selección es al azar.
- Noone et al., *Towards Objective Judging in Dressage*, SSRN 2025: métricas del jinete sin marcadores
  alineadas con los criterios de competición.
