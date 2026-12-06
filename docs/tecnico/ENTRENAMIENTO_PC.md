# Ajuste fino del detector del caballo en el PC con GPU NVIDIA

En el PC solo se entrena. Todo lo demás está construido y probado en el Mac:
- revisión de etiquetas;
- división sin fugas;
- proyecto DeepLabCut con los aumentos;
- reanudación;
- ONNX comprobado;
- evaluación en un caballo no visto frente a SuperAnimal;
- paquete con huellas;
- instalación en el Mac y uso en el modo en vivo.

Se hace con **una orden por receta**, y la misma orden reanuda si se corta.

```
PC (Windows, GPU)                                        Mac (Apple Silicon)
receta.yaml ──► entrenar_caballo.py todo ──► paquete.zip ──► roca modelo-instalar --activar ──► roca live --caballo activo
                comprobar · datos · preparar · entrenar        huellas · paridad CPU/CoreML · velocidad
                exportar · evaluar · empaquetar
```

| Paso | Qué hace | Tiempo estimado (GTX 1660 Ti, 6 GB) |
|---|---|---|
| 1. Instalar | Python 3.12, PyTorch con CUDA y ROCA con DeepLabCut, onnx y pyyaml | 20–30 min |
| 2. Datos | Descargar PFERD (ID_1, ID_3, ID_5) y convertir | 1–2 h de descarga, ~20 min de conversión |
| 3. Prueba de humo | Receta `humo.yaml`: toda la cadena con 2 épocas | 10–15 min |
| 4. Ronda 0 | Receta `r0_pferd.yaml`: 60 épocas y detector de cajas | 3–6 h (1–2 h con una RTX de 12 GB) |
| 5. Llevar al Mac | Copiar el `.zip` (~290 MB) e instalarlo | 5 min |

## 1. Instalación (PowerShell)

Requisitos: driver NVIDIA reciente, [Python 3.12](https://www.python.org/downloads/) (marca "Add to PATH") y Git.

```powershell
git clone https://github.com/luisseoanes/ROCA.git
cd ROCA
py -3.12 -m venv .venv-dlc
.venv-dlc\Scripts\activate
python -m pip install --upgrade pip

# PyTorch con CUDA ANTES que ROCA (si no, pip instala la versión solo CPU)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[dlc,dev]"                 # DeepLabCut 3.0.x, onnx, pyyaml, pytest (licencias en pyproject.toml)
pip uninstall -y onnxruntime; pip install onnxruntime-gpu   # evaluación del ONNX en la GPU (sin ella, va en CPU)

python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
# Debe imprimir: True NVIDIA GeForce GTX 1660 Ti
python -m pytest tests\test_entrenamiento.py tests\test_entrenamiento_dlc.py -q     # 31 tests, ~1 min
```

`test_entrenamiento_dlc.py` entrena 2 épocas con un caballo dibujado y pasa por todos los pasos:
- exportación;
- evaluación;
- paquete;
- instalación;
- reanudación.

Si pasa, la cadena funciona en ese PC. La primera vez descarga los pesos de SuperAnimal; si no hay red, ese test
se salta.

## 2. Datos

```powershell
python scripts\download_pferd.py --demo                    # ID_1: el caballo de prueba
python scripts\download_pferd.py --subjects ID_3 ID_5      # entrenamiento; reanuda si se corta
python training\pferd_to_dlc.py inspect --dataset data\PFERD\dataset
python training\pferd_to_dlc.py convert --dataset data\PFERD\dataset --subjects ID_1,ID_3,ID_5 --every 40 `
    --out data\pferd_dlc\labeled-data
```

- **ID_1 se convierte también**, porque la receta lo reserva entero para la prueba (`prueba_caballos: [ID_1]`)
  y nunca entra en el entrenamiento. Ese caballo no visto da la cifra que vale.
- `convert` escribe `fuente.json` con la licencia de los datos (`no_comercial`), el caballo, la toma y la cámara de
  cada carpeta. La división y el linaje de licencias salen de ahí.
- Si los datos ya están en otro equipo, basta con copiar `data/PFERD/dataset/` (~60 GB, disco en exFAT).
- `inspect` debe mostrar `ID_3: 5 pruebas, 50 pares prueba/cámara, 50 con vídeo` e `ID_5: 7 pruebas, 70 ...`.
- **Marcadores que faltan.** En esos caballos esos puntos quedan sin etiquetar, y DeepLabCut los trata como
  desconocidos, no como error:
  - a ID_3 le faltan la nariz y la garganta;
  - a ID_5 le falta el ojo, y en el 70 % de los frames la cadera izquierda;
  - la punta de la cola no tiene marcador en PFERD.

## 3. Prueba de humo (antes de la ronda larga)

```powershell
python training\entrenar_caballo.py comprobar --receta training\recetas\humo.yaml --salida entrenos\humo
python training\entrenar_caballo.py todo      --receta training\recetas\humo.yaml --salida entrenos\humo
```

`comprobar` no toca nada. Revisa:
- Python, DeepLabCut, onnx y CUDA;
- la memoria de la GPU frente al lote de la receta;
- que las fuentes existen y llevan licencia;
- que los caballos de prueba están en los datos;
- el disco libre.

Si algo falla (CUDA, memoria, rutas o versiones), mejor que falle aquí que a las 4 horas.

## 4. Ronda 0: SuperAnimal ajustado con PFERD

```powershell
python training\entrenar_caballo.py todo --receta training\recetas\r0_pferd.yaml --salida entrenos\r0_pferd --dispositivo cuda
```

Si se corta la luz o se cierra la ventana, lanza **la misma orden**:
- los pasos hechos se saltan (`entrenos\r0_pferd\estado.json`);
- el entrenamiento sigue desde el último snapshot con su optimizador y su planificador.

Las épocas que faltan se calculan solas. Si cambias la receta, la orden se niega a mezclarla con la salida
anterior: usa otra `--salida`. Para repetir un paso ya hecho con la misma receta, `--rehacer exportar evaluar`
(por ejemplo, tras cambiar la tolerancia o reinstalar onnx).

Qué deja cada paso en `entrenos\r0_pferd\`:

| Paso | Salida | Qué mirar |
|---|---|---|
| `datos` | `datos\datos.md`, `division.json`, `revision.json` | Imágenes por parte y por caballo; frames descartados (pocos puntos, imagen que falta); etiquetas sospechosas (segmentos de pata fuera de 3× la mediana) |
| `preparar` | `proyecto\...\config.yaml`, `roca_entrenamiento.json` | Receta, linaje de licencias, versiones y commit de git: el modelo se puede reconstruir |
| `entrenar` | `proyecto\...\train\snapshot-*.pt` | Error de validación cada 5 épocas en la consola; el mejor snapshot lo elige la validación |
| `exportar` | `roca\caballo.onnx` + `caballo.json` | `comprobacion`: diferencia con PyTorch (debe ser ~0 px) |
| `evaluar` | `roca\evaluacion.md` + `.json` | **La cifra que vale**: ID_1, caballo no visto, frente a SuperAnimal |
| `empaquetar` | `paquete\roca_modelo_r0_pferd_<fecha>.zip` | El fichero que se lleva al Mac |

### Memoria de la GPU

- Con 6 GB (GTX 1660 Ti): `lote: 8` cabe justo. Si sale `CUDA out of memory`, baja a 6 en la receta (o a 4 y
  `detector.lote: 2`) y relanza.
- Con 12 GB (RTX 5070 o similar): `lote: 16`, unas 1–2 h.
- `comprobar` avisa si el lote no parece caber.

### Cómo leer `evaluacion.md`

Se evalúa el ONNX, el mismo fichero que usará el Mac, no el modelo de PyTorch. La evaluación incluye:

| Métrica | Qué es |
|---|---|
| Error mediano y p90 (px) | En imágenes de 1920×1088 de PFERD, 1 px ≈ 0,9 cm |
| NME | Error normalizado por el tamaño del caballo |
| PCK@0,05 y PCK@0,1 | Porcentaje de puntos dentro del 5 % y del 10 % de ese tamaño |
| Punto de trabajo (confianza ≥ 0,4) | Cuántos puntos se aceptan y cuántos se aceptan con error grande (los peligrosos para el 3D) |
| AUROC de la confianza | Si la confianza separa los puntos buenos de los malos; el modo en vivo se fía de ella |
| Intervalos de confianza | Por bootstrap sobre imágenes |

Además se compara con SuperAnimal punto a punto, con bootstrap pareado y en los puntos que los dos dan. Esta
comparación da el veredicto *mejor*, *peor* o *empate*.

**Aceptación** de `r0_pferd`: PCK@0,1 ≥ 0,85 en ID_1 y no peor que SuperAnimal. Si no se acepta, el paquete se
hace igual (para poder estudiarlo), pero `roca modelo-instalar` lo avisa.

## 5. Llevar el modelo al Mac

Copia `entrenos\r0_pferd\paquete\roca_modelo_r0_pferd_<fecha>.zip` (~290 MB) al Mac por disco o por red. Luego:

```bash
.venv-dlc/bin/python -m roca.cli modelo-instalar roca_modelo_r0_pferd_<fecha>.zip --activar
```

La instalación hace esto:
- comprueba la huella sha256 de cada fichero y se niega a instalar un paquete manipulado o incompleto;
- mide la paridad entre CPU y CoreML (mediana ≤ 1 px) y la velocidad;
- deja todo en `modelos/<nombre>/` (fuera de git).

Con `--activar` queda como modelo del caballo en vivo:

```bash
.venv-dlc/bin/python -m roca.cli live <sesión> --caballo activo
```

En el informe de después, `"horse": {"type": "dlc_project", "config": "modelos/<nombre>/config.yaml"}`. El
proyecto del paquete es un proyecto DeepLabCut completo: `validate_pferd.py --horse dlc_project` y
`analyze_videos` funcionan sobre él.

### Validación 3D con PFERD (opcional)

`evaluacion.md` mide el 2D. Para la cifra 3D (ID_1, trote, 6 cámaras), en el Mac o en el PC:

```powershell
$C6 = "23350,23348,23416,23417,23603,21386"
python scripts\validate_pferd.py --source detector --horse dlc_project --config modelos\r0_pferd\config.yaml `
    --clip 450 750 --cams $C6 --session-dir data\validacion\trote_450_750 --out data\validacion\roca_6c.json `
    --save-3d data\validacion\roca_6c.npz
python scripts\pferd_report.py          # -> web\data\pferd.js
```

## 6. Rondas siguientes

| Receta | Para qué | Licencia del modelo |
|---|---|---|
| `humo.yaml` | Comprobar el PC | — |
| `r0_pferd.yaml` | Definición anatómica de ROCA con mocap | `solo_prototipo` |
| `r1_pista.yaml` | Adaptarse a la pista con jinete, desde la ronda 0 (`inicio: roca`). Mezcla PFERD, etiquetas manuales ×3 y pseudo-etiquetas ×2 | `solo_prototipo` (hereda la ronda 0) |
| `comercial_rtmpose_m.yaml` | Camino al producto: RTMPose-m desde ImageNet, solo con datos propios | `revisar` (pesos ImageNet públicos; confirmar antes de vender) |

En `r1_pista.yaml`, cambia dos líneas antes de lanzarla:
- `paquete_inicio`, con el nombre real del `.zip` de la ronda 0;
- `prueba_caballos`, añadiendo un caballo de la pista.

Cómo se generan esos datos: [REENTRENAMIENTO.md](REENTRENAMIENTO.md).

### Licencias: el linaje viaja con el modelo

Cada modelo lleva su linaje en `caballo.json`, en el manifiesto del paquete y en el registro del proyecto. Gana
el componente más restrictivo:
- datos de PFERD (`no_comercial`) → `solo_prototipo`;
- pesos de SuperAnimal → `solo_prototipo`;
- datos propios (`propia`) con pesos ImageNet → `revisar`.

El linaje se hereda de ronda en ronda. Lo que sale de SuperAnimal o de PFERD no se puede vender, aunque después se
reentrene con datos propios. Por eso la receta comercial empieza desde ImageNet.

El modo en vivo avisa al cargar un modelo que no es `comercial`.

## Qué esperar

| Configuración | Error 3D medio (ID_1, trote, 6 cámaras) |
|---|---|
| 2D exacto | 0,22 cm |
| Detector simulado 3 px | 2,2 cm |
| Detector simulado 8 px | 6,7 cm |
| SuperAnimal sin ajustar | 23 cm (medido en el Mac; 6–10 cm en cabeza y patas, 37–57 cm en cruz, dorso y caderas por sesgo de definición) |
| ROCA ajustado con PFERD | *(objetivo: < 5 cm)* |

En PFERD, 1 px ≈ 0,9 cm (1920×1088, cámaras a ~15 m). En pista, con 4K y cámaras más cerca, el mismo error del
detector en píxeles se traduce en menos centímetros.

## Si algo falla

| Síntoma | Causa y solución |
|---|---|
| `torch.cuda.is_available()` da `False` | PyTorch sin CUDA: reinstala torch con `--index-url .../cu128` antes que ROCA |
| `CUDA out of memory` | Baja `lote` en la receta y relanza: reanuda sola |
| «se creó con otra receta» | Cambiaste la receta: usa otra `--salida` |
| «La división ha cambiado» | Cambiaron los datos después de `preparar`: usa otra `--salida` (el proyecto tiene que salir de esa división) |
| `comprobacion` del ONNX falla | Versión de torch o de onnx distinta de las probadas: anota las dos y avisa; no instales ese ONNX |
| `instalar`: «huellas» | El `.zip` llegó cortado o cambiado: vuelve a copiarlo |

## Herramientas de medida de la ronda 0 (opcional, ~20 min)

Reutilizan las detecciones guardadas en la caché de `validate_pferd.py`.

```powershell
# Suavizado Kalman frente a Butterworth con el mismo detector
python scripts\validate_pferd.py --source detector --horse superanimal --device cuda --clip 450 750 --cams $C6 `
    --session-dir data\validacion\trote_450_750 --smoother kalman --out data\validacion\superanimal_6c_kalman.json
# ¿Qué precisión tienen las pseudo-etiquetas?
python scripts\make_pseudolabels.py data\validacion\trote_450_750\session.json --eval
# ¿La selección de frames apunta a donde el detector falla de verdad?
python scripts\select_frames.py data\validacion\trote_450_750\session.json --joints horse --n 30 --eval
```

Qué deberías ver:
- **Kalman:** baja el error 3D medio, con un `ratio error/σ` cercano a 1.
- **Pseudo-etiquetas:** error mediano de pocos píxeles, frente a los ~27 px del detector.
- **Selección de frames:** correlación positiva, y más error en los frames elegidos que al azar.
