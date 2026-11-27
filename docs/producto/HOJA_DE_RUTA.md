# Hoja de ruta de ROCA: del prototipo al producto comercial

**Objetivo final.** Un sistema instalado en la pista, con cámaras fijas, que sigue al caballo y al jinete en 3D
y **le dice al jinete por audio, en el momento, qué debe corregir** de su recorrido. Al terminar, el entrenador
recibe un informe con la nota orientativa y las áreas de mejora.

**Punto de partida (noviembre de 2026).**
- El "cerebro" funciona sobre vídeo grabado: sincronización, calibración con las letras, detección 2D,
  triangulación, métricas, nota por reglas e informe web.
- Probado con datos sintéticos, con PFERD (1,5 cm de error 3D con 10 cámaras) y con la primera grabación propia
  (dos móviles, pista cubierta de Medellín, 12-11-2026).

**Restricciones que marcan el plan.**
1. **Es un producto comercial.** SuperAnimal-Quadruped (el detector del caballo actual) y PFERD solo permiten uso no
   comercial. El modelo que se venda tiene que entrenarse con **datos propios** o con material con licencia
   comercial. Hoy sirven para el prototipo y para validar internamente, pero no pueden ir en el producto.
2. **Hay pocos vídeos propios** y acceso, de momento, a un solo club. El plan tiene que sacar el máximo de pocos
   caballos y pocas grabaciones.

---

## 1. Cómo conseguir un modelo propio con pocos vídeos

Ninguna técnica sola basta; combinadas, sí. Por orden de impacto:

### 1.1 Datos sintéticos (la palanca más grande cuando faltan vídeos)

Renderizar caballos 3D con jinete en la pista, con las etiquetas exactas gratis: el renderizador sabe dónde está
cada uno de los 26 puntos.
- **Modelo 3D de caballo** con esqueleto, comprado con **licencia comercial** en una tienda de recursos 3D.
  Cuidado: SMAL/hSMAL, el modelo académico habitual, no es comercial.
- **Animación:** paso, trote, galope, transiciones y paradas, a partir de animaciones compradas o hechas a mano, con
  variaciones de velocidad y postura de cabeza y cuello.
- **Variedad aleatoria en cada imagen** ("domain randomization"):
  - pelaje (tordo, castaño, alazán, negro…), tamaño y crines;
  - luz, sombras y contraluces;
  - posición, altura y objetivo de cámara;
  - desenfoque de movimiento y ruido de compresión de móvil;
  - **fondos sacados de nuestras propias grabaciones** de pista vacía.
- **Herramienta:** Blender, que es software libre y deja las imágenes renderizadas como nuestras, con scripts en Python.
- **Resultado:** decenas de miles de imágenes etiquetadas sin un solo clic.
- **Limitación:** el modelo entrenado solo con sintético falla en lo real (el "salto de dominio"). Por eso se combina
  con 1.2 y 1.3, y la prueba final es siempre sobre vídeo real.

### 1.2 Multiplicar cada grabación real

Lo que ya tenemos y hay que aprovechar al máximo:
- **Etiquetado multivista** (`label_tool.py`): un clic en dos cámaras y el punto se proyecta a todas. Con 4 cámaras,
  cada frame etiquetado da 4 imágenes de entrenamiento.
- **Pseudo-etiquetas con nuestro propio modelo** (`make_pseudolabels.py`): el modelo v1 detecta y, donde 3 o más
  cámaras coinciden en 3D, ese punto se convierte en etiqueta para las cámaras que fallaron. Cada ronda mejora la
  siguiente ("autoentrenamiento"). Con 2 cámaras rinde poco; con 4 o más rinde mucho.
- **Aprendizaje activo** (`select_frames.py`): etiquetar a mano solo los frames donde el modelo duda.
- **Aumento de datos:** volteos (intercambiando izquierda y derecha), cambios de color y brillo, recortes y escalas, y
  desenfoque. Ya está en el entrenamiento estándar.

### 1.3 Preentrenamiento sin etiquetas con nuestros propios vídeos

Horas de vídeo de la pista sin etiquetar son fáciles de conseguir: basta con dejar grabando. Con aprendizaje
autosupervisado, la red aprende "cómo se ve un caballo en esta pista" antes de ver una sola etiqueta. Alternativa:
partir de un modelo base público con **licencia que permita uso comercial** (por ejemplo, DINOv2 se publica con
licencia Apache-2.0). **Verificar la licencia vigente de cada modelo base antes de usarlo.**

### 1.4 Conjuntos de datos públicos, solo si su licencia lo permite

Hay datasets de poses de animales con caballos (AP-10K, APT-36K, Horse-10, Animal Kingdom…). **No hay que suponer
nada:** cada uno tiene su licencia y muchos son no comerciales. Se revisan uno a uno y solo entran los que permitan
uso comercial. Mientras tanto, no se usan en el modelo del producto.

### 1.5 Atajo opcional: licenciar SuperAnimal

La licencia comercial se negocia con la Prof. Mackenzie Mathis o con la oficina de transferencia tecnológica de la
EPFL. Si el precio es razonable, permite lanzar antes y sustituirlo después por el modelo propio. Ojo: usar
SuperAnimal "solo para etiquetar" datos con los que entrenar un modelo comercial probablemente también requiere esa
licencia.

### 1.6 Con qué datos reales se puede empezar (realista)

| Fuente | Qué aporta | Esfuerzo |
|---|---|---|
| Este club: todos los caballos y jinetes que acepten | 5–15 caballos, distintos pelajes; mañana y tarde (luz distinta) | Bajo: ya hay acceso |
| Sesiones de 20–30 min con 2–4 móviles bien colocados | ~50.000 frames por sesión y cámara (la mayoría sin etiquetar, sirven para 1.3) | Bajo |
| 2–3 clubes más de la zona, a través de contactos del club | Otras pistas, otras luces y caballos | Medio |
| Jinetes que graban con su móvil, con consentimiento | Variedad de ángulos y caballos | Medio (protocolo de grabación y app sencilla) |
| La propia instalación piloto (fase 5) | Datos continuos de cada uso, con consentimiento | Automático una vez instalado |

**Volumen objetivo del modelo v1:** unos 1.500–3.000 frames reales etiquetados (de 10 o más caballos), más
20.000–50.000 sintéticos. Con la herramienta multivista son unas 20–40 horas de etiquetado repartidas en
varias semanas. Etiquetar 40 frames lleva 1–2 horas.

**Regla de oro de la validación:** siempre hay **caballos completos reservados** que nunca se usan para entrenar.
La precisión se mide solo con ellos.

---

## 2. Hoja de ruta por fases

Duraciones orientativas con una persona dedicada; las fases se solapan.

### Fase 0. Prototipo (hecho / en curso)
- Pipeline completo sobre vídeo grabado, calibración con letras y sincronización de móviles.
- Caballo guiado por el jinete: el 3D del caballo pasó de 4 a 133 frames en el clip de prueba, y la detección es
  8 veces más rápida.
- Triangulación óptima con dos cámaras.
- **Pendiente:** terminar de procesar la sesión del 12-11, preparar el etiquetado y optimizar la búsqueda de
  personas en frames vacíos.

### Fase 1. Datos y modelo propio v1 (semanas 1–8)

| Paso | Entregable | Criterio de éxito |
|---|---|---|
| 1.1 Protocolo de grabación y consentimiento | Hoja de consentimiento (uso comercial, Ley 1581) y guía de grabación con móviles | Firmado por cada jinete y propietario |
| 1.2 Grabaciones en el club | 4–6 sesiones, 10+ caballos, 3–4 móviles a 2–3 m, palmada inicial | Cada caballo visto en 2+ cámaras a la vez |
| 1.3 Generador sintético | Escena de pista en Blender, caballo con licencia comercial, 26 puntos de ROCA, 20k+ imágenes | Etiquetas exactas y variedad de pelajes y luces |
| 1.4 Etiquetado real | 1.500+ frames con `label_tool.py`; caballos de validación reservados | Revisado frame a frame |
| 1.5 Entrenamiento v1 | Modelo ligero tipo RTMPose (licencia Apache) entrenado con sintético + real, exportado a ONNX | Iguala o supera a SuperAnimal en los caballos reservados; menudillos, cruz y cadera bien definidos |
| 1.6 Rondas de autoentrenamiento | v2 y v3 con pseudo-etiquetas de 3+ cámaras | Mejora medible en cada ronda |
| 1.7 Jinete | Decidir: RTMW tras revisión legal, o modelo propio con datos propios + sintético | Licencia aclarada |

### Fase 2. Motor en vivo sobre vídeo grabado (semanas 4–12)

Todo se desarrolla "reproduciendo" grabaciones como si fueran en directo, sin necesidad de ir a la pista.
- Lectura frame a frame, sincronizada por marca de tiempo, para N cámaras.
- Modelos en TensorRT/ONNX en GPU NVIDIA. **Objetivo: 50 fps por cámara con 4 cámaras.**
- Suavizado causal (Kalman solo hacia delante) y métricas en ventanas deslizantes.
- Seguimiento de la reprise: en qué ejercicio va el jinete.
- **Criterios:** latencia de la imagen al dato **< 300 ms**, y resultados equivalentes al análisis completo grabado.

### Fase 3. Motor de avisos por audio (semanas 8–14, con un entrenador)
- Catálogo de unas 20 frases cortas en español y en positivo: "manos abajo", "mira a la letra",
  "cierra el círculo", "prepara la transición en K", "mantén el galope", "nuca adelante"…
- Reglas: prioridad (seguridad > aire > figura > postura), como mucho 1 aviso cada 4–5 s, nunca en momentos
  delicados y avisos anticipados en la reprise.
- Voz generada en el PC de la pista, sin internet.
- **Validación:** el entrenador revisa vídeos con los avisos que habría dado el sistema y marca acierto o fallo.
  **Criterio: ≥ 80 % de avisos con los que el entrenador está de acuerdo y < 1 aviso falso por minuto.**

### Fase 4. Instalación en la pista (semanas 10–14 + plazo de compra)

| Elemento | Especificación |
|---|---|
| Cámaras | 4–6 cámaras IP, 2K, 50 fps, obturación rápida, PoE y PTP; global shutter si el presupuesto lo permite |
| Montaje | Soportes fijos a 2–3 m alrededor de la pista, protegidos de polvo y lluvia |
| Red | Switch PoE y cable Ethernet (nada de WiFi para las cámaras) |
| Cálculo | PC con GPU NVIDIA tipo RTX 4070 o superior, y SAI |
| Audio | Auricular inalámbrico o de conducción ósea con alcance a toda la pista |
| Software | Comprobación diaria de cámaras y sincronización; aviso si una cámara se ha movido; recalibración con las letras |

Antes de comprar, se prueba 1 cámara del modelo elegido en la pista: luz, desenfoque y latencia.

### Fase 5. Piloto en el club (semanas 14–20)
- Primero **sin audio**: el sistema solo registra y se comparan sus avisos con lo que dice el entrenador.
- Después **con audio**, con 3–5 jinetes habituales. Se mide si mejoran.
- **Visita con juez:** 10+ reprises puntuadas para calibrar la nota (`compare_judges.py`).
- Cada sesión, con consentimiento, alimenta los datos de la fase 1 (rueda de datos).

### Fase 6. Producto (meses 5–9)
- **Instalación repetible:** kit de cámaras, guía de montaje y calibración guiada en menos de 1 hora.
- **App para el entrenador:** elegir jinete, caballo y reprise; empezar y parar; ver en directo; informes
  históricos y evolución.
- Gestión de datos y privacidad: borrado, exportación y consentimientos.
- **Legal:** licencias de todos los componentes, términos de uso, contratos con clubes y textos propios en lugar de
  copiar los de las hojas del reglamento.
- Segundo y tercer club: es la prueba de que el modelo generaliza a otras pistas.

---

## 3. Indicadores para saber si vamos bien

| Área | Indicador | Objetivo |
|---|---|---|
| Detección 2D | Error en píxeles en caballos reservados | ≤ SuperAnimal en v1, la mitad en v3 |
| 3D | Error frente a medidas de referencia (cintas, mocap si se consigue) | < 5 cm cuerpo, < 8 cm cascos |
| Cobertura | % del tiempo con caballo completo en 3D | > 90 % con 4+ cámaras |
| Tiempo real | Latencia de la imagen al audio | < 300 ms |
| Avisos | Acuerdo con el entrenador / falsos por minuto | ≥ 80 % / < 1 |
| Nota | Diferencia con el juez por ejercicio | Dentro de la diferencia habitual entre dos jueces |

---

## 4. Riesgos y cómo reducirlos

| Riesgo | Mitigación |
|---|---|
| Pocos datos y poca variedad | Sintético + autoentrenamiento + rueda de datos de cada instalación; validar siempre con caballos reservados |
| Licencias (modelos, datasets, reglamento) | Solo material con licencia comercial verificada; revisión legal antes de vender |
| Avisos equivocados que frustran al jinete | Umbrales conservadores, validación con entrenador y modo solo registro antes del audio |
| Oclusiones con pocas cámaras | 4–6 cámaras alrededor de la pista; nunca dos juntas en el mismo extremo |
| Luz exterior (sol, contraluz) | Obturación fija rápida, cámaras con buen rango dinámico y datos de entrenamiento con todas las luces |
| Seguridad del jinete | Volumen moderado, frases cortas y nada de avisos en saltos o momentos de riesgo |
| Reglamento | Herramienta de entrenamiento: en competición no se permiten auriculares |

---

## 5. Lo que se necesita del equipo

| Qué | Cuándo |
|---|---|
| Permiso del club y consentimiento de jinetes y propietarios | Antes de la fase 1.2 |
| Etiquetado (o alguien formado para ello): ~20–40 h repartidas | Fase 1 |
| PC con GPU NVIDIA para entrenar (ya hay una GTX 1660 Ti; mejor una RTX para la fase 2) | Fases 1–2 |
| Compra de un modelo 3D de caballo con licencia comercial | Fase 1.3 |
| Un entrenador que revise avisos | Fase 3 |
| Presupuesto de hardware de pista | Fase 4 |
| Un juez para calibrar la nota | Fase 5 |
| Asesoría legal (licencias, datos personales, contratos) | Antes de vender |
