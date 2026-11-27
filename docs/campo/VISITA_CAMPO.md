# Visitas de campo

Hacen falta como mínimo 2 visitas, y lo ideal son 3. La importante es la segunda. Si el club queda lejos,
la 1 y la 2 se pueden juntar llegando temprano a medir y montar.

| Visita | Duración | Para qué |
|---|---|---|
| 1. Reconocimiento | medio día, sin caballo | Medidas, sitio de las cámaras, permisos, prueba del detector |
| 2. Grabación piloto | 1 día | Calibración, vídeo real, validación de caballo y jinete, frames para reentrenar |
| 3. Reprises con juez | 1 día (2–3 si no hay competición) | Calibrar la nota |

## Visita 1: reconocimiento

- [ ] Medir la pista: 20×40 o 20×60, y la posición real de cada letra con un medidor láser. La
      calibración extrínseca depende de ellas (`roca/core/arena.py`).
- [ ] Elegir el sitio de las 6 cámaras: alrededor de la pista y a 2–3 m de altura. Cada letra tiene que
      verse desde varias cámaras, y nada (vallas, columnas, público) debe tapar al caballo.
- [ ] Luz: a qué hora entra sol directo, si hay contraluces y si en pista cubierta los focos parpadean
      en el vídeo.
- [ ] Logística: enchufes, si los trípodes pueden quedarse fijos y si hay wifi.
- [ ] Autorización escrita del club, del jinete y del propietario del caballo para grabar y usar las
      imágenes.
- [ ] Grabar 1 minuto con 1–2 cámaras y procesarlo en casa con `scripts/preview_detections.py`.

## Antes de la visita 2, en casa

- [ ] Calibración intrínseca de cada cámara con el ChArUco (`make_charuco.py`, `calibrate_intrinsics.py`).
- [ ] Todas las cámaras con la misma configuración: 4K, 50 fps, exposición manual, obturación de 1/500 o
      más rápida (para que las patas no salgan borrosas) y enfoque fijo.
- [ ] Prueba de sincronización: grabar con todas las cámaras, disparar el flash y pasar
      `python scripts/check_field.py prueba/`. Todas deben ver el flash (intensidad > 6).

**Qué llevar:** 6 cámaras, trípodes altos, baterías y tarjetas de repuesto, el ChArUco sobre una
superficie rígida, medidor láser, flash o linterna potente, cinta reflectante para el jinete, portátil
con ROCA instalado y 2 discos.

## Visita 2: grabación piloto

1. **Montar las cámaras** y grabar 10 s de la pista vacía con las letras visibles. Sirve para la
   calibración extrínseca (`calibrate_extrinsics.py --click`).
2. **Marcar al jinete** con cinta en hombro, cadera, rodilla y tobillo de los dos lados. Es la referencia
   para validar el detector del jinete.
3. **Grabar**, empezando y terminando cada toma con un flash que vean todas las cámaras:
   - paso, trote y galope a las dos manos, 2–3 minutos de cada uno;
   - una reprise completa, de 5–7 minutos;
   - si se puede, otro caballo u otro jinete: la variedad de pelajes mejora el reentrenamiento.
4. **Antes de desmontar:**
   `python scripts/check_field.py toma1/ --write-session toma1/session.json`. Revisa fps, resoluciones,
   que el flash se vea en todas, la nitidez y la exposición, y deja el `session.json` con los desfases.
   Si hay avisos, se repite la toma allí mismo.
5. **Copiar todo a los 2 discos.**
6. **Anotar** la posición y la configuración de cada cámara, y si alguna se movió (en ese caso hay que
   volver a calibrarla).

Con este material se cubren el procesado del vídeo real, el etiquetado y las pseudo-etiquetas
(docs/tecnico/REENTRENAMIENTO.md) y la validación del jinete.

## Visita 3: reprises con juez

- Grabar 10 o más reprises de distintos binomios, **que un juez puntúe con su hoja**. Si hay dos jueces,
  mejor: su acuerdo entre sí es la referencia para ROCA.
- Las notas se introducen en la pestaña **Comparar con juez** del informe de cada reprise y se exportan.
  `python scripts/compare_judges.py jueces/*.json` calcula el acuerdo, el sesgo por ejercicio y el
  acuerdo entre jueces.

## Colocación de las cámaras para el modo en vivo

Lo aprendido con la grabación del 12-11 (dos móviles a 1,3 m de altura, los dos en el extremo C):

- **Altura: 2,5–3 m o más** (trípode alto, poste o grada). A 1,3 m el plano de la cruz del caballo casi pasa por la
  cámara y una sola cámara no puede situar al caballo; el error con una cámara crece como (distancia/altura)², así
  que subir de 1,3 a 3 m lo divide por unas 5.
- **Repartidas alrededor de la pista**: esquinas y laterales. **Nunca dos en el mismo extremo**: con las dos en C
  el ángulo entre ellas es pequeño en media pista y el caballo se pierde al pasarles al lado.
- Con el montaje del 12-11, en el tramo 60–210 s el aire solo se pudo estimar el 34 % del tiempo y el talón y la
  mano casi nunca (no pasan la fiabilidad mínima). Con 6 cámaras altas y repartidas el sintético da cobertura 3D
  completa.
- Mínimo práctico: 2 cámaras en esquinas opuestas (p. ej. A-F y C-H); mejor 4 (las cuatro esquinas) o 6 (más B y E).
- Al empezar, un **flash o una palmada visible** para medir el desfase real de cada cámara (ver Visita 2).

