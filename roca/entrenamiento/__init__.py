"""Ajuste fino del detector del caballo: de las etiquetas al modelo ONNX que usa ROCA.

El entrenamiento corre en el PC con GPU NVIDIA (docs/tecnico/ENTRENAMIENTO_PC.md); todo lo demás está aquí y se
prueba en este Mac con un modelo de juguete (tests/test_entrenamiento*.py). La cadena completa:

    receta (training/recetas/*.yaml)
      -> fuentes de datos con su licencia (fuente.json)           datos.py, linaje.py
      -> revisión de etiquetas y división sin fugas               datos.py
      -> proyecto DeepLabCut con aumentos para caballo con jinete dlc.py
      -> entrenamiento (en el otro PC)                            dlc.py
      -> exportación a ONNX y comprobación frente a PyTorch       exportar.py
      -> evaluación del ONNX en caballos que nunca vio            evaluar.py
      -> paquete con huellas, linaje y métricas                   paquete.py
      -> instalación en el Mac y paridad con CoreML               scripts/instalar_modelo.py

Por qué así:
  * **Se evalúa lo que se entrega**: las métricas finales salen del ONNX, con el mismo recorte y la misma
    decodificación que usa el modo en vivo (`roca.detectors.onnx_pose`), no del modelo de PyTorch.
  * **Sin fugas**: las imágenes del mismo instante (varias cámaras) y del mismo caballo nunca se reparten entre
    entrenamiento y prueba. La prueba son caballos enteros que el modelo no ve.
  * **Licencia trazable**: cada modelo lleva el linaje de sus pesos de partida y de sus datos. Si algo es no
    comercial (SuperAnimal, PFERD, pseudo-etiquetas de SuperAnimal), el modelo sale marcado `solo_prototipo` y el
    modo en vivo lo avisa al arrancar (CLAUDE.md, regla 4).
"""
