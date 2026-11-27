"""Ejercicios comunes a las hojas de seniors intermedia (pág. 66-68) y domados (pág. 69-71) del Anexo II.

Las dos hojas tienen los mismos 22 ejercicios, todos con coeficiente 1, y las notas de conjunto A-E con coeficiente 1:
22 x 10 + 5 x 10 = 270 = "Máximo 270 Puntos"; límite de tiempo 8'00". La hoja no fija letras: el jinete diseña la
reprise, que se valora en la nota E ("Presentación, música y diseño en reprise"). Por eso no hay ruta ni puntos de
paso: segmentar estas pruebas exige reconocer cada ejercicio en la trayectoria (pendiente), y hasta entonces se
analizan como sesión libre. Los aires de cada ejercicio sí son los de la hoja.
"""
from __future__ import annotations

from .comun import Movement

_C = ("canter_L", "canter_R")

_FILAS = [
    (1, "Entrada a galope. Parada. Inmovilidad. Saludo al presidente del jurado.",
     "Corrección de la entrada. Parada cargando en los posteriores. Inmovilidad.", _C + ("halt",)),
    (2, "Paso reunido en línea recta (mínimo 10 m).", "Impulsión, regularidad y reunión.", ("walk",)),
    (3, "Pirueta completa a mano derecha.", "Regularidad sin paso atrás, círculo de los posteriores lo más corto posible. Incurvación hacia dentro.", ("walk",)),
    (4, "Pirueta completa a mano izquierda.", "Como el ejercicio 3.", ("walk",)),
    (5, "Parada. Paso atrás (de 6 a 10 pasos) y salida al paso.", "Parada, regularidad, equilibrio, transición y salida sin perder impulsión.", ("walk", "halt")),
    (6, "Apoyo lateral hacia la derecha (mínimo 10 m).", "Incurvación en la dirección del movimiento.", ("walk",)),
    (7, "Apoyo lateral hacia la izquierda (mínimo 10 m).", "Incurvación en la dirección del movimiento.", ("walk",)),
    (8, "Serpentina de 3 bucles.", "Geometría. Incurvación. Regularidad. Fluidez.", ("trot",)),
    (9, "Dos cesiones a la pierna, una a cada lado (mínimo 10 m cada una).", "Geometría. Fluidez. Igualdad de las incurvaciones. Ritmo. Regularidad.", ("trot",)),
    (10, "Trote medio (mínimo 15 m).", "Transiciones. Trote medio con alargamiento. Rectitud.", ("trot",)),
    (11, "Parada, 6 pasos atrás y salida inmediata a galope a mano derecha.", "Aceptación de la parada. Regularidad en el paso atrás. Transición a galope. Rectitud.", ("halt", "canter_R")),
    (12, "Tres círculos a mano derecha: 20 m a galope largo, 15 m a galope medio y 10 m a galope de trabajo, con inicio y fin en el mismo punto.",
     "Corrección, equilibrio, regularidad; transiciones claras en el mismo punto. Incurvación.", ("canter_R",)),
    (13, "Cambio de mano.", "Calidad del cambio de mano: rectitud, ritmo y cadencia del galope.", _C),
    (14, "Tres círculos a mano izquierda: 20 m a galope largo, 15 m a galope medio y 10 m a galope de trabajo, con inicio y fin en el mismo punto.",
     "Corrección, equilibrio, regularidad; transiciones claras en el mismo punto. Incurvación.", ("canter_L",)),
    (15, "Dos círculos del mismo diámetro (máximo 10 m) en \"8\" con cambio de mano.", "Corrección, equilibrio, regularidad, incurvación. Cambio de mano al final del primer círculo. Rectitud.", _C),
    (16, "Media pirueta a mano izquierda.", "Equilibrio, incurvación. Empezar y terminar en el mismo punto.", ("canter_L",)),
    (17, "Cambio de mano.", "Calidad del cambio de mano: rectitud, ritmo y cadencia del galope.", _C),
    (18, "Media pirueta a mano derecha.", "Equilibrio, incurvación. Empezar y terminar en el mismo punto.", ("canter_R",)),
    (19, "Cambios de galope en tres lados: largo en el lado largo, reunido en el corto y largo en el siguiente lado largo.",
     "Transiciones equilibradas, amplitud y equilibrio de conjunto.", _C),
    (20, "Alargar y parar. Continuar el galope.", "Sumisión y rectitud.", _C + ("halt",)),
    (21, "Serpentina de 4 bucles con cambio de mano en cada cruce de la línea central.", "Impulsión, regularidad, precisión y calidad de los cambios de mano.", _C),
    (22, "Galope por la línea central. Parada, inmovilidad y saludo.", "Corrección, inmovilidad y posición de las cuatro patas.", _C + ("halt",)),
]


def movimientos() -> list[Movement]:
    return [Movement(n, "", text, dirs, coef=1, checks=[], gaits=g) for n, text, dirs, g in _FILAS]


CONJUNTO = [
    {"key": "A", "text": "Aires, franqueza y regularidad", "coef": 1},
    {"key": "B", "text": "Impulsión, deseo de avanzar, elasticidad de los trancos y flexibilidad del dorso", "coef": 1},
    {"key": "C", "text": "Sumisión y aceptación de la embocadura. Atención y confianza", "coef": 1},
    {"key": "D", "text": "Colocación y posición del jinete. Corrección del empleo de las ayudas", "coef": 1},
    {"key": "E", "text": "Presentación y nota artística: presentación, música y diseño de la reprise", "coef": 1, "medible": False},
]
