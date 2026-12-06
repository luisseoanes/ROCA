"""Linaje de licencias de un modelo: de qué pesos parte y con qué datos se entrena.

ROCA es un producto comercial (CLAUDE.md, regla 4). Un modelo hereda la licencia más restrictiva de todo lo que
toca: los pesos de partida y cada fuente de datos. Este módulo lo calcula para que nadie tenga que acordarse:
el resultado viaja en el `.json` del modelo ONNX y en el paquete, y `run_live` avisa al arrancar si el modelo es
`solo_prototipo`.

Tres estados, de más a menos permisivo:
  * `comercial`: todo lo que toca permite el uso comercial y está documentado.
  * `revisar`: nada lo prohíbe expresamente, pero hay algo sin aclarar (p. ej. pesos preentrenados en ImageNet,
    cuyas condiciones de uso de las imágenes son de investigación). Hace falta revisión legal antes de vender.
  * `solo_prototipo`: algo es no comercial (SuperAnimal, PFERD, datos derivados de ellos). No puede ir al producto.
"""
from __future__ import annotations

from dataclasses import dataclass, field

COMERCIAL, REVISAR, SOLO_PROTOTIPO = "comercial", "revisar", "solo_prototipo"
_ORDEN = {COMERCIAL: 0, REVISAR: 1, SOLO_PROTOTIPO: 2}

# Licencias de datos que se aceptan en fuente.json, y el estado que implican.
LICENCIAS_DATOS = {
    "propia": COMERCIAL,            # grabaciones propias con consentimiento firmado para uso comercial (Ley 1581)
    "cc-by": COMERCIAL,             # CC BY 4.0 y similares: comercial con atribución
    "revisar": REVISAR,
    "no_comercial": SOLO_PROTOTIPO,  # PFERD, datasets académicos no comerciales
}

# Pesos de partida conocidos. La clave es `modelo.inicio` de la receta.
INICIOS = {
    "superanimal_quadruped": (SOLO_PROTOTIPO, "pesos de SuperAnimal-Quadruped (DeepLabCut Model Zoo): licencia no "
                                              "comercial; la comercial se negocia con la EPFL (HOJA_DE_RUTA §1.5)"),
    "imagenet": (REVISAR, "backbone con los pesos preentrenados públicos de su arquitectura (HRNet/ResNet: ImageNet "
                          "vía timm; CSPNeXt: los de DeepLabCut, de origen MMPose): el código es Apache/MIT, pero las "
                          "imágenes con que se preentrenaron son de uso de investigación; revisión legal antes de vender"),
}
# Detector de cajas (solo carril de después). Con SuperAnimal parte de sus pesos; si no, de los de torchvision
# entrenados en COCO (anotaciones CC BY 4.0, imágenes de Flickr con licencias diversas).
DETECTOR_INICIOS = {
    "superanimal_quadruped": (SOLO_PROTOTIPO, "detector de cajas de SuperAnimal-Quadruped: licencia no comercial"),
    "imagenet": (REVISAR, "detector de torchvision preentrenado en COCO: revisar licencias de las imágenes"),
}


@dataclass
class Linaje:
    """Linaje acumulado. `motivos` explica cada restricción con su origen, para el informe y el paquete."""
    estado: str = COMERCIAL
    motivos: list[str] = field(default_factory=list)
    componentes: list[dict] = field(default_factory=list)

    def anadir(self, tipo: str, nombre: str, estado: str, motivo: str) -> None:
        if estado not in _ORDEN:
            raise ValueError(f"estado de licencia desconocido: {estado}")
        self.componentes.append({"tipo": tipo, "nombre": nombre, "estado": estado, "motivo": motivo})
        if estado != COMERCIAL:
            self.motivos.append(f"{tipo} «{nombre}»: {motivo}")
        if _ORDEN[estado] > _ORDEN[self.estado]:
            self.estado = estado

    def a_dict(self) -> dict:
        return {"estado": self.estado, "motivos": list(self.motivos), "componentes": list(self.componentes)}

    @classmethod
    def de_dict(cls, d: dict) -> "Linaje":
        return cls(d.get("estado", REVISAR), list(d.get("motivos", [])), list(d.get("componentes", [])))


def estado_de_datos(licencia: str) -> str:
    try:
        return LICENCIAS_DATOS[licencia]
    except KeyError:
        raise ValueError(f"licencia de datos desconocida: «{licencia}» (válidas: {sorted(LICENCIAS_DATOS)})") from None


def linaje_de(inicio: str, fuentes: list[dict], linaje_inicio: dict | None = None) -> Linaje:
    """Linaje de un entrenamiento.

    `inicio`: clave de INICIOS, o "roca" si se continúa desde un modelo ROCA anterior (entonces `linaje_inicio` es
    el linaje de ese modelo y se hereda entero: un modelo ajustado con SuperAnimal sigue siéndolo aunque la ronda
    nueva solo use datos propios).
    `fuentes`: [{"nombre", "licencia", "motivo"?}] de cada fuente de datos usada en entrenamiento o validación.
    """
    lin = Linaje()
    if inicio == "roca":
        if not linaje_inicio:
            raise ValueError("para continuar desde un modelo ROCA hace falta su linaje (paquete o .json del modelo)")
        prev = Linaje.de_dict(linaje_inicio)
        lin.anadir("pesos", "modelo ROCA anterior", prev.estado,
                   "hereda el linaje del modelo de partida" + (f": {'; '.join(prev.motivos)}" if prev.motivos else ""))
        lin.componentes.extend({**c, "heredado": True} for c in prev.componentes)
    else:
        if inicio not in INICIOS:
            raise ValueError(f"inicio desconocido: «{inicio}» (válidos: {sorted(INICIOS)} o roca)")
        estado, motivo = INICIOS[inicio]
        lin.anadir("pesos", inicio, estado, motivo)
    for f in fuentes:
        estado = estado_de_datos(f["licencia"])
        lin.anadir("datos", f["nombre"], estado, f.get("motivo") or f"licencia de datos «{f['licencia']}»")
    return lin
