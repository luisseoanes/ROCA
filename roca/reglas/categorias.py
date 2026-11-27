"""Categorías de Equitación de Trabajo (Art. 17 del Reglamento ET 2026, pág. 18-21): riendas, hoja y normas.

ROCA es para jinetes amateurs adultos (seniors): la categoría por defecto es senior iniciados. Lo que cambia entre
categorías y afecta a la nota o a las descalificaciones es, sobre todo, cómo se llevan las riendas:
  * "dos_manos": cuatro riendas a dos manos (iniciados, intermedia, alevines e infantiles, que siguen las normas de
    iniciados). La regla de la mano derecha del Art. 19 NO se aplica: las dos manos van en las riendas.
  * "una_mano_izquierda": dos riendas en la mano izquierda (domados). Descalifica poner la mano derecha por delante
    de la izquierda o usarla más de 3 s al acortar las riendas (Art. 19, pág. 23).
  * "a_elegir_sin_cambiar": a una mano (izquierda) o a dos, sin cambiar durante la prueba (jóvenes jinetes).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .fuentes import reglamento

DOS_MANOS = "dos_manos"
UNA_MANO_IZQUIERDA = "una_mano_izquierda"
A_ELEGIR = "a_elegir_sin_cambiar"


@dataclass
class Categoria:
    clave: str            # "senior_iniciados" | "senior_intermedia" | "senior_domados" | "alevines" | ...
    nombre: str
    riendas: str          # "dos_manos" | "una_mano_izquierda" | "a_elegir_sin_cambiar"
    hoja: str             # clave de la hoja del Anexo II (roca.reglas.hojas)
    fuente: str           # "Reglamento ET 2026, Art. 17, 1.2"
    normas: list[str] = field(default_factory=list)
    una_mano_descalifica: bool = False   # intermedia: llevar las riendas a una mano descalifica (Art. 17, 1.3)
    digitalizada: bool = True            # la hoja está en roca/reglas/hojas/
    pendiente: str = ""                  # dudas de lectura que debe confirmar un juez


CATEGORIAS: dict[str, Categoria] = {c.clave: c for c in [
    Categoria("senior_iniciados", "Seniors iniciados", DOS_MANOS, "senior_iniciados",
              reglamento("Art. 17, 1.2, pág. 19"),
              normas=["Caballos a dos manos con 4 riendas (a los farolillos y al hierro).",
                      "Cambios de pie simples o en el aire, siempre iguales (y hoja, pág. 65: los distintos del "
                      "primero, nota 2).",
                      "Jinetes de 18 años o más (cap. II, 1.1, pág. 17); caballos de 5 a 7 años."]),
    Categoria("senior_intermedia", "Seniors intermedia", DOS_MANOS, "senior_intermedia",
              reglamento("Art. 17, 1.3, pág. 19"),
              normas=["Únicamente a dos manos y cuatro riendas; hacerlo de otra manera es motivo de descalificación."],
              una_mano_descalifica=True,
              pendiente="La hoja (pág. 68) dice 'eliminación' por llevar las riendas a una mano; el Art. 17, 1.3 dice "
                        "'descalificación'."),
    Categoria("senior_domados", "Seniors domados", UNA_MANO_IZQUIERDA, "senior_domados",
              reglamento("Art. 17, 1.4, pág. 19"),
              normas=["Dos riendas a una mano (la izquierda: Art. 19, pág. 23).", "Caballos de 6 años o más."],
              pendiente="El Art. 17, 1.4 dice 'a una mano' sin decir cuál; la izquierda sale del Art. 19 (pág. 23) "
                        "y de jóvenes jinetes (Art. 17, 2, 'mano izquierda')."),
    Categoria("alevines", "Alevines", DOS_MANOS, "alevines", reglamento("Art. 17, 6, pág. 20"),
              normas=["Las mismas normas que senior iniciados (a dos manos).", "Reprise de alevines."]),
    Categoria("infantiles", "Infantiles", DOS_MANOS, "infantiles", reglamento("Art. 17, 5, pág. 20"),
              normas=["Las mismas normas que senior iniciados."], digitalizada=False),
    Categoria("jovenes_jinetes", "Jóvenes jinetes", A_ELEGIR, "jovenes_jinetes", reglamento("Art. 17, 2, pág. 19"),
              normas=["A una mano con dos riendas (izquierda) o a dos manos con cuatro, sin cambiar durante la prueba."],
              digitalizada=False),
    Categoria("juveniles", "Juveniles", DOS_MANOS, "juveniles", reglamento("Art. 17, 3, pág. 19-20; hoja, pág. 56"),
              normas=["La hoja de juveniles (pág. 56) dice 'deben usar ambas manos para sostener las riendas'."],
              digitalizada=False,
              pendiente="El Art. 17, 3 (pág. 19) permite 4 riendas a dos manos o 2 en la izquierda; la pág. 20 dice "
                        "'las mismas normas que seniors iniciados' y la hoja, ambas manos. Contradictorio."),
    Categoria("potros_4", "Potros de 4 años", DOS_MANOS, "potros_4", reglamento("Art. 17, 1.1, pág. 18"),
              normas=["A dos manos con 4 riendas. Cambios de pie simples."], digitalizada=False),
]}

CATEGORIA_POR_DEFECTO = "senior_iniciados"
# Categoría del sintético antiguo: la reprise de alevines, con la que se construyeron `synth.simulate_ride` sin `hoja`
# y los tests anteriores a la ola 4. NO es la categoría por defecto: `analysis.analyze` sin `categoria` usa
# CATEGORIA_POR_DEFECTO (senior iniciados). CATEGORIA_COMPAT solo se usa de forma explícita: los tests y
# `pipeline.run_poc` la pasan al analizar ese sintético, y `scoring.score` la supone si recibe un análisis
# guardado antes de la ola 4, que no trae la clave "hoja" (entonces todo se analizaba con la hoja de alevines).
CATEGORIA_COMPAT = "alevines"


def tiene_hoja(clave: str | None = None) -> bool:
    """¿La categoría tiene su hoja del Anexo II digitalizada en roca/reglas/hojas/? Las que no (infantiles, juveniles,
    jóvenes jinetes, potros de 4 años) no se pueden puntuar: se analizan como sesión libre (VERIFICACION V2). Una hoja
    de diseño libre (intermedia, domados) sí cuenta como digitalizada; si tiene letras lo dice `Hoja.tiene_ruta`.
    Una clave desconocida lanza KeyError, como `categoria()`."""
    from .hojas import HOJAS
    c = categoria(clave)
    return bool(c.digitalizada) and c.hoja in HOJAS


def categoria(clave: str | None = None) -> Categoria:
    clave = CATEGORIA_POR_DEFECTO if clave is None else clave
    try:
        return CATEGORIAS[clave]
    except KeyError:
        raise KeyError(f"Categoría desconocida: {clave!r}. Categorías: {', '.join(CATEGORIAS)}") from None
