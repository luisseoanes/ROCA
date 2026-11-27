# Especificación (ola 4): reglas y avisos para jinetes amateurs adultos

**Decisión del usuario (27-11-2026).** ROCA es para **jinetes amateurs mayores de edad** que entrenan doma de
**Equitación de Trabajo** (reglamento RFHE 2026). La reprise de alevines deja de ser la referencia. Objetivo: que
ROCA corrija en el entrenamiento **mejor que un entrenador en el campo**.

Este documento amplía `ESPEC_TIEMPO_REAL.md`. Si se contradicen, manda este para las reglas y los avisos.

Fuentes, solo en local (excluidas de git por derechos de autor): `docs/documentacionDOMA/*.pdf`, con el texto
extraído en `docs/documentacionDOMA/txt/*.txt` (`scripts/fabrica/pdf2txt.swift` lo regenera):

| Documento | Para qué |
|---|---|
| `12-Reglamento-Equitacion-Trabajo-2026-def` | Categorías (Art. 17), penalizaciones y descalificaciones (Art. 19), escala 0–10, **hojas del Anexo II** (pág. 51 y siguientes) |
| `fei_manual_jueces_doma_2025` | Qué es correcto y qué es un fallo en cada aire y movimiento; *firewall* (nota ≤ 5, p. 25) |
| `usdf_glosario_juicio_2015` | Vocabulario del juicio: ritmo, tempo, incurvación, rectitud, contacto, impulsión |
| `fei_reglas_doma` | Reglamento FEI de doma: referencia para los criterios de juicio |
| `hnp_*`, `hiperflexion_*` | Posición cabeza-cuello y bienestar |

**Cada regla y cada aviso cita su fuente** (documento y página o artículo) en `docs/reglas/TRAZABILIDAD.md`. Lo
que no tenga fuente se marca "criterio de entrenamiento ROCA" y se justifica.

---

## 1. Qué significa "mejor que un entrenador en el campo"

Un buen entrenador tiene ojo, experiencia y tacto. ROCA no lo sustituye en eso. Gana en lo que se puede medir:

| Capacidad | Entrenador en el campo | ROCA (lo que hay que construir) |
|---|---|---|
| Ver todos los trancos desde todos los ángulos | Un punto de vista; se le escapan cosas | 4–6 cámaras, cada tranco |
| Medir | A ojo ("el círculo te sale grande") | En números: "12,1 m, debe ser 10"; transición a 2,8 m de la letra |
| Constancia | Se cansa, se distrae y habla con otros | Igual el minuto 1 que el 45 |
| Corrección inmediata | Grita desde el centro | Al oído, en < 1 s, una frase corta |
| **Confirmar que la corrección ha funcionado** | A veces | **Siempre**: "Bien, así" cuando el error se corrige (§3.4) |
| Prioridad | Variable | Por impacto en la nota y por seguridad (§3.2) |
| Conocer la hoja | Hay que recordarla | Sigue la reprise y anticipa ("Prepara: en K, trote") |
| Memoria y progreso | Notas sueltas | Sesión a sesión: qué mejora, qué no, qué trabajar (§4) |
| Reglas que descalifican | Puede no verlas | Avisa **antes** de que ocurran (mano derecha a 2 s, cascos en el borde de la pista) |

**Límites que ROCA debe reconocer y decir** (nunca avisar como si los midiera): boca y lengua, tensión, sudor,
cojera sutil, cambio de pie desunido sin cámaras rápidas, "expresión" o "brillo". En el informe van como "revisar con
el entrenador".

## 2. Reglas (agente `roca-reglas`)

### 2.1 Módulo `roca/reglas/`: una sola fuente de verdad
```python
roca/reglas/__init__.py      # API pública
roca/reglas/categorias.py    # Art. 17: categoría -> riendas, hoja, normas
roca/reglas/hojas/           # una por hoja del Anexo II: senior_iniciados.py, senior_intermedia.py,
                             # senior_domados.py y alevines.py (la actual, que se conserva para los tests)
roca/reglas/penalizaciones.py  # Art. 19: penalizaciones, descalificaciones y eliminaciones de la prueba de doma
roca/reglas/umbrales.py      # TODOS los umbrales de nota y de aviso, con fuente o justificación
```
```python
@dataclass
class Categoria:
    clave: str            # "senior_iniciados" | "senior_intermedia" | "senior_domados" | "alevines" | ...
    nombre: str
    riendas: str          # "dos_manos" | "una_mano_izquierda" | "a_elegir_sin_cambiar"
    hoja: str             # clave de la hoja del Anexo II
    fuente: str           # "Reglamento ET 2026, Art. 17, 1.2"
CATEGORIAS: dict[str, Categoria]
CATEGORIA_POR_DEFECTO = "senior_iniciados"

def hoja(clave: str) -> Hoja   # .movimientos (lista de Movement, como protocol.py), .conjunto, .max_puntos,
                               # .tiempo_limite_s, .ruta(perfil), .limites (BOUNDARIES), .fuente
```
- `roca/offline/protocol.py`, `roca/offline/scoring.py`, `roca/offline/segmentation.py`, `roca/offline/analysis.py` y `roca/live/*` leen de
  `roca/reglas/`. `protocol.py` se queda como capa de compatibilidad, para que los tests actuales no cambien.
- **Toda función que dependa de la categoría la recibe como parámetro**, con `senior_iniciados` por defecto.
  `session.json` y `run_live.py` llevan `"categoria"`.

### 2.2 Errores que hay que corregir (revisión del 27-11, comprobada con el reglamento)
| # | Reglamento | Ahora | Hay que |
|---|---|---|---|
| R1 | Art. 17: iniciados e intermedia montan **a dos manos**; solo domados va **a una mano** (izquierda). Art. 19: descalifica usar la mano derecha por delante de la izquierda, o más de 3 s al acortar | Descalifica a cualquiera con las manos juntas > 3 s | Aplicarlo solo con `riendas="una_mano_izquierda"`; en dos manos, nunca |
| R2 | Art. 19 / pág. 29: error de recorrido en doma −5, −5, el tercero descalifica | No hay penalización | Penalización por error de recorrido (circular a la mano contraria, saltarse una figura, figura en otra letra), con evidencia |
| R3 | Tercera caricia por delante de las riendas: descalificación | Se ignora | Aplicarla |
| R4 | Caída: **descalificación** (Art. 19) | Dice "eliminación" y cita a la FEI | Corregir el término y la cita; "eliminación" queda para maltrato y mal comportamiento |
| R5 | La nota ≤ 5 por un fallo grave es **criterio FEI** (manual de jueces 2025, p. 25), no artículo de ET | Presentado como norma | Citarlo como "criterio de juicio FEI" en la nota y en los textos de los avisos |
| R6 | Art. 19, descalificaciones detectables: los 4 cascos fuera de la pista, resistencia > 15 s, > 1 min en empezar tras la campana | No se detectan | Detectarlas en 3D, con evidencia y "revisar" si la confianza es baja |
| R7 | Arrear con la voz o chasquidos: −2 cada vez | "No evaluable" | Dejarlo preparado: detector de chasquidos sobre el audio de la grabación (los móviles graban audio), marcado `experimental` |

### 2.3 Hojas de seniors
- **Iniciados** (pág. 64–65, 19 ejercicios y conjunto A–E), **intermedia** y **domados**: ejercicio, letras, directrices,
  coeficiente, máximo, tiempo límite y nota artística.
- **Textos de la hoja**: el número y las letras tal cual. Los textos largos, resumidos con palabras propias; la hoja
  oficial está en el PDF.
- **Controles medibles por movimiento**: los que ya existen (círculo, línea, parada, transición, alargamiento, nuca)
  y, además, los nuevos de §2.4.
- **Ruta y `BOUNDARIES` de cada hoja**, para segmentar y para el seguimiento en vivo. La de iniciados va también en
  el generador sintético (`roca/data/synth.py`). Basta con la trayectoria del centro del caballo y el aire; la postura
  lateral de los movimientos nuevos se prueba con tests sintéticos específicos.

### 2.4 Controles nuevos (en 3D; ESPEC de la fusión para la precisión)
| Control | Medida | Fuente para el juicio |
|---|---|---|
| Cesión a la pierna | Ángulo del eje del caballo frente a la dirección de avance (debe ser casi paralelo a la línea, con desplazamiento lateral) y nuca ligeramente hacia el lado contrario | Hoja de iniciados, ej. 4; manual FEI |
| Travers (grupa dentro) | Ángulo grupa-espaldas frente a la trayectoria | Ej. 14 y 17 |
| Paso atrás | Número de pasos (4), regularidad y rectitud | Ej. 6 |
| Galope a la mano correcta / trocado | Mano del galope (secuencia de apoyos); **el trocado pedido por la hoja no es un error** | Ej. 12, 13, 15 y 16 |
| Cambio de pie | Que la mano cambie en la zona; simple (con trote o paso) o en el aire | Ej. 10, 12 y 15 |
| Círculos decrecientes | Tres círculos con 2 m menos de radio cada uno | Ej. 9 y 11 |
| Incurvación | Flexión lateral cabeza-cuello frente a la curvatura de la trayectoria (dentro, recta o contraincurvación) | Directrices "incurvación" |
| Regularidad y tempo | CV de la duración del tranco y frecuencia del tranco frente a la referencia del caballo | Conjunto A; manual FEI |

## 3. Avisos (agente `roca-avisos`)

### 3.1 Catálogo para amateurs adultos (≥ 35 frases, todas con fuente)
Se mantienen las actuales y se añaden, como mínimo:
- **Jinete:**
  - inclinación lateral o hombro caído ("Hombros nivelados");
  - cadera colapsada;
  - mirar dentro del círculo ("Mira dentro del círculo");
  - manos altas, abiertas o desniveladas;
  - codos;
  - rodilla agarrada (si se mide);
  - **a una mano (domados): mano derecha en las riendas > 1,5 s** ("Suelta la derecha"), aviso de **seguridad
    reglamentaria** antes de los 3 s que descalifican.
- **Caballo:**
  - nariz detrás de la vertical;
  - **nuca por debajo del punto más alto** (cuello encogido);
  - cabeza alta, contra la mano;
  - incurvación hacia fuera en el círculo;
  - pierde la rectitud (grupa fuera en la recta);
  - prisa (tempo alto) y falta de actividad (tempo bajo, con la referencia del propio caballo);
  - irregularidad.
- **Figura y reprise** (con la hoja):
  - círculos y círculos decrecientes;
  - diagonal y línea central;
  - esquinas cortadas;
  - transición fuera de la letra;
  - "Prepara: en K, trote" (**anticipados, activables**, a 6–9 m de la letra);
  - cesión y travers mal angulados;
  - paso atrás corto o torcido;
  - galope a la mano equivocada (salvo trocado pedido);
  - cambio de pie que no sale.
- **Seguridad:**
  - caballo rápido;
  - jinete descolocado o fuera;
  - **cascos cerca del borde de la pista** ("Cuidado, la pista"), porque los 4 fuera descalifican.

### 3.2 Prioridad por impacto
Primero va la seguridad (incluida la reglamentaria). Después, en este orden de puntos recuperables:
- coeficiente del ejercicio ×
- (deducción esperada + *firewall* si aplica).

Esa cuenta reutiliza `scoring.py` y `advice.py` para que el aviso y el informe digan lo mismo. Sin reprise, el orden
es aire > figura > caballo > jinete.

### 3.3 Modos y personalización (`Coach(modo=..., nivel=..., foco=...)`)
- **`modo`:**
  - `"libre"` (por defecto en entrenamiento): postura, aire y figura sin hoja;
  - `"reprise"`: sigue la hoja de la categoría, anticipa y simula la nota;
  - `"foco"`: el entrenador elige 1–3 áreas y solo se avisa de esas, más la seguridad.
- **`nivel`:** `"inicio"`, `"medio"` o `"avanzado"`. Mueve los umbrales: inicio = más tolerante y menos avisos (como
  mucho 1 cada 8 s); avanzado = como la nota.
- **Línea base del caballo:** la referencia de tempo y velocidad de cada aire sale de los 2 primeros minutos de la
  sesión (o de sesiones anteriores del mismo caballo). Así "prisa" y "falta de actividad" son relativas a ese caballo.

### 3.4 Refuerzo positivo
Si tras un aviso la métrica vuelve a estar bien en ≤ 6 s y se mantiene 2 s, se dice "Bien" o "Así, muy bien".
- Como mucho 1 cada 20 s.
- Nunca encima de otro aviso.
- Va en `cues.json` como `tipo="refuerzo"`.

### 3.5 Criterios de aceptación de los avisos (tests en `tests/live/`)
- **Cada frase del catálogo tiene un test sintético** con su error inyectado: detección ≥ 90 % en ≤ 2,5 s
  (≤ 1,5 s en seguridad).
- **0 avisos falsos por minuto** con el ideal, tanto con estados verdad como por la `Fusion` (≤ 0,3 con ruido de 4 cm).
- **Trocado:** el galope trocado pedido por la hoja de iniciados **no** genera "galope a la mano equivocada".
- **A dos manos** (iniciados): nunca hay aviso ni descalificación por "mano derecha". **A una mano** (domados): aviso a
  ≤ 1,5 s y descalificación solo > 3 s.
- **Refuerzo:** sale tras corregir y no se repite antes de 20 s.
- **Prioridad:** con dos errores a la vez, sale el de más puntos recuperables (test con dos errores inyectados).
- **Datos reales del 12-11** (`test_coach_real.py`): sin avisos con métricas `None` y ≤ 1 aviso por minuto no
  justificado.

## 4. Después de la clase (agente `roca-integrador`, con `roca-reglas` y `roca-avisos`)
El informe añade un **plan de entrenamiento**:
- las 3 prioridades de la sesión, por puntos recuperables;
- en cada una, qué se avisó, cuántas veces se corrigió (refuerzos), qué ejercicios hacer (`advice.py`) y su evolución
  frente a las sesiones anteriores del mismo binomio (`sesiones/*/work/` del mismo jinete y caballo).

## 5. Orden de trabajo (ola 4)
1. **En paralelo:**
   - `roca-reglas`: §2 completo, con `TRAZABILIDAD.md`.
   - `roca-avisos`: §3.1 (lo que no depende de las hojas nuevas), §3.3, §3.4 y los tests §3.5 que no necesiten las
     hojas.
2. **`roca-avisos`**, cuando `roca-reglas` esté listo: lo que depende de las hojas (anticipados, trocado, cambios de
   pie, cesión, travers, prioridad por puntos).
3. **`roca-integrador`:** `"categoria"`, `modo`, `nivel` y `foco` en `session.json` y `run_live.py`; plan de
   entrenamiento en el informe (§4).
4. **`roca-verificador`:** todo frente a esta especificación y frente a los PDFs.
