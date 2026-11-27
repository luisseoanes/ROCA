"""Motor de avisos del modo en vivo: decide qué corrección decir al jinete, cuándo y con qué prioridad
(ESPEC §4.4). Un aviso equivocado frustra y uno a destiempo puede ser peligroso: ante la duda, callar.

Cada regla mira una métrica de `LiveMetrics` y tiene umbral de entrada y de salida (histéresis):
  * se activa al pasar el umbral de entrada y se desactiva al volver por debajo del de salida;
  * solo es candidata si lleva activa `persist_s` seguidos y ahora mismo pasa el umbral de entrada;
  * con la métrica en None (dato no fiable) la regla se apaga: nunca se avisa con None.
Entre los candidatos listos:
  * seguridad > aire > figura > postura (PRIORITY_*); a igual prioridad, el que más se pasa del umbral;
  * dentro de la seguridad, por gravedad (SAFETY_RANK): jinete_fuera > caballo_rapido > cuidado_pista >
    suelta_derecha > jinete_descolocado. El más grave no espera a que termine de sonar uno menos grave (lo corta, y
    la evidencia lo dice en "corta"; solo respeta los GAIT_GAP_S desde el anterior); la caída y el desbocado cortan
    además cualquier corrección y, cuando cortan, no esperan nada (URGENT_GAP_S, verificación V9a). Mientras el
    jinete cae, o con una caída o un desbocado en su persistencia, no sale ninguna corrección ni «Al centro de la
    silla»;
  * causa antes que síntoma (_CAUSAS): «Manos a la misma altura» espera a una cadera colapsada o a una inclinación
    lateral activas, y «Pierna quieta», a una pierna fuera de sitio;
  * «Al centro de la silla» con umbral según la incertidumbre del dato (_descolocado_thr, V11);
  * como mucho un aviso cada `min_gap_s`, salvo seguridad y aire, que solo esperan GAIT_GAP_S (1,5 s) desde el
    anterior; nunca antes de que acabe de sonar la frase anterior (speech_s);
  * cada frase respeta su `cooldown_s` del catálogo;
  * una regla más prioritaria a punto de cumplir su persistencia hace esperar a las menos prioritarias;
  * silencio, salvo seguridad: en paradas, en los 3 primeros segundos con datos (6 s para mano y asiento, que
    usan una ventana de 3 s) y durante una transición de aire y los 2 s siguientes. Las rupturas de aire no se
    callan tras la transición: la transición es justamente el error del que avisan;
  * si una frase se repite, su cooldown se dobla (×2, ×4) mientras se repita en los últimos 2 min.
Umbrales por defecto: los de `roca/offline/scoring.py` donde existen (tronco 8°, pierna 12 cm, círculo, galope largo); ver
THRESHOLDS para los que se separan y por qué. `thresholds={"clave": (entrada, salida)}` los cambia; un número solo
cambia la entrada con la misma histéresis; None desactiva la regla.

`Coach.log` guarda cada candidato evaluado: cuándo empieza, si se emitió y, si no, por qué se descartó
("persistencia", "cooldown", "separacion", "prioridad", "silencio_transicion", "silencio_parada",
"dato_no_fiable", "fuera_de_contexto", "silencio_arranque", "silencio_caida" (al centro de la silla o una corrección
mientras el jinete cae), "recta_corta" (grupa con menos de 2 s seguidos en recta), "datos_escasos", "fuera_de_foco"). Para no llenar el registro se anota cada cambio de
motivo, no cada paso.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from ..reglas import umbrales as U
from ..reglas.categorias import categoria as _categoria
from ..reglas.hojas import TP
from ..reglas.hojas import hoja as _hoja
from .catalog import CATALOG, REFUERZOS
from .contracts import PRIORITY_GAIT, PRIORITY_SAFETY, Cue, LiveState
from ..core.arena import HALF_W, LENGTH
from .metrics import HALT_SPEED, LiveMetrics, arena_edge_distance

# Umbrales (entrada, salida), con su fuente en roca/reglas/umbrales.py (sección "avisos") y en
# docs/reglas/TRAZABILIDAD.md. "below" = el error es quedar por debajo.
THRESHOLDS: dict[str, tuple[float, float] | None] = {
    "lean_fwd_deg": U.AVISO_TRONCO_ADELANTE_DEG,
    "lean_back_deg": U.AVISO_TRONCO_ATRAS_DEG,
    "head_drop_deg": U.AVISO_CABEZA_CAIDA_DEG,
    "heel_down_deg": U.AVISO_TALON_DEG,
    "leg_fwd_m": U.AVISO_PIERNA_ADELANTE_M,
    "leg_back_m": U.AVISO_PIERNA_ATRAS_M,
    "hand_jitter_cm": U.AVISO_MANO_CM,
    "seat_bounce_cm": U.AVISO_ASIENTO_CM,
    "hnp_deg": U.AVISO_NARIZ_DEG,
    "circle_err_pct": U.AVISO_CIRCULO_PCT,
    "line_dev_m": U.AVISO_LINEA_M,
    "ext_ratio": U.AVISO_ALARGAMIENTO_RATIO,
    "overspeed_ms": U.AVISO_VELOCIDAD_MS,
    "rider_off": U.AVISO_JINETE_FUERA,
    "lat_lean_deg": U.AVISO_LATERAL_DEG,
    "collapse_deg": U.AVISO_COLAPSO_DEG,
    "shoulder_rot_in_deg": U.AVISO_HOMBROS_FUERA_DEG,
    "hand_height_m": U.AVISO_MANO_ALTA_M,
    "hands_gap_m": U.AVISO_MANOS_SEPARADAS_M,
    "hands_level_m": U.AVISO_MANOS_NIVEL_M,
    "elbow_out_m": U.AVISO_CODO_M,
    "leg_jitter_cm": U.AVISO_PIERNA_QUIETA_CM,
    "poll_height_m": U.AVISO_NUCA_M,
    "hnp_high_deg": U.AVISO_NARIZ_ALTA_DEG,
    "head_bend_in_deg": U.AVISO_CONTRAINCURVADO_DEG,
    "body_dev_deg": U.AVISO_GRUPA_DEG,
    "tempo_high_pct": U.AVISO_PRISA_PCT,
    "tempo_low_pct": U.AVISO_ACTIVIDAD_PCT,
    "irregularity_pct": U.AVISO_IRREGULAR_PCT,
    "two_hands_m": U.AVISO_MANO_DERECHA_M,
    "hoof_edge_m": U.AVISO_CASCOS_VALLA_M,
    "rider_lat_off_m": U.AVISO_DESCOLOCADO_M,
    "cesion_dev_deg": U.AVISO_CESION_DEG,
    "travers_deg": U.AVISO_TRAVERS_DEG,
    "transicion_tarde_m": U.AVISO_TRANSICION_TARDE_M,   # sobre lo recorrido menos velocidad × TRANSICION_LAG_S
    "anticipate_m": U.AVISO_ANTICIPO_M,      # rango [entrada, salida] de distancia a la letra (m)
    "trot_speed_ms": None,                   # p. ej. (2.5, 2.8): desactivado (depende del caballo)
}
# Persistencia propia de algunas reglas (el resto, persist_s)
PERSIST_S = {"suelta_derecha": 0.9,      # aviso a ≤ 1,5 s (ESPEC_AMATEUR §3.5); descalifica a los 3 s
             # caída y caballo desbocado: la métrica ya es una media de 1 s (y la velocidad, dos medidas que tienen que
             # coincidir); con 1 s más de persistencia la caída salía a 1,5-1,6 s, por encima de la ESPEC (V1)
             "jinete_fuera": 0.5, "caballo_rapido": 0.4,
             # el rebote del asiento ya es una cota inferior sobre 3 s (lock-in): con 1 s más salía a 2,4-2,7 s (V3);
             # con 0,5 s, 9/10 (un tramo en que la cota pasa el umbral a 2,28 s salía a 2,8 s); con 0,2 s, 10/10 a
             # 1,48-2,48 s, sin más avisos falsos (V14)
             "acompana_cadera": 0.2,
             # falta de impulsión (desactivada por defecto): la velocidad ya es una media de 1 s y la regla exige 2 s
             # en recta sin frenar; con 1 s más salía a 2,6 s al empezar una recta
             "mas_impulsion": 0.5,
             # manos separadas a dos manos: una caricia (una mano al cuello 1-2 s, permitida; la cuenta R3) no es
             # «junta las manos». Con 1 s, el demo de alevines lo decía justo al acabar la caricia de 1,2 s
             "manos_juntas": 1.8,
             "cuidado_pista": 0.5, "jinete_descolocado": 1.0,
             "ritmo_tranquilo": 1.0, "mas_actividad": 1.0, "ritmo_regular": 0.5,
             # anticipados y eventos de figura (ya medidos sobre una ventana): basta con que se den
             "prepara_transicion": 0.0, "prepara_parada": 0.0, "prepara_cambio": 0.0,
             "paso_atras_corto": 0.2, "paso_atras_recto": 0.2, "esquina": 0.2, "transicion_tarde": 0.3,
             "cesion_paralela": 0.6, "travers_grupa": 0.4, "galope_mano": 0.8, "cambio_pie": 0.3}
OVERSPEED_S = 0.5          # caballo_rapido: media de la velocidad del filtro...
OVERSPEED_TRACK_S = 0.6    # ... y de la trayectoria (cruz triangulada), las dos por encima del umbral
MIN_DATA_FRAC = 0.7        # F12: fracción mínima de estados con el dato fiable durante la persistencia
CURVE_LEAN_DPS = 30.0      # F12: con más giro, el rumbo instantáneo sesga el tronco adelante/atrás: no se avisa
CURVE_DPS = 12.0           # en curva (mira dentro, incurvación)
STRAIGHT_DPS = 5.0         # en recta (grupa)
TEMPO_STRAIGHT_DPS = 10.0
# grupa_recta (V5): solo en una recta de verdad, lejos de las esquinas y con la posición dentro de la pista. Para
# hablar, además, el rumbo de los últimos 2 s (cubiertos al menos 1,8 s) no puede variar más de 8° en total
GRUPA_STRAIGHT_S = 2.0
GRUPA_HEADING_RANGE_DEG = 8.0
GRUPA_CORNER_M = 4.0       # no se juzga a menos de 4 m de una esquina del cercado (se prepara o sale del giro)
GRUPA_EDGE_M = 0.25        # la cruz al menos 25 cm dentro de la valla (la pisada va a 0,6 m): fuera, la posición falla
_CORNERS = np.array([(0.0, -HALF_W), (0.0, HALF_W), (LENGTH, -HALF_W), (LENGTH, HALF_W)])
STABLE_GAIT_S = 3.0        # tempo e irregularidad: aire estable desde hace 3 s
BASELINE_S = 120.0         # la línea base del caballo sale de los 2 primeros minutos (ESPEC_AMATEUR §3.3)
BASELINE_MIN_S = 15.0      # segundos de datos por aire para fijarla
REFUERZO_WINDOW_S = 6.0    # §3.4: la métrica vuelve a estar bien en ≤ 6 s...
REFUERZO_HOLD_S = 2.0      # ... y se mantiene 2 s
REFUERZO_COOLDOWN_S = 20.0
INSIDE_ARENA_S = 3.0       # cuidado_pista: solo tras 3 s con los cascos dentro (no al entrar por A)
NIVELES = {"inicio": 1.25, "medio": 1.1, "avanzado": 1.0}   # tolerancia: × la distancia del umbral
NIVEL_GAP_S = {"inicio": 8.0}                              # inicio: como mucho un aviso cada 8 s
# riendas de roca.reglas.categorias -> las del Coach ("a elegir" no se sabe: sin reglas de manos)
_RIENDAS = {"dos_manos": "dos_manos", "una_mano_izquierda": "una_mano", "una_mano": "una_mano"}
# Umbrales que el nivel no toca (seguridad, reglamentarios, contexto) y los que se escalan "al revés" (el error es
# quedar por debajo de un valor positivo: más tolerante = más bajo)
_NO_SCALE = {"transicion_tarde_m", "overspeed_ms", "rider_off", "two_hands_m", "hoof_edge_m", "rider_lat_off_m", "ext_ratio",
             "anticipate_m", "trot_speed_ms", "poll_height_m"}
_SCALE_DOWN = {"heel_down_deg", "travers_deg"}
_SAMPLE_KEY = {"tronco_adelante": "lean", "tronco_atras": "lean", "mira_adelante": "head_drop",
               "talon_abajo": "heel", "pierna_atras": "leg_off", "pierna_cincha": "leg_off", "nariz_adelante": "hnp",
               "cabeza_alta": "hnp", "hombros_nivelados": "lat_lean", "cadera_colapsada": "collapse",
               "mira_dentro": "sh_rot", "manos_altas": "hand_h", "manos_juntas": "hands_gap",
               "manos_nivel": "hands_lvl", "codos_pegados": "elbow_out", "nuca_arriba": "poll_h",
               "incurva_dentro": "head_bend", "grupa_recta": "body_dev", "jinete_descolocado": "rider_off",
               "suelta_derecha": "two_hands", "cuidado_pista": "hoof_edge", "manos_quietas": "hand",
               "pierna_quieta": "heel_rel", "acompana_cadera": "seat"}
_REFUERZABLES = {"ritmo_tranquilo", "mas_actividad", "ritmo_regular", "linea_recta", "circulo_grande",
                 "circulo_pequeno"}
_ANTICIPADOS = ("prepara_transicion", "prepara_parada", "prepara_cambio")
_EN_PARADA = ("paso_atras_corto", "paso_atras_recto", "prepara_parada")   # se dicen con el caballo parado
# Gravedad dentro de la seguridad (verificación V1, ola 4): menor = más grave. El más grave no espera a que termine
# de sonar uno menos grave (lo corta: WebSpeaker manda la seguridad al momento y la página corta la frase en curso) y
# gana si salen a la vez. Una caída o un caballo desbocado (URGENTES) cortan además cualquier corrección; las otras
# frases de seguridad sí esperan a que termine una corrección (verificación F8: no se pisan las frases).
SAFETY_RANK = {"jinete_fuera": 0, "caballo_rapido": 1, "cuidado_pista": 2, "suelta_derecha": 3,
               "jinete_descolocado": 4}
URGENT = {"jinete_fuera", "caballo_rapido"}
URGENT_GAP_S = 0.0        # un aviso urgente que corta la frase anterior no espera nada (V9a)
DESCOLOCADO_SIGMAS = 3.0  # «Al centro de la silla»: sigmas de la medida por encima de la salida (V11, _descolocado_thr)
# Causa antes que síntoma (V14): mientras la causa está activa, el síntoma espera ("prioridad"). Colapsar la cadera o
# inclinarse de lado baja una mano (las manos se desnivelan); mover la pierna de sitio se ve también como pierna que se
# mueve. Corregida la causa, el síntoma suele desaparecer; si sigue, se dice después
_CAUSAS = {"manos_nivel": ("cadera_colapsada", "hombros_nivelados"),
           "pierna_quieta": ("pierna_atras", "pierna_cincha")}
_CAT_ORDER = {"seguridad": 0, "aire": 1, "figura": 2, "caballo": 3, "jinete": 4}   # sin reprise (§3.2)
TRANSICION_LAG_S = 1.5    # retraso con que el Coach reconoce un aire nuevo (ventana de 1,5 s + votación)
GAIT_PERSIST_S = 0.5       # ruptura de aire: tiempo con el aire equivocado (además del retardo del estimador); con 1 s
# salía a 2,4-2,6 s del cambio de aire, por encima de los 2,5 s de ESPEC_AMATEUR §3.5 (V3); con 0,7, a 1,76-2,28 s, justo
# en el límite (V14); con 0,5, a 1,56-2,08 s, sin más avisos falsos (0 en 33,9 min de ideal con 2, 4 y 6 cm de ruido, 0
# por la Fusion de 2 y 6 cámaras, demo con los mismos 19 avisos). El aire confirmado ya lleva su antirrebote (0,4 s)
GAIT_MARGIN_S = 2.5        # no se juzga el aire en los primeros 2,5 s de un ejercicio (transición de entrada)
SILENCE_AFTER_TRANSITION_S = 2.0
TRANSITION_DEBOUNCE_S = 0.4
ESCALATE_WINDOW_S = 120.0
# Avisos de aire (decisión del usuario, 26-11, ESPEC §3): no esperan a min_gap_s, solo a que termine de sonar la
# frase anterior. Romper el aire es lo que más penaliza y dura pocos segundos.
GAIT_GAP_S = 1.5
# Duración estimada de una frase (verificación F8): arranque de `say` (0,42 s medido por roca-voz) + palabras a
# 2,8/s (la estimación de WebSpeaker) + margen. Ningún aviso sale antes de que acabe de sonar el anterior.
SPEECH_START_S = 0.45
SPEECH_WPS = 2.8
SPEECH_MARGIN_S = 0.3
GAIT_STALE_S = 1.0         # sin aire medido durante 1 s, el aire confirmado se olvida
WARMUP_S = 3.0             # al empezar, el filtro de la fusión aún converge y las ventanas están a medio llenar
_LONG_WINDOW_RULES = {"manos_quietas", "acompana_cadera", "ritmo_regular"}   # ventana de 1,5·window_s: esperan además esa ventana
_ORDER = {"walk": 0, "trot": 1, "canter": 2}
_GAIT_BREAK = ("mantener_galope", "mantener_trote", "vuelve_trote", "vuelve_paso")
# reglas que solo existen en un tramo de la reprise (círculo, línea, galope largo...): su None es "fuera de
# contexto", no "dato no fiable"
_CONTEXT_RULES = set(_GAIT_BREAK) | {"circulo_grande", "circulo_pequeno", "linea_recta", "alarga_galope",
                                     "mas_impulsion", "prepara_transicion", "prepara_parada", "acompana_cadera",
                                     "jinete_fuera", "mira_dentro", "incurva_dentro", "grupa_recta",
                                     "ritmo_tranquilo", "mas_actividad", "ritmo_regular", "manos_juntas",
                                     "manos_nivel", "suelta_derecha", "cuidado_pista", "prepara_cambio",
                                     "transicion_tarde", "esquina", "cesion_paralela", "travers_grupa",
                                     "paso_atras_corto", "paso_atras_recto", "galope_mano", "cambio_pie"}


def speech_s(text: str) -> float:
    """Segundos estimados desde que se manda la frase hasta que termina de sonar."""
    return SPEECH_START_S + len(text.split()) / SPEECH_WPS + SPEECH_MARGIN_S


def _fam(g: str) -> str:
    return "canter" if g.startswith("canter") else g


@dataclass
class _RuleState:
    active: bool = False
    t_on: float = 0.0
    emitted: bool = False      # se emitió en este episodio
    last_reason: str | None = None
    value: float | None = None


class Coach:
    """Cumple CoachProto. `update(state)` devuelve 0 o 1 avisos."""

    def __init__(self, fps: float, catalog: dict | None = None, min_gap_s: float = 4.5, persist_s: float = 1.0,
                 thresholds: dict | None = None, window_s: float = 2.0, reprise: bool = True,
                 modo: str | None = None, nivel: str = "avanzado", foco: list[str] | tuple | None = None,
                 riendas: str | None = None, categoria: str | None = None, linea_base: dict | None = None,
                 refuerzo: bool = True, anticipar: bool | None = None):
        """ESPEC_AMATEUR §3.3:
          categoria  clave de roca.reglas.categorias (por defecto CATEGORIA_POR_DEFECTO, senior iniciados): fija la
                     hoja que se sigue y cómo se llevan las riendas.
          modo       None (por defecto: "reprise" si la hoja de la categoría tiene ruta, "libre" si no: intermedia y
                     domados la diseña el jinete), "libre" (sin hoja), "reprise" (sigue la hoja: avisos de figura,
                     aire, anticipados) o "foco" (solo las áreas de `foco` más la seguridad, sin hoja). reprise=False
                     equivale a modo="libre" (compatibilidad con run_live --sin-reprise). "reprise" sin ruta cae a
                     "libre" (queda en `modo_aviso`).
          anticipar  "Prepara: en K, trote" a 6-9 m de la letra (§3.1). Por defecto, sí en modo "reprise".
          nivel      "inicio" | "medio" | "avanzado" (como la nota, por defecto): inicio aleja los umbrales un 25 %
                     y deja como mucho un aviso cada 8 s; medio, un 10 %.
          foco       1-3 áreas (catalog.AREAS) o categorías ("jinete", "caballo"...).
          riendas    "una_mano" | "dos_manos" | "desconocidas" (sin reglas de mano derecha, manos juntas ni a la
                     misma altura). Si no se da, sale de la categoría (Art. 17).
          linea_base {aire: {"freq_hz", "speed_ms"}} de sesiones anteriores del mismo caballo; si no, se aprende en
                     los 2 primeros minutos.
          refuerzo   decir "Bien" cuando una corrección funciona (§3.4)."""
        if modo not in (None, "libre", "reprise", "foco"):
            raise ValueError(f"modo desconocido: {modo!r}")
        if nivel not in NIVELES:
            raise ValueError(f"nivel desconocido: {nivel!r} (inicio, medio, avanzado)")
        if modo == "foco" and not foco:
            raise ValueError('modo="foco" necesita foco=[...] (1-3 áreas)')
        self.categoria = _categoria(categoria)
        self.hoja = _hoja(self.categoria.hoja) if self.categoria.digitalizada else None
        con_ruta = self.hoja is not None and self.hoja.tiene_ruta
        self.modo_aviso = None
        if not reprise and modo is None:
            modo = "libre"
        if modo is None:
            modo = "reprise" if con_ruta else "libre"
        if modo == "reprise" and not con_ruta:
            self.modo_aviso = f"la hoja de {self.categoria.clave} no tiene ruta: modo libre"
            modo = "libre"
        self.modo, self.nivel = modo, nivel
        self.anticipar = (modo == "reprise") if anticipar is None else bool(anticipar)
        self.foco = set(foco or ())
        if riendas is None:
            riendas = _RIENDAS.get(self.categoria.riendas)
        self.riendas = _RIENDAS.get(riendas, riendas) if riendas != "desconocidas" else None
        self.refuerzo = refuerzo
        min_gap_s = max(min_gap_s, NIVEL_GAP_S.get(nivel, 0.0))
        self.fps = float(fps)
        self.catalog = CATALOG if catalog is None else catalog
        self.min_gap_s = float(min_gap_s)
        self.persist_s = float(persist_s)
        self.th = {}
        k_tol = NIVELES[nivel]
        for k, v in THRESHOLDS.items():
            if v is not None and k not in _NO_SCALE and k_tol != 1.0:
                f = (1.0 / k_tol) if k in _SCALE_DOWN else k_tol
                v = (v[0] * f, v[1] * f)
            self.th[k] = v
        for k, v in (thresholds or {}).items():
            if v is not None and np.isscalar(v):     # un número: umbral de entrada con la histéresis por defecto
                base = THRESHOLDS.get(k)
                d = (base[1] - base[0]) if base else 0.0
                v = (float(v), float(v) + d)
            self.th[k] = v
        reprise = modo == "reprise"
        self.baseline: dict[str, dict] = {g: dict(v) for g, v in (linea_base or {}).items()}
        self._base_samples: dict[str, list] = {}
        self._refuerzo_pending: dict | None = None
        self._t_last_refuerzo = -np.inf
        self._n_refuerzo = 0
        self._t_inside: float | None = None
        self.metrics = LiveMetrics(fps, window_s=window_s, reprise=reprise, hoja=self.hoja if con_ruta else None)
        self.log: list[dict] = []
        self.cues: list[Cue] = []
        self.state: dict[str, _RuleState] = {}
        self.last_emit: dict[str, float] = {}
        self.emit_times: dict[str, list[float]] = {}
        self.last_any = -np.inf
        self.last_speech_s = 0.0          # duración estimada de la última frase (para no pisarla)
        self._t_gait_seen = -np.inf
        self.gait: str | None = None          # aire actual (con antirrebote)
        self._gait_cand: tuple[str, float] | None = None
        self.t_transition = -np.inf
        self.ever_mounted_s = 0.0
        self._t_prev: float | None = None
        self._dt = 0.0
        self.t_first: float | None = None      # primer estado con caballo a la vista
        self._work_speeds: dict[str, list] = {}  # velocidades de trabajo por aire (referencia del alargamiento)
        self._hc: dict = {}                    # estado del ejercicio en curso (pasos por letras, esquinas...)
        self._antic_ctx: dict = {}
        self._antic_done: set = set()
        self._cambios: dict = {}
        self._lateral_mv = False
        self._mv = None
        self._circle_ctx: dict | None = None
        self._lead_ctx: dict | None = None
        self._corner_ctx: dict | None = None
        self._tt_ctx: dict | None = None
        self._pa_ctx: dict | None = None
        self.m: dict = {}
        self._falling = False
        self._last_key: str | None = None      # última frase dicha (para saber si un aviso más grave la corta)

    # ------------------------------------------------------------------ contexto
    def _track_gait(self, t: float, g: str | None) -> None:
        if g is not None:
            self._t_gait_seen = t
        elif self.gait is not None and t - self._t_gait_seen > GAIT_STALE_S:
            # el aire caduca si la ventana deja de sostenerlo (verificación F1): no se juzga con un aire viejo
            self.gait = None
            self.t_transition = t
        if g is None or g == self.gait:
            self._gait_cand = None
            return
        if self._gait_cand is None or self._gait_cand[0] != g:
            self._gait_cand = (g, t)
        elif t - self._gait_cand[1] >= TRANSITION_DEBOUNCE_S:
            if self.gait is not None:
                self.t_transition = self._gait_cand[1]
            else:
                self.t_transition = t          # arranque: también hay que esperar a que se asiente
            self.gait = g
            self._gait_cand = None

    # ------------------------------------------------------------------ reglas
    def _values(self, m: dict, t: float) -> dict[str, tuple[float | None, tuple | None, str]]:
        """key -> (valor o None, (entrada, salida), sentido "above"/"below")."""
        th = self.th
        out: dict = {}
        moving = self.gait in ("walk", "trot", "canter")

        def put(key, val, thr_key, sense):
            thr = thr_key if isinstance(thr_key, tuple) else th.get(thr_key)
            if key in self.catalog and thr is not None:
                out[key] = (val, thr, sense)

        # seguridad
        ro = None
        if m["rider_drop_m"] is not None and m["rider_horiz_m"] is not None:
            ro = max(m["rider_drop_m"] / 0.35, m["rider_horiz_m"] / 1.0)
            if ro < 1.0:
                self.ever_mounted_s += self._dt   # solo vigila caídas si antes ha ido montado ≥ 1 s
        put("jinete_fuera", ro if self.ever_mounted_s >= 1.0 else None, "rider_off", "above")
        # caída en curso, con el último estado (sin media): el jinete ya está fuera aunque la media de 1 s aún no lo
        # diga. Mientras tanto «Al centro de la silla» se calla: el aviso es el de la caída (V1)
        last = self.metrics.buf[-1] if self.metrics.buf else {}
        d_now, h_now = last.get("drop", np.nan), last.get("horiz", np.nan)
        self._falling = bool(self.ever_mounted_s >= 1.0 and np.isfinite(d_now) and np.isfinite(h_now)
                             and max(d_now / 0.35, h_now / 1.0) >= 1.0)
        # la velocidad del filtro y la de la trayectoria fiable tienen que coincidir en que va rápido (en la pista, un
        # salto de la cruz mal triangulada da 10 m/s de velocidad falsa). Ventanas cortas (0,5 y 0,6 s, en vez
        # de las de 1 s del aire): con las de 1 s más la persistencia, el desbocado salía a 1,5 s (V1)
        sp_fast, tr_fast = self.metrics._mean("speed", OVERSPEED_S), self.metrics._track_speed(OVERSPEED_TRACK_S)
        fast = min(sp_fast, tr_fast) if sp_fast is not None and tr_fast is not None else None
        put("caballo_rapido", fast, "overspeed_ms", "above")

        # postura (solo en movimiento)
        turn = m["turn_rate_dps"]
        # F12: en una curva cerrada el rumbo instantáneo sesga el tronco adelante/atrás
        lean = m["rider_lean_deg"] if moving and turn is not None and abs(turn) <= CURVE_LEAN_DPS else None
        put("tronco_adelante", lean, "lean_fwd_deg", "above")
        put("tronco_atras", lean, "lean_back_deg", "below")
        put("mira_adelante", m["rider_head_drop_deg"] if moving else None, "head_drop_deg", "above")
        put("talon_abajo", m["heel_down_deg"] if moving else None, "heel_down_deg", "below")
        leg = m["leg_offset_m"] if moving else None
        put("pierna_atras", leg, "leg_fwd_m", "above")
        put("pierna_cincha", leg, "leg_back_m", "below")
        put("manos_quietas", m["hand_jitter_cm"] if moving else None, "hand_jitter_cm", "above")
        put("acompana_cadera", m["seat_bounce_cm"] if self.gait == "trot" else None, "seat_bounce_cm", "above")
        put("nariz_adelante", m["hnp_deg"] if moving else None, "hnp_deg", "below")

        mv = self.hoja.movimiento(m["movement"]) if m["movement"] is not None and self.hoja else None
        self._mv = mv
        # en la cesión y el travers el caballo va oblicuo y flexionado a propósito: no se juzgan grupa ni incurvación
        self._lateral_mv = mv is not None and any(ck["type"] in ("cesion", "travers") for ck in mv.checks)
        self._amateur_rules(m, t, moving, turn, put)

        # reprise: aire, figura
        self._gait_rules(m, mv, put)
        self._figure_rules(m, mv, put)
        self._speed_rules(m, mv, put)
        return out

    def _amateur_rules(self, m, t, moving, turn, put):
        """Frases de la ola 4 que no dependen de la hoja (ESPEC_AMATEUR §3.1)."""
        def mv_(x):
            return x if moving else None

        def absval(x):
            return None if x is None else abs(x)
        curve = turn is not None and abs(turn) >= CURVE_DPS
        straight = turn is not None and abs(turn) <= STRAIGHT_DPS
        side = None if turn is None else float(np.sign(turn))
        # seguridad
        put("jinete_descolocado", absval(m["rider_lat_off_m"]), self._descolocado_thr(m), "above")
        if self.riendas == "una_mano":
            put("suelta_derecha", m["rhand_lhand_m"], "two_hands_m", "below")
        edge = m["hoof_edge_m"]
        if edge is not None and edge > 0.5:
            self._t_inside = t if self._t_inside is None else self._t_inside
        inside_ok = self._t_inside is not None and t - self._t_inside >= INSIDE_ARENA_S
        if edge is not None and edge < -1.0:       # fuera de la pista del todo (entrando o saliendo): se reinicia
            self._t_inside = None
        put("cuidado_pista", edge if inside_ok else None, "hoof_edge_m", "below")
        # jinete
        put("hombros_nivelados", mv_(absval(m["rider_lat_lean_deg"])), "lat_lean_deg", "above")
        put("cadera_colapsada", mv_(m["rider_collapse_deg"]), "collapse_deg", "above")
        rot = m["rider_shoulder_rot_deg"]
        put("mira_dentro", rot * side if moving and curve and rot is not None and not self._lateral_mv else None,
            "shoulder_rot_in_deg",
            "below")
        put("manos_altas", mv_(m["hand_height_m"]), "hand_height_m", "above")
        if self.riendas == "dos_manos":
            put("manos_juntas", mv_(m["hands_gap_m"]), "hands_gap_m", "above")
            put("manos_nivel", mv_(m["hands_level_m"]), "hands_level_m", "above")
        # a una mano solo cuenta el codo izquierdo: el brazo derecho no lleva riendas (suelto o con la mano en el
        # muslo, el codo sale ~11 cm, y no es un error)
        put("codos_pegados", mv_(m["elbow_out_left_m"] if self.riendas == "una_mano" else m["elbow_out_m"]),
            "elbow_out_m", "above")
        put("pierna_quieta", mv_(m["leg_jitter_cm"]), "leg_jitter_cm", "above")
        # caballo
        put("nuca_arriba", mv_(m["poll_height_m"]), "poll_height_m", "below")
        put("cabeza_alta", mv_(m["hnp_deg"]), "hnp_high_deg", "above")
        bend = m["head_bend_deg"]
        put("incurva_dentro", bend * side if moving and curve and bend is not None and not self._lateral_mv
            else None, "head_bend_in_deg",
            "below")
        put("grupa_recta", self._grupa(m, t, moving and straight and not self._lateral_mv), "body_dev_deg", "above")
        # tempo e irregularidad, con la línea base de este caballo
        g = self.gait
        # al paso no: paso medio, largo y reunido cambian el tempo a propósito
        stable = (g in ("trot", "canter") and m["gait"] == g and t - self.t_transition >= STABLE_GAIT_S)
        fq, sp = m["gait_freq_hz"], m["speed_ms"]
        tempo_ok = stable and fq is not None and sp is not None and turn is not None and \
            abs(turn) <= TEMPO_STRAIGHT_DPS and self._speed_steady()
        if tempo_ok:
            self._learn_baseline(g, t, fq, sp)
        base = self.baseline.get(g) if tempo_ok else None
        hi = lo = None
        if base is not None:
            f_pct = 100 * (fq / base["freq_hz"] - 1)
            s_pct = 100 * (sp / base["speed_ms"] - 1)
            hi, lo = f_pct, max(f_pct, s_pct)
        put("ritmo_tranquilo", hi, "tempo_high_pct", "above")
        put("mas_actividad", lo, "tempo_low_pct", "below")
        irr = m["irregularity_pct"] if stable and g == "trot" else None   # al galope hay pocos intervalos en 3 s
        put("ritmo_regular", irr, "irregularity_pct", "above")

    def _descolocado_thr(self, m) -> tuple | None:
        """Umbral de «Al centro de la silla» según la incertidumbre del dato (verificación V11): la desviación tiene
        que pasar la de salida (0,10 m) en DESCOLOCADO_SIGMAS desviaciones típicas de su medida (X_std propagada,
        metrics.rider_off_sd), y nunca menos que la entrada fija (0,15 m). Con el jinete sintético (σ ≈ 2 cm) queda en
        0,16 m; con las 2 cámaras de la pista (σ ≈ 3,5 cm), en ~0,20 m: el falso de 0,177 m (276,7 s del 12-11, jinete
        centrado en el vídeo) ya no pasa. La histéresis se mantiene (salida = entrada − 5 cm)."""
        thr = self.th.get("rider_lat_off_m")
        sd = m.get("rider_lat_off_sd_m")
        if thr is None or sd is None:
            return thr
        enter = max(thr[0], thr[1] + DESCOLOCADO_SIGMAS * sd)
        return (enter, enter - (thr[0] - thr[1]))

    def _grupa(self, m, t, straight: bool) -> float | None:
        """|eje cruz-grupa − rumbo| (°) en recta, con la posición dentro de la pista (con margen) y a más de
        GRUPA_CORNER_M de una esquina (V5). Si no, None (fuera de contexto). Que lleve 2 s en recta se exige al hablar
        (`_recta_seguida`), no aquí: así la persistencia corre a la vez y el aviso no se retrasa 1 s más."""
        xy, dev = m["xy"], m["body_dev_deg"]
        ok = (straight and dev is not None and xy is not None and arena_edge_distance(xy) >= GRUPA_EDGE_M
              and float(np.min(np.hypot(*(_CORNERS - xy).T))) >= GRUPA_CORNER_M)
        return abs(dev) if ok else None

    def _gap_now(self, enter: float) -> bool:
        """Las manos siguen separadas en el último estado (no solo en la media)."""
        g = self.metrics.buf[-1].get("hands_gap", np.nan) if self.metrics.buf else np.nan
        return bool(np.isfinite(g) and g > enter)

    def _recta_seguida(self, span_s: float = GRUPA_STRAIGHT_S) -> bool:
        """El rumbo de los últimos `span_s` (con datos en casi todo el tramo) cabe en GRUPA_HEADING_RANGE_DEG."""
        win = [s for s in self.metrics._since(span_s) if np.isfinite(s["heading"])]
        if len(win) < MIN_DATA_FRAC * span_s * self.metrics.rate or win[-1]["t"] - win[0]["t"] < 0.9 * span_s:
            return False
        hd = np.degrees(np.unwrap([s["heading"] for s in win]))
        return float(np.ptp(hd)) <= GRUPA_HEADING_RANGE_DEG

    def _speed_steady(self) -> bool:
        """Velocidad estable: la mediana de los últimos 0,3 s y la de los 0,3 s anteriores a menos de un 8 %. Una
        transición que el estimador de aire aún no ha confirmado no es "falta de actividad"."""
        win = self.metrics._since(0.6)
        sp = np.array([s["speed"] for s in win], float)
        t = np.array([s["t"] for s in win], float)
        if len(sp) < 6 or not np.isfinite(sp).all():
            return False
        a, b = np.median(sp[t < t[-1] - 0.3]), np.median(sp[t >= t[-1] - 0.3])
        return abs(b - a) <= 0.08 * max(a, 0.5)

    def _learn_baseline(self, g: str, t: float, fq: float, sp: float) -> None:
        """Línea base de tempo y velocidad por aire: la mediana de los 2 primeros minutos de la sesión (en recta y con
        el aire estable). Si vino de sesiones anteriores (`linea_base`), no se toca."""
        if self.t_first is None or t - self.t_first > BASELINE_S:
            return
        if g in self.baseline and self.baseline[g].get("origen") != "sesion":
            return
        smp = self._base_samples.setdefault(g, [])
        smp.append((fq, sp))
        if len(smp) >= BASELINE_MIN_S * self.metrics.rate:
            a = np.array(smp)
            self.baseline[g] = {"freq_hz": float(np.median(a[:, 0])), "speed_ms": float(np.median(a[:, 1])),
                                "n": len(smp), "origen": "sesion"}

    def linea_base(self) -> dict:
        """Línea base actual, para guardarla con la sesión y reutilizarla con el mismo caballo."""
        return {g: dict(v) for g, v in self.baseline.items()}

    def _gait_rules(self, m, mv, put):
        keys = ("mantener_galope", "mantener_trote", "vuelve_trote", "vuelve_paso")
        vals = {k: None for k in keys}
        g = self.gait
        # el aire de la ventana actual tiene que existir y coincidir con el confirmado, con velocidad y frecuencia
        # medidas: nunca se avisa de aire con datos None o caducados (ESPEC §4.4, verificación F1)
        measured = (m["gait"] is not None and m["gait"] == g and m["speed_ms"] is not None
                    and m["gait_freq_hz"] is not None)
        if (measured and mv is not None and mv.gaits and g in _ORDER and m["movement_s"] is not None
                and m["movement_s"] >= GAIT_MARGIN_S):
            allowed = {_fam(x) for x in mv.gaits if x != "halt"}
            if "halt" in mv.gaits:
                # ejercicio con parada: el paso es el camino a la parada y la salida de ella, no una ruptura
                allowed.add("walk")
            for k in keys:
                vals[k] = 0.0
            if allowed and g not in allowed:
                # el aire permitido más cercano al que lleva
                exp = min(allowed, key=lambda a: abs(_ORDER[a] - _ORDER[g]))
                if _ORDER[exp] > _ORDER[g]:
                    k = "mantener_galope" if exp == "canter" else "mantener_trote"
                else:
                    k = "vuelve_trote" if exp == "trot" else "vuelve_paso"
                vals[k] = 1.0
        for k in keys:
            put(k, vals[k], (0.5, 0.5), "above")     # 1 = aire equivocado, 0 = correcto

    # ------------------------------------------------------------------ hoja: figura, laterales, galope
    def _figure_rules(self, m, mv, put):
        """Círculos (y círculos decrecientes), línea recta, cesión, travers, paso atrás, esquinas, transiciones en la
        letra, galope a la mano pedida, cambios de pie y anticipados. Todo con la hoja de la categoría (modo reprise)."""
        t = m["t"]
        circ_big = line = None
        xy = m["xy"]
        lateral_mv = self._lateral_mv
        if mv is not None and xy is not None:
            for ck in mv.checks:
                if ck["type"] == "circle" and m["circle_diam_m"] is not None:
                    c = np.asarray(m["circle_center"])
                    same_dir = (m["circle_turn_deg"] > 0) == (ck["dir"] == "L")
                    if same_dir and np.hypot(*(c - np.asarray(ck["center"]))) < 3.0:
                        circ_big = 100 * (m["circle_diam_m"] - ck["diameter"]) / ck["diameter"]
                elif ck["type"] == "circulos_decrecientes":
                    err = self._decrecientes(m, ck)
                    if err is not None:
                        circ_big = err
                elif ck["type"] == "line" and m["heading"] is not None and not lateral_mv:
                    a, b = np.asarray(TP[ck["from"]], float), np.asarray(TP[ck["to"]], float)
                    u = (b - a) / np.linalg.norm(b - a)
                    s = float((xy - a) @ u) / np.linalg.norm(b - a)
                    lat = float((xy - a) @ np.array([-u[1], u[0]]))
                    hd = np.array([np.cos(m["heading"]), np.sin(m["heading"])])
                    if 0.15 <= s <= 0.85 and hd @ u > np.cos(np.radians(25)) and abs(lat) < 3.0:
                        line = abs(lat)
        put("circulo_grande", circ_big, "circle_err_pct", "above")
        th = self.th.get("circle_err_pct")
        if th is not None:
            put("circulo_pequeno", circ_big, (-th[0], -th[1]), "below")
        put("linea_recta", line, "line_dev_m", "above")
        if mv is None or xy is None:
            return
        ces = trav = None
        pa_corto = pa_recto = None
        for ck in mv.checks:
            if ck["type"] == "cesion":
                ces = self._cesion(m, ck) if ces is None else ces
            elif ck["type"] == "travers":
                trav = self._travers(m, ck) if trav is None else trav
            elif ck["type"] == "paso_atras":
                pa_corto, pa_recto = self._paso_atras(m, mv, ck)
        put("cesion_paralela", ces, "cesion_dev_deg", "above")
        put("travers_grupa", trav, "travers_deg", "below")
        put("paso_atras_corto", pa_corto, (0.5, 0.5), "above")
        put("paso_atras_recto", pa_recto, (1.0, 1.0), "above")
        put("transicion_tarde", self._transicion_tarde(m, mv), "transicion_tarde_m", "above")
        put("esquina", self._esquina(m, mv), (U.AVISO_ESQUINA_M, U.AVISO_ESQUINA_M), "above")
        wrong, no_change = self._galope_hoja(m, mv)
        put("galope_mano", wrong, (0.5, 0.5), "above")
        put("cambio_pie", no_change, (0.5, 0.5), "above")
        if self.anticipar:
            for key, val in self._anticipados(m, mv).items():
                put(key, val, (self.th["anticipate_m"][1], self.th["anticipate_m"][1] + 0.5), "below")

    def _hctx(self, mv) -> dict:
        """Estado por ejercicio (se reinicia al cambiar de ejercicio)."""
        if self._hc.get("mov") != mv.n:
            self._hc = {"mov": mv.n, "t0": self.metrics.last.get("t", 0.0), "turn": 0.0, "h_prev": None,
                        "pass": {}, "done": set(), "corner": None, "paso_atras": None, "antic": {}}
        return self._hc

    def _decrecientes(self, m, ck) -> float | None:
        """Error (%) del diámetro de la vuelta en curso frente al de la hoja (2 m menos de radio por vuelta)."""
        hc = self._hctx(self.hoja.movimiento(m["movement"]))
        h = m["heading"]
        if h is not None:
            if hc["h_prev"] is not None:
                hc["turn"] += float(np.degrees(np.angle(np.exp(1j * (h - hc["h_prev"])))))
            hc["h_prev"] = h
        turn = abs(hc["turn"])
        lap = int(turn // 360)
        if m["circle_diam_m"] is None or lap >= len(ck["radios"]) or turn - 360 * lap < 160:
            return None
        if (m["circle_turn_deg"] > 0) != (ck["dir"] == "L"):
            return None
        exp = 2 * ck["radios"][lap]
        self._circle_ctx = {"vuelta": lap + 1, "esperado_m": exp}
        return 100 * (m["circle_diam_m"] - exp) / exp

    def _cesion(self, m, ck) -> float | None:
        a, b = np.asarray(TP[ck["from"]], float), np.asarray(TP[ck["to"]], float)
        u = (b - a) / np.linalg.norm(b - a)
        s = float((m["xy"] - a) @ u) / np.linalg.norm(b - a)
        if not 0.2 <= s <= 0.85:
            return None
        ew = self.metrics.ejes_window(2.0)
        if ew is None:
            return None
        from ..metrics import lateral
        tg, H, E = ew
        r = lateral.cesion(E, 0, len(tg), a, b, ck["pierna"])
        return None if r is None or r["eje_dev_abs_deg"] is None else float(r["eje_dev_abs_deg"])

    def _travers(self, m, ck) -> float | None:
        """Ángulo grupa dentro en el semicírculo: solo tras 1 s dentro de él (la ventana no puede mezclar la recta de
        entrada, donde el caballo aún va recto)."""
        c = np.asarray(ck["center"], float)
        hc = self._hctx(self._mv)
        if abs(np.hypot(*(m["xy"] - c)) - ck["radio"]) > max(1.5, 0.5 * ck["radio"]):
            hc["trav_in"] = None
            return None
        # avance sobre el semicírculo de la hoja: empieza en la línea de 3/4, a -90° del centro, y gira 180° (horario
        # con la grupa dentro a la derecha, antihorario a la izquierda). Se juzga entre 80° y 165°: antes, el caballo
        # aún lleva la grupa hacia dentro (el sintético tarda ~1 s, como el jinete); después, la endereza para salir
        ang = float(np.degrees(np.arctan2(*(m["xy"] - c)[::-1])))
        sgn = -1.0 if ck["dentro"] == "R" else 1.0
        prog = ((ang + 90.0) * sgn) % 360.0
        if not 80.0 <= prog <= 165.0:
            return None
        ew = self.metrics.ejes_window(1.15)
        if ew is None:
            return None
        from ..metrics import lateral
        tg, H, E = ew
        r = lateral.travers(E, 0, len(tg), c, ck["radio"], ck["dentro"])
        return None if r is None or r["angulo_deg"] is None else float(r["angulo_deg"])

    def _paso_atras(self, m, mv, ck):
        """(pasos que faltan, torcido) una vez terminado el paso atrás; se mantiene 2 s para que el aviso salga.

        Los pasos se cuentan con `lateral.paso_atras` (los del análisis de después) sobre los últimos 6 s, varias veces
        mientras el caballo sigue parado tras retroceder (hasta 1 s): se queda la cuenta mayor, porque con ruido un
        apoyo se puede perder, pero no inventarse."""
        hc = self._hctx(mv)
        if hc["paso_atras"] is not None:
            t_eval, faltan, torc = hc["paso_atras"]
            return (faltan, torc) if m["t"] - t_eval < 2.0 else (None, None)
        pend = hc.get("pa_best")
        sp = m["speed_ms"]
        r = None
        if sp is not None and sp <= 0.6:
            ew = self.metrics.ejes_window(6.0)
            if ew is not None:
                from ..metrics import lateral
                tg, H, E = ew
                r = lateral.paso_atras(H, E, self.metrics.rate, 0, len(tg))
                if r is not None and (r["t1"] is None or r["t1"] > (len(tg) - 1) / self.metrics.rate - 0.05):
                    r = None                 # aún retrocediendo
        if r is not None:
            if pend is None:
                hc["pa_best"] = pend = {"t0": m["t"], "r": r}
            elif r["pasos"] > pend["r"]["pasos"]:
                pend["r"] = r
        if pend is None or (m["t"] - pend["t0"] < 1.0 and r is not None):
            return None, None
        r = pend["r"]
        # Corto si la cuenta de pasos se queda 2 por debajo (con 1 de menos la nota no descuenta, PASO_ATRAS_ESCALA, y
        # en vivo la cuenta falla en ±1), o si 1 por debajo y el retroceso es menor que el de N pasos de 10 cm (un paso
        # atrás real mide 20-40 cm: con ese retroceso no puede haber hecho los que pide la hoja).
        n = ck["pasos"]
        corto = (r["pasos"] <= n - 2) or (r["pasos"] <= n - 1 and (r["distancia_m"] or 0) < U.AVISO_PASO_ATRAS_M_POR_PASO * n)
        faltan = float(max(n - r["pasos"], 1)) if corto else 0.0
        torc = max(abs(r["giro_deg"] or 0) / U.PASO_ATRAS_GIRO_DEG, (r["desvio_m"] or 0) / U.PASO_ATRAS_DESVIO_M)
        hc["paso_atras"] = (m["t"], float(faltan), float(torc))
        self._pa_ctx = r
        return float(faltan), float(torc)

    def _transicion_tarde(self, m, mv) -> float | None:
        """Metros recorridos desde la letra de una transición de la hoja sin haber cambiado aún al aire pedido."""
        hc = self._hctx(mv)
        sp = m["speed_ms"]
        out = None
        for ck in mv.checks:
            if ck["type"] != "transition":
                continue
            L = ck["at"]
            want = _fam(ck["to"])
            p = hc["pass"].setdefault(L, {"t": None, "d": 0.0, "ok": False})
            if p["ok"]:
                continue
            if self.gait == want and m["gait"] == want:
                p["ok"] = True
                continue
            if p["t"] is None:
                if np.hypot(*(m["xy"] - np.asarray(TP[L]))) < 1.5:
                    p["t"] = m["t"]
                continue
            p["d"] += (sp or 0.0) * self._dt
            if m["gait"] is not None and m["gait"] != want:
                # metros de más sobre la tolerancia, descontado lo que tarda el Coach en reconocer el aire nuevo
                late = p["d"] - (sp or 0.0) * TRANSICION_LAG_S
                out = late if out is None else max(out, late)
                self._tt_ctx = {"letra": L, "aire_pedido": ck["to"]}
        return out

    def _esquina(self, m, mv) -> float | None:
        """Al salir de una esquina por la que pasa la ruta de la hoja: cuánto más lejos del rincón ha ido el caballo
        que la ruta ideal. Se mantiene 1,5 s tras evaluarla (para que el aviso cumpla su persistencia)."""
        hc = self._hctx(mv)
        tr = self.metrics.tracker
        xy, t = m["xy"], m["t"]
        cs = hc["corner"]
        if cs is not None and cs.get("t_eval") is not None:
            if t - cs["t_eval"] < 1.5:
                return cs["excess"]
            hc["corner"] = cs = None
        for name in ("cAK", "cAF", "cCH", "cCM"):
            cp = np.asarray(TP[name], float)
            d = float(np.hypot(*(xy - cp)))
            if cs is None and d < 6.0:
                route = np.vstack([tr.routes[k] for k in (mv.n, mv.n + 1) if k in tr.routes])
                dc = np.hypot(*(route - cp).T)
                ic, ih = int(np.argmin(dc)), int(np.argmin(np.hypot(*(route - xy).T)))
                rmin = float(dc[ic])
                # la hoja pasa por esta esquina y el caballo va por ese tramo de la ruta (no por un círculo cercano):
                # su punto más cercano de la ruta está a menos de 8 m (16 puntos) del de la esquina
                if rmin <= 2.5 and abs(ih - ic) <= 16:
                    seg = np.zeros(len(route), bool)
                    seg[max(ic - 16, 0):ic + 17] = True
                    hc["corner"] = cs = {"name": name, "dmin": d, "rmin": rmin, "t_eval": None, "seg": seg,
                                         "route": route, "n": 0, "otro": 0}
            elif cs is not None and cs["name"] == name:
                cs["dmin"] = min(cs["dmin"], d)
                dr = np.hypot(*(cs["route"] - xy).T)
                cs["n"] += 1
                # va por otra parte de la ruta (un círculo que pasa cerca del rincón), no por la esquina
                cs["otro"] += bool(dr[~cs["seg"]].min() + 0.3 < dr[cs["seg"]].min())
                if m["circle_diam_m"] is not None:     # está trazando un círculo (> 100° de giro redondo)
                    cs["otro"] += cs["n"]
                if d > 6.5:
                    if cs["otro"] > 0.3 * cs["n"]:
                        hc["corner"] = None
                        return None
                    cs["t_eval"] = t
                    cs["excess"] = cs["dmin"] - cs["rmin"]
                    self._corner_ctx = {"esquina": name, "dist_m": round(cs["dmin"], 2), "ruta_m": round(cs["rmin"], 2)}
                    return cs["excess"]
        return None

    def _galope_hoja(self, m, mv):
        """(galope a la mano contraria, cambio de pie que no sale). El trocado que pide la hoja (p. ej. ej. 13 y 16 de
        iniciados, `gaits=("canter_R",)` yendo a izquierdas) es la mano correcta, no un error."""
        if self.gait != "canter" or m["gait"] != "canter":
            return None, None
        lead, strides = self.metrics.lead()
        hc = self._hctx(mv)
        wrong = None
        leads = {g for g in (mv.gaits or ()) if g.startswith("canter")}
        # la mano sale de trancos ya clasificados (no del estimador de aire): basta 1 s de margen tras empezar
        if len(leads) == 1 and m["movement_s"] is not None and m["movement_s"] >= 1.0 and lead is not None:
            wrong = 0.0 if lead in leads else 1.0
            self._lead_ctx = {"mano": lead, "pedida": next(iter(leads))}
        no_change = None
        prev = self.hoja.movimiento(mv.n - 1) if mv.n > 1 else None
        # el cambio puede pedirse al final de un ejercicio (B en el 12 de iniciados) y juzgarse ya en el siguiente
        for owner in (mv, prev):
            if owner is None:
                continue
            for ck in owner.checks:
                if ck["type"] != "cambio_pie":
                    continue
                pc = (np.asarray(TP[ck["at"]], float) if "at" in ck else
                      (np.asarray(TP[ck["zone"][0]], float) + np.asarray(TP[ck["zone"][1]], float)) / 2)
                p = self._cambios.setdefault((owner.n, ck.get("at")), {"t": None, "ok": False})
                if p["ok"]:
                    continue
                if p["t"] is None:
                    if owner is mv and np.hypot(*(m["xy"] - pc)) < 1.5:
                        p["t"] = m["t"]
                    continue
                if m["t"] - p["t"] > 6.0:          # ya no tiene sentido pedirlo
                    p["ok"] = True
                    continue
                after = [x for x in (strides or []) if x["t0"] >= p["t"] - 0.1]
                if any(x["gait"] == ck["to"] for x in after):
                    p["ok"] = True
                    continue
                can = [x for x in after if x["gait"].startswith("canter")]
                if len(can) >= 2 and not any(x["gait"] in ("trot", "walk") for x in after):
                    no_change = 1.0
                    self._lead_ctx = {"mano": can[-1]["gait"], "pedida": ck["to"], "letra": ck.get("at")}
        return wrong, no_change

    def _anticipados(self, m, mv) -> dict:
        """Distancia POR LA RUTA de la hoja hasta la letra de la próxima transición, parada o cambio de pie (de este
        ejercicio o del siguiente), si está a 6-9 m; una vez por letra. Se mide por la ruta, no en línea recta: en los
        círculos el caballo pasa a pocos metros de letras que aún tardará en alcanzar."""
        hc = self._hctx(mv)
        tr = self.metrics.tracker
        lo, hi = self.th["anticipate_m"]
        out: dict = {}
        if "route" not in hc:
            parts = [tr.routes[k] for k in (mv.n, mv.n + 1) if k in tr.routes]
            route = np.vstack(parts)
            hc["route"] = route
            hc["arc"] = np.r_[0, np.cumsum(np.hypot(*np.diff(route, axis=0).T))]
            hc["ptr"] = 0
        route, arc = hc["route"], hc["arc"]
        # avance sobre la ruta, solo hacia delante (como mucho 20 m por paso)
        p0 = hc["ptr"]
        sl = slice(p0, min(len(route), p0 + 40))
        d = np.hypot(*(route[sl] - m["xy"]).T)
        if d.min() > 4.0:
            return out
        hc["ptr"] = p0 + int(np.argmin(d))
        cands = [(mv.n, ck) for ck in mv.checks]
        if mv.n < len(self.hoja.movimientos):
            cands += [(mv.n + 1, ck) for ck in self.hoja.movimiento(mv.n + 1).checks]
        for n_mv, ck in cands:
            kind = {"transition": "prepara_transicion", "halt": "prepara_parada",
                    "cambio_pie": "prepara_cambio"}.get(ck["type"])
            if kind is None or "at" not in ck:
                continue
            L = ck["at"]
            ident = (n_mv, kind, L)
            if ident in self._antic_done:
                continue
            near = np.where(np.hypot(*(route[hc["ptr"]:] - np.asarray(TP[L])).T) < 1.0)[0]
            if not len(near):
                continue
            rem = float(arc[hc["ptr"] + near[0]] - arc[hc["ptr"]])
            if not lo <= rem <= hi:
                continue
            aire = {"walk": "paso", "trot": "trote", "halt": "parada"}.get(ck.get("to", ""), "galope")
            if kind not in out or rem < out[kind]:
                out[kind] = rem
                self._antic_ctx[kind] = {"letra": L, "aire": aire, "ident": ident}
        return out

    def _speed_rules(self, m, mv, put):
        sp = m["speed_ms"]
        # alargamiento (galope largo de alevines, trote y galope medio de iniciados): velocidad frente a la de trabajo
        # del mismo aire en los ejercicios anteriores
        ext, thr = None, None
        g = self.gait
        if sp is not None and g in ("trot", "canter"):
            ck = next((c for c in (mv.checks if mv else ()) if c["type"] == "lengthening"), None)
            if ck is not None and m["xy"] is not None and _fam(ck.get("gait", "canter")) == g:
                a, b = np.asarray(TP[ck["from"]], float), np.asarray(TP[ck["to"]], float)
                u = (b - a) / np.linalg.norm(b - a)
                s = float((m["xy"] - a) @ u) / float(np.linalg.norm(b - a))
                lat = abs(float((m["xy"] - a) @ np.array([-u[1], u[0]])))
                ref = self._work_speeds.get(g, [])
                if 0.3 <= s <= 0.95 and lat < 2.0 and len(ref) >= int(3 * self.fps):
                    ext = sp / float(np.median(ref[-int(60 * self.fps):]))
                    r = ck.get("min_ratio", 1.2)
                    thr = (r - 0.05, r)
            elif ck is None:
                lst = self._work_speeds.setdefault(g, [])
                lst.append(sp)
                del lst[:-int(120 * self.fps)]
        put("alarga_galope", ext, thr or "ext_ratio", "below")
        trot = None
        if sp is not None and self.gait == "trot" and m["heading"] is not None:
            win = self.metrics._since(2.0)
            hd = np.unwrap([s["heading"] for s in win if np.isfinite(s["heading"])])
            sps = [s["speed"] for s in win if np.isfinite(s["speed"])]
            if (len(hd) > 10 and abs(np.degrees(hd[-1] - hd[0])) < 15 and len(sps) > 10
                    and sps[-1] - sps[0] > -0.6 and self.metrics.last.get("t", 0) - self.t_transition > 3.0):
                trot = sp
        put("mas_impulsion", trot, "trot_speed_ms", "below")

    # ------------------------------------------------------------------ API
    def update(self, st: LiveState) -> list[Cue]:
        t = float(st.t)
        if self._t_prev is not None and t <= self._t_prev:
            return []
        self._dt = 0.0 if self._t_prev is None else min(t - self._t_prev, 0.5)
        self._t_prev = t
        m = self.metrics.update(st)
        self.m = m
        self._track_gait(t, m["gait"])
        vals = self._values(m, t)

        halted = (m["speed_ms"] is not None and m["speed_ms"] < HALT_SPEED) or self.gait == "halt"
        if self.t_first is None and m["speed_ms"] is not None:
            self.t_first = t
        since_first = -np.inf if self.t_first is None else t - self.t_first
        # transición reciente, o en curso: el estimador duda (aire None) o ya ve otro aire que aún no ha confirmado
        in_transition = (t - self.t_transition < SILENCE_AFTER_TRANSITION_S or self._gait_cand is not None
                         or (m["gait"] is None and self.gait is not None))
        ready = []
        for key in self.catalog:
            rs = self.state.setdefault(key, _RuleState())
            val, thr, sense = vals.get(key, (None, None, "above"))
            if val is None or thr is None:
                if rs.active:
                    why = "no_aplica" if thr is None else "fuera_de_contexto" if key in _CONTEXT_RULES \
                        else "dato_no_fiable"
                    self._log(t, key, rs.value, thr, why, rs)
                    self._close(rs)
                continue
            rs.value = float(val)
            enter, leave = thr
            beyond_in = val > enter if sense == "above" else val < enter
            beyond_out = val > leave if sense == "above" else val < leave
            if not rs.active:
                if beyond_in:
                    rs.active, rs.t_on, rs.emitted, rs.last_reason = True, t, False, None
                    self._log(t, key, val, thr, "persistencia", rs)
                continue
            if not beyond_out:
                if not rs.emitted:
                    self._log(t, key, val, thr, "persistencia", rs, extra={"fin": True, "dur_s": round(t - rs.t_on, 2)})
                self._close(rs)
                continue
            persist = GAIT_PERSIST_S if key in _GAIT_BREAK else PERSIST_S.get(key, self.persist_s)
            if t - rs.t_on + 1e-9 < persist:
                continue
            if not beyond_in:
                # en la banda de histéresis la regla sigue viva (no reinicia la persistencia), pero solo se habla
                # cuando el valor está claramente mal en este momento
                continue
            if key == "manos_juntas" and not self._gap_now(enter):
                # la media de 0,6 s aún está alta, pero las manos ya han vuelto juntas (fin de una caricia)
                if rs.last_reason != "persistencia":
                    self._log(t, key, val, thr, "persistencia", rs, extra={"ahora": False})
                continue
            if key == "grupa_recta" and not self._recta_seguida():
                # V5: menos de 2 s seguidos en recta (sale de una esquina o de un giro): aún no se juzga
                if rs.last_reason != "recta_corta":
                    self._log(t, key, val, thr, "recta_corta", rs)
                continue
            if key in _SAMPLE_KEY and self.metrics.frac(_SAMPLE_KEY[key], persist) < MIN_DATA_FRAC:
                # F12: durante la persistencia, pocos estados con el dato fiable: no basta para hablar
                if rs.last_reason != "datos_escasos":
                    self._log(t, key, val, thr, "datos_escasos", rs)
                continue
            ready.append((key, val, thr, sense, rs))

        # Una regla más prioritaria que está a punto de cumplir su persistencia (activa, sin cooldown) hace esperar a
        # las menos prioritarias: no se gasta la separación en una corrección de postura justo antes de una ruptura
        # de aire. La espera dura como mucho su persistencia (o se cumple o se apaga).
        ready_keys = {r[0] for r in ready}
        pending_keys = [k for k, rs in self.state.items()
                        if rs.active and k not in ready_keys and t - self.last_emit.get(k, -np.inf) >= self._cooldown(k, t)]
        pending_prio = min((self.catalog[k]["priority"] for k in pending_keys), default=99)
        # seguridad: una frase menos grave espera a una más grave que está a punto de salir (V1)
        pending_rank = min((SAFETY_RANK.get(k, 9) for k in pending_keys
                            if self.catalog[k]["priority"] == PRIORITY_SAFETY), default=99)
        fall_on = self._falling or self.state.get("jinete_fuera", _RuleState()).active
        # una caída o un desbocado a punto de salir (activos, en su persistencia) callan las correcciones: con la hoja,
        # la espera por puntos no mira la seguridad, y una corrección justo antes obligaría a cortarla (V9a)
        urgent_pending = any(k in URGENT for k in pending_keys if self.catalog[k]["priority"] == PRIORITY_SAFETY)
        # con la hoja manda la cuenta de puntos (§3.2): espera quien tenga menos puntos que alguno pendiente
        pending_pts = max((self._points(k, self.state[k].value, self._mv) for k in pending_keys
                           if self._mv is not None and self.state[k].value is not None
                           and self.catalog[k]["priority"] != PRIORITY_SAFETY), default=-1.0)
        eligible = []
        mv_now = self._mv
        for key, val, thr, sense, rs in ready:
            c = self.catalog[key]
            safety = c["priority"] == PRIORITY_SAFETY
            gait_rule = key in _GAIT_BREAK
            gait_prio = c["priority"] == PRIORITY_GAIT
            reason = None
            warm = WARMUP_S + (self.metrics.window_s * 1.5 if key in _LONG_WINDOW_RULES else 0.0)
            if not safety and self.modo == "foco" and not ({c.get("area"), c["category"]} & self.foco):
                reason = "fuera_de_foco"
            elif not safety and since_first < warm:
                reason = "silencio_arranque"
            elif not safety and halted and key not in _EN_PARADA:
                reason = "silencio_parada"
            elif not safety and in_transition and not gait_rule and key not in _ANTICIPADOS + _EN_PARADA:
                reason = "silencio_transicion"
            elif key == "jinete_descolocado" and fall_on:
                reason = "silencio_caida"
            elif not safety and self._falling:
                reason = "silencio_caida"            # el jinete está cayendo: ninguna corrección
            elif not safety and urgent_pending:
                reason = "prioridad"
            elif any(self.state[k].active for k in _CAUSAS.get(key, ()) if k in self.state):
                reason = "prioridad"                 # su causa está activa: primero la causa
            elif safety and pending_rank < SAFETY_RANK.get(key, 9):
                reason = "prioridad"
            elif t - self.last_emit.get(key, -np.inf) + 1e-9 < self._cooldown(key, t):
                reason = "cooldown"
            elif t - self.last_any + 1e-9 < self._gap_needed(key, safety, gait_prio):
                reason = "separacion"
            elif not safety and (pending_pts > self._points(key, val, self._mv) if self._mv is not None
                                 else pending_prio < c["priority"]):
                reason = "prioridad"
            if reason:
                if rs.last_reason != reason:
                    self._log(t, key, val, thr, reason, rs)
                continue
            enter = thr[0]
            excess = abs(val - enter) / (abs(enter) + 1e-6)
            if mv_now is not None:
                # con la hoja (§3.2): seguridad, anticipados (van a una letra), y después por puntos recuperables
                pts = self._points(key, val, mv_now)
                order = (0 if safety else 1 if key in _ANTICIPADOS else 2, SAFETY_RANK.get(key, 9) if safety else -pts)
            else:
                # sin hoja: aire > figura > caballo > jinete y, dentro, el que más se pasa del umbral
                order = (c["priority"], SAFETY_RANK.get(key, 9) if safety else _CAT_ORDER.get(c["category"], 9))
            eligible.append((order, -excess, key, val, thr, rs))
        if not eligible:
            return self._maybe_refuerzo(t, m, vals, halted, in_transition)
        eligible.sort(key=lambda e: (e[0], e[1]))
        _, _, key, val, thr, rs = eligible[0]
        for _, _, k2, v2, th2, rs2 in eligible[1:]:
            if rs2.last_reason != "prioridad":
                self._log(t, k2, v2, th2, "prioridad", rs2, extra={"gana": key})
        c = self.catalog[key]
        ev = {"metrica": c.get("metric"), "valor": round(float(val), 3), "umbral": thr[0], "salida": thr[1],
              "activo_s": round(t - rs.t_on, 2), "aire": self.gait, "velocidad_ms": _rnd(m["speed_ms"]),
              "ejercicio": m["movement"]}
        if key in _GAIT_BREAK:
            ev["valor"] = self.gait
            ev["frecuencia_hz"] = _rnd(m["gait_freq_hz"])
        text = c["text"]
        ctx = self._cue_context(key)
        if key in _ANTICIPADOS:
            ac = self._antic_ctx.get(key, {})
            text = text.format(letra=ac.get("letra", "?"), aire=ac.get("aire", ""))
            ev.update(tipo="anticipado", letra=ac.get("letra"), aire_pedido=ac.get("aire"))
            self._antic_done.add(ac.get("ident"))
        ev.update(ctx)
        if (c["priority"] == PRIORITY_SAFETY and self._last_key is not None
                and t - self.last_any < self.last_speech_s and self._cuts(key)):
            ev["corta"] = self._last_key           # suena encima de la frase anterior, que aún no ha terminado
        if mv_now is not None:
            ev["puntos_recuperables"] = round(self._points(key, val, mv_now), 2)
        # el contexto que no se conoce (sin reprise, sin velocidad...) no se anota: la evidencia solo lleva medidas
        ev = {k: v for k, v in ev.items() if v is not None}
        cue = Cue(t=t, key=key, text=text, priority=c["priority"], category=c["category"], evidence=ev,
                  t_wall=time.monotonic())
        self.last_emit[key] = t
        self.emit_times.setdefault(key, []).append(t)
        self.last_any = t
        self.last_speech_s = speech_s(text)
        self._last_key = key
        rs.emitted = True
        self._log(t, key, val, thr, None, rs, emitted=True)
        self.cues.append(cue)
        if self.refuerzo and c["priority"] != PRIORITY_SAFETY and (key in _SAMPLE_KEY or key in _REFUERZABLES):
            self._refuerzo_pending = {"key": key, "t": t, "aire": self.gait, "t_good": None}
        return [cue]

    def _maybe_refuerzo(self, t, m, vals, halted, in_transition) -> list[Cue]:
        """ESPEC_AMATEUR §3.4: si tras un aviso la métrica vuelve a estar bien en ≤ 6 s y se mantiene 2 s, "Bien"
        (o "Así, muy bien", alternando). Como mucho uno cada 20 s, con el mismo aire que el aviso y nunca encima de
        otro aviso (respeta la separación como cualquier corrección)."""
        p = self._refuerzo_pending
        if not self.refuerzo or p is None:
            return []
        if self.gait != p["aire"] or halted or t - p["t"] > REFUERZO_WINDOW_S + REFUERZO_HOLD_S + 1.0:
            self._refuerzo_pending = None
            return []
        val, thr, sense = vals.get(p["key"], (None, None, "above"))
        rs = self.state.get(p["key"])
        if val is None or thr is None or rs is None or rs.active:
            p["t_good"] = None
            return []
        if p["t_good"] is None:
            if t - p["t"] > REFUERZO_WINDOW_S:        # no se corrigió a tiempo
                self._refuerzo_pending = None
                return []
            p["t_good"] = t
            return []
        if t - p["t_good"] < REFUERZO_HOLD_S:
            return []
        if (in_transition or t - self._t_last_refuerzo < REFUERZO_COOLDOWN_S
                or t - self.last_any < max(self.min_gap_s, self.last_speech_s)):
            return []
        key = REFUERZOS[self._n_refuerzo % len(REFUERZOS)]
        if key not in self.catalog:
            return []
        c = self.catalog[key]
        ev = {"tipo": "refuerzo", "corrige": p["key"], "metrica": self.catalog[p["key"]].get("metric"),
              "valor": round(float(val), 3), "umbral": thr[0], "bien_s": round(t - p["t_good"], 2)}
        cue = Cue(t=t, key=key, text=c["text"], priority=c["priority"], category=self.catalog[p["key"]]["category"],
                  evidence=ev, t_wall=time.monotonic())
        self._n_refuerzo += 1
        self._t_last_refuerzo = t
        self._refuerzo_pending = None
        self.last_emit[key] = t
        self.emit_times.setdefault(key, []).append(t)
        self.last_any = t
        self.last_speech_s = speech_s(c["text"])
        self._last_key = key
        self.log.append({"t": round(t, 3), "key": key, "valor": ev["valor"], "umbral": thr[0], "emitido": True,
                         "motivo": None, "tipo": "refuerzo", "corrige": p["key"], "aire": self.gait,
                         "ejercicio": m.get("movement")})
        self.cues.append(cue)
        return [cue]

    def _cue_context(self, key: str) -> dict:
        """Datos de la figura para la evidencia del aviso (vuelta del círculo, esquina, mano del galope...)."""
        if key in ("circulo_grande", "circulo_pequeno") and self._circle_ctx:
            return dict(self._circle_ctx)
        if key in ("galope_mano", "cambio_pie"):
            return dict(self._lead_ctx or {})
        if key == "esquina":
            return dict(self._corner_ctx or {})
        if key == "transicion_tarde":
            return dict(self._tt_ctx or {})
        if key == "jinete_descolocado" and self.m.get("rider_lat_off_sd_m") is not None:
            return {"incertidumbre_m": round(float(self.m["rider_lat_off_sd_m"]), 3)}
        if key.startswith("paso_atras") and self._pa_ctx:
            r = self._pa_ctx
            return {"pasos": r.get("pasos"), "distancia_m": r.get("distancia_m"), "giro_deg": r.get("giro_deg"),
                    "desvio_m": r.get("desvio_m")}
        return {}

    def _points(self, key: str, val: float, mv) -> float:
        """Puntos recuperables del aviso (ESPEC_AMATEUR §3.2): coeficiente del ejercicio (o de la nota de conjunto) ×
        la deducción que aplicaría la nota (roca/reglas/umbrales.py, las mismas escalas que scoring.py)."""
        coef = mv.coef
        e = U.escalon
        if key in _GAIT_BREAK or key == "galope_mano":
            return coef * (U.BASE - U.FIREWALL + U.GAIT_FALLO_PTS)
        if key == "cambio_pie":
            return coef * (U.BASE - U.CAP_CAMBIO_NO_REALIZADO)
        if key in ("circulo_grande", "circulo_pequeno"):
            return coef * e(abs(val), U.CIRCULO_ESCALA)
        if key == "linea_recta":
            return coef * e(val / 2, U.LINEA_ESCALA)          # desviación puntual ~ 2 × RMS
        if key == "cesion_paralela":
            return coef * e(val, U.CESION_EJE_ESCALA)
        if key == "travers_grupa":
            return coef * (U.TRAVERS_GRUPA_FUERA_PTS if val < 0 else e(val, U.TRAVERS_ESCALA_MIN))
        if key == "paso_atras_corto":
            return coef * e(val, U.PASO_ATRAS_ESCALA)
        if key in ("paso_atras_recto", "esquina"):
            return coef * 0.5
        if key == "transicion_tarde":
            return coef * e(val, U.TRANSICION_ESCALA)
        if key == "alarga_galope":
            return coef * 1.0
        # postura: notas de conjunto (coeficiente 2 en las hojas de seniors): D del jinete, C del contacto, A del ritmo
        cc = {c["key"]: c["coef"] for c in self.hoja.conjunto} if self.hoja else {}
        if key in ("tronco_adelante", "tronco_atras"):
            return cc.get("D", 2) * e(abs(val), U.CONJ_D_TRONCO_ESCALA)
        if key == "nariz_adelante":
            return cc.get("C", 2) * (1.0 if val < -10 else 0.5)
        if key in ("ritmo_tranquilo", "mas_actividad", "ritmo_regular"):
            return cc.get("A", 2) * 0.5
        if key in ("incurva_dentro", "grupa_recta"):
            return coef * 0.5
        cat = self.catalog[key]["category"]
        return cc.get("C" if cat == "caballo" else "D", 2) * 0.5

    def _gap_needed(self, key: str, safety: bool, gait_prio: bool) -> float:
        """Segundos que tiene que esperar `key` desde el aviso anterior (separación):
          * caída y caballo desbocado (URGENT) que cortan la frase anterior: URGENT_GAP_S (0). Con los 1,5 s de
            GAIT_GAP_S, una corrección justo antes de la caída la retrasaba a 1,60-1,64 s (verificación V9a);
          * otra frase de seguridad que corta una menos grave: GAIT_GAP_S;
          * seguridad y aire: GAIT_GAP_S y, si la anterior aún suena, hasta que termine;
          * el resto: min_gap_s y que haya terminado de sonar la anterior."""
        if safety and self._cuts(key):
            return URGENT_GAP_S if key in URGENT else GAIT_GAP_S
        if gait_prio or safety:
            return max(GAIT_GAP_S, self.last_speech_s)
        return max(self.min_gap_s, self.last_speech_s)

    def _cuts(self, key: str) -> bool:
        """El aviso de seguridad `key` puede sonar sin esperar a la frase anterior (V1): si la anterior es de seguridad
        y menos grave, o si `key` es urgente (caída, caballo desbocado) y la anterior no es de seguridad."""
        last = self._last_key
        if last is None or last == key:
            return False
        last_safety = self.catalog.get(last, {}).get("priority") == PRIORITY_SAFETY
        if last_safety:
            return SAFETY_RANK.get(key, 9) < SAFETY_RANK.get(last, 9)
        return key in URGENT

    def _cooldown(self, key: str, t: float) -> float:
        """cooldown_s del catálogo, que se dobla si la frase ya se ha repetido en los últimos 2 min (×2, ×4 como
        mucho): un error que el jinete no corrige se recuerda cada vez menos, en vez de machacar con lo mismo."""
        base = float(self.catalog[key]["cooldown_s"])
        n = sum(1 for x in self.emit_times.get(key, ()) if t - x < ESCALATE_WINDOW_S)
        return base * 2 ** min(max(n - 1, 0), 2)

    # ------------------------------------------------------------------ registro
    @staticmethod
    def _close(rs: _RuleState) -> None:
        rs.active, rs.emitted, rs.last_reason = False, False, None

    def _log(self, t, key, val, thr, reason, rs, emitted=False, extra=None):
        rs.last_reason = reason
        e = {"t": round(t, 3), "key": key, "valor": _rnd(val), "umbral": None if thr is None else thr[0],
             "emitido": emitted, "motivo": reason, "aire": self.gait, "ejercicio": self.m.get("movement")}
        if extra:
            e.update(extra)
        self.log.append(e)


def _rnd(x, n=3):
    if x is None:
        return None
    try:
        x = float(x)
    except (TypeError, ValueError):
        return x
    return round(x, n) if np.isfinite(x) else None
