"""Eventos sancionables detectables con visión (Art. 19 del Reglamento ET 2026, pág. 23-25).

* Acariciar al caballo por delante de las riendas: -5 la 1.ª y la 2.ª vez, la 3.ª descalifica.
* Mano derecha en las riendas: SOLO en las categorías a una mano (domados). Descalifica ponerla por delante de la
  izquierda o usarla más de 3 s al acortar. A dos manos (iniciados, intermedia, alevines) no se aplica.
* Caída del jinete o del caballo: descalificación (no "eliminación", que es para maltrato y mal comportamiento).
* Los cuatro cascos fuera de la pista, resistencia de más de 15 s y más de 1 minuto en empezar tras la campana:
  descalificación.
* Arrear con la voz o chasquidos (-2): con el audio de la grabación, ver `roca/metrics/audio.py` (experimental).
"""
from __future__ import annotations

import warnings

import numpy as np

from ..core import arena
from ..core.skeleton import hidx, ridx
from ..reglas import umbrales as U
from .gait import _runs


def _dist_point_segment(p, a, b):
    ab = b - a
    t = np.clip(np.sum((p - a) * ab, axis=1) / (np.sum(ab * ab, axis=1) + 1e-9), 0, 1)
    proj = a + t[:, None] * ab
    return np.linalg.norm(p - proj, axis=1)


def detect_caress(R: np.ndarray, H: np.ndarray, fwd: np.ndarray, fps: float, thr: float = U.CARICIA_DIST_M,
                  min_s: float = U.CARICIA_MIN_S) -> list[dict]:
    rh = R[:, ridx("R_hand")]
    lh = R[:, ridx("L_hand")]
    d = _dist_point_segment(rh, H[:, hidx("withers")], H[:, hidx("poll")])
    ahead = np.sum((rh - lh) * fwd, axis=1) > 0.05
    m = np.nan_to_num(d, nan=9) < thr
    m &= ahead
    ev = []
    for a, b in _runs(m):
        if b - a >= int(min_s * fps):
            ev.append({"f0": int(a), "f1": int(b), "dur_s": round((b - a) / fps, 2), "min_dist_m": round(float(np.nanmin(d[a:b])), 2)})
    return ev


def detect_two_hands(R: np.ndarray, fps: float, thr: float = U.MANOS_JUNTAS_M, max_s: float = U.MANO_DERECHA_MAX_S,
                     fwd: np.ndarray | None = None, una_mano: bool = True) -> list[dict]:
    """Mano derecha junto a la izquierda (sobre las riendas) de forma prolongada.

    `una_mano=False` (categorías a dos manos): los eventos se devuelven como información, nunca descalificantes.
    `una_mano=True` (domados): descalifica si dura más de `max_s` (acortar las riendas con la derecha) o si la derecha
    va por delante de la izquierda (> MANO_DERECHA_DELANTE_M hacia la nuca, al menos MANO_DERECHA_DELANTE_MIN_S); para
    lo segundo hace falta `fwd` (eje del caballo).
    """
    rh, lh = R[:, ridx("R_hand")], R[:, ridx("L_hand")]
    d = np.linalg.norm(rh - lh, axis=1)
    ahead = (np.nan_to_num(np.sum((rh - lh) * fwd, axis=1), nan=-9) > U.MANO_DERECHA_DELANTE_M) if fwd is not None \
        else np.zeros(len(R), bool)
    ev = []
    for a, b in _runs(np.nan_to_num(d, nan=9) < thr):
        dur = (b - a) / fps
        if dur >= 0.5:
            delante_s = float(_longest(ahead[a:b]) / fps)
            motivo = ("mas_de_3s" if dur > max_s else "delante" if delante_s >= U.MANO_DERECHA_DELANTE_MIN_S else "")
            ev.append({"f0": int(a), "f1": int(b), "dur_s": round(dur, 2), "delante_s": round(delante_s, 2),
                       "disqualifying": bool(una_mano and motivo), "motivo": motivo if una_mano else "",
                       "aplica": bool(una_mano)})
    return ev


def _longest(m: np.ndarray) -> int:
    r = _runs(np.asarray(m, bool))
    return max((b - a for a, b in r), default=0)


def detect_one_hand(R: np.ndarray, H: np.ndarray, fwd: np.ndarray, fps: float, min_s: float = 5.0,
                    lejos_m: float = 0.30) -> list[dict]:
    """Intermedia (Art. 17, 1.3): conducir a una mano descalifica. Candidatos: la mano derecha a más de `lejos_m` de la
    izquierda durante más de `min_s` (el saludo y una caricia son más cortos). Siempre "revisar": la cámara no ve las
    riendas, solo dónde están las manos (criterio ROCA)."""
    d = np.linalg.norm(R[:, ridx("R_hand")] - R[:, ridx("L_hand")], axis=1)
    ev = []
    for a, b in _runs(np.nan_to_num(d, nan=0) > lejos_m):
        if b - a >= int(min_s * fps):
            ev.append({"f0": int(a), "f1": int(b), "dur_s": round((b - a) / fps, 2),
                       "dist_m": round(float(np.nanmedian(d[a:b])), 2)})
    return ev


def detect_fall(R: np.ndarray, H: np.ndarray, fps: float, f0: int = 0, f1: int | None = None,
                min_off_s: float = U.CAIDA_MIN_S, min_lost_s: float = 2.0, max_drop_m: float = U.CAIDA_DROP_M,
                max_horiz_m: float = U.CAIDA_HORIZ_M) -> list[dict]:
    """Caída del jinete (descalificación, Art. 19, pág. 24 y pág. 29) a partir de la reconstrucción 3D de todas las cámaras.

    Montado: caderas a menos de `max_drop_m` por debajo de la cruz y a menos de `max_horiz_m` en horizontal del
    centro del dorso. Sólo cuenta después de que el jinete haya ido montado al menos 1 s, y dentro de [f0, f1).
      kind "fall"        caderas fuera del caballo >= min_off_s: caída vista en 3D (jinete en el suelo, de pie
                         junto al caballo...). Evidencia directa.
      kind "rider_lost"  jinete no reconstruido en ninguna pareja de cámaras >= min_lost_s con el caballo a la
                         vista: posible caída sin evidencia directa (o fallo del detector). Requiere revisión.
    """
    F = len(R)
    f1 = F if f1 is None else min(F, f1)
    hips = np.stack([R[:, ridx("L_hip")], R[:, ridx("R_hip")]])
    n = np.isfinite(hips[..., 0]).sum(axis=0)
    pelvis = np.where(n[:, None] > 0, np.nansum(hips, axis=0) / np.maximum(n, 1)[:, None], np.nan)
    withers, back = H[:, hidx("withers")], H[:, hidx("mid_back")]
    horse_ok = np.isfinite(withers[:, 0]) & np.isfinite(back[:, 0])
    rider_ok = np.isfinite(pelvis[:, 0])
    with np.errstate(invalid="ignore"):
        drop = withers[:, 2] - pelvis[:, 2]
        horiz = np.linalg.norm(pelvis[:, :2] - back[:, :2], axis=1)
    mounted = rider_ok & horse_ok & (drop < max_drop_m) & (horiz < max_horiz_m)
    cum = np.cumsum(mounted)
    if cum[-1] < fps:
        return []  # nunca hubo un jinete montado (sesión sin jinete)
    start = max(f0, int(np.argmax(cum >= int(fps))))
    win = np.zeros(F, bool)
    win[start:f1] = True
    off = rider_ok & horse_ok & ~mounted & win
    lost = ~rider_ok & horse_ok & win
    ev = []
    for a, b in _runs(off):
        if b - a >= int(min_off_s * fps):
            ev.append({"kind": "fall", "f0": int(a), "f1": int(b), "dur_s": round((b - a) / fps, 2),
                       "hip_height_m": round(float(np.nanmin(pelvis[a:b, 2])), 2),
                       "drop_m": round(float(np.nanmax(drop[a:b])), 2), "dist_m": round(float(np.nanmax(horiz[a:b])), 2)})
    for a, b in _runs(lost):
        if b - a >= int(min_lost_s * fps) and not any(e["f0"] <= b and a <= e["f1"] for e in ev):
            ev.append({"kind": "rider_lost", "f0": int(a), "f1": int(b), "dur_s": round((b - a) / fps, 2)})
    return sorted(ev, key=lambda e: e["f0"])


def detect_horse_fall(H: np.ndarray, fps: float, f0: int = 0, f1: int | None = None, min_s: float = 0.3) -> list[dict]:
    """Caída del caballo: "desde que el caballo toque el suelo con una parte de su cuerpo que no sean los cascos"
    (Art. 19, pág. 24). Dos pruebas en 3D:
      kind "tronco"    cruz, dorso y grupa (mediana) a menos de CAIDA_CABALLO_TRONCO_M del suelo: caballo en el suelo;
      kind "rodilla"   una rodilla o un corvejón a menos de CAIDA_CABALLO_RODILLA_M: ha apoyado algo que no es el casco.
    Las dos durante al menos `min_s`. La de rodilla, con un solo punto, va a revisar.
    """
    F = len(H)
    f1 = F if f1 is None else min(F, f1)
    torso = H[:, [hidx(n) for n in ("withers", "mid_back", "croup")], 2]
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        tz = np.nanmedian(torso, axis=1)
        jz = np.nanmin(H[:, [hidx(n) for n in ("LF_knee", "RF_knee", "LH_hock", "RH_hock")], 2], axis=1)
    win = np.zeros(F, bool)
    win[f0:f1] = True
    ev = []
    for kind, m in (("tronco", np.nan_to_num(tz, nan=9) < U.CAIDA_CABALLO_TRONCO_M),
                    ("rodilla", np.nan_to_num(jz, nan=9) < U.CAIDA_CABALLO_RODILLA_M)):
        for a, b in _runs(m & win):
            if b - a >= int(min_s * fps) and not any(e["f0"] <= b and a <= e["f1"] for e in ev):
                ev.append({"kind": kind, "f0": int(a), "f1": int(b), "dur_s": round((b - a) / fps, 2),
                           "min_z_m": round(float(np.nanmin((tz if kind == "tronco" else jz)[a:b])), 2),
                           "revisar": kind == "rodilla"})
    return sorted(ev, key=lambda e: e["f0"])


def detect_out_of_arena(H: np.ndarray, fps: float, f0: int = 0, f1: int | None = None,
                        margen_m: float = U.FUERA_PISTA_MARGEN_M, min_s: float = U.FUERA_PISTA_MIN_S) -> list[dict]:
    """Los cuatro cascos fuera de los límites de la pista (Art. 19, pág. 23): 40 x 20 m, `roca.core.arena`.

    Distancia de cada casco fuera del cercado (negativa = dentro). Evento si los cuatro están fuera al menos `min_s`.
    "revisar" si alguno está fuera por menos de `margen_m` (dentro del error 3D) o falta en la reconstrucción y se
    supone por los otros tres (los que faltan cuentan como fuera solo si los otros tres lo están por más del margen).
    """
    F = len(H)
    f1 = F if f1 is None else min(F, f1)
    hooves = H[:, [hidx(f"{leg}_hoof") for leg in ("LF", "RF", "LH", "RH")], :2]
    x, y = hooves[..., 0], hooves[..., 1]
    with np.errstate(invalid="ignore"):
        out = np.maximum.reduce([-x, x - arena.LENGTH, np.abs(y) - arena.HALF_W])   # (F,4) m fuera del cercado
    seen = np.isfinite(out)
    o = np.where(seen, out, np.nan)
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mn = np.nanmin(o, axis=1)
    n_seen = seen.sum(axis=1)
    all_out = (n_seen >= 3) & (np.nan_to_num(mn, nan=-9) > 0)
    win = np.zeros(F, bool)
    win[f0:f1] = True
    ev = []
    for a, b in _runs(all_out & win):
        if b - a < max(1, int(min_s * fps)):
            continue
        # seguro: al menos `min_s` con los cuatro cascos reconstruidos y fuera por más del margen
        hondo = (np.nan_to_num(mn[a:b], nan=-9) > margen_m) & (n_seen[a:b] == 4)
        seguro = bool(hondo.sum() >= max(1, int(min_s * fps)))
        k = a + int(np.nanargmax(mn[a:b]))
        ev.append({"f0": int(a), "f1": int(b), "dur_s": round((b - a) / fps, 2),
                   "fuera_min_m": round(float(np.nanmin(mn[a:b])), 2), "fuera_max_m": round(float(mn[k]), 2),
                   "pos": [round(float(v), 2) for v in np.nanmean(hooves[k], axis=0)],
                   "cascos_vistos": int(n_seen[a:b].min()), "revisar": not seguro})
    return ev


def detect_resistance(xy: np.ndarray, visible: np.ndarray, fps: float, f0: int, f1: int,
                      max_s: float = U.RESISTENCIA_MAX_S, avance_m: float = U.RESISTENCIA_AVANCE_M) -> list[dict]:
    """El caballo no avanza durante más de `max_s` dentro de la prueba (Art. 19, pág. 23: resistirse más de 15 s a
    avanzar o al paso atrás). "No avanza" = el centro no se aleja más de `avance_m` en una ventana de `max_s`
    (criterio ROCA). Las paradas de la hoja duran mucho menos. Si el caballo se ve en menos de VISIBLE_MIN_FRAC de la
    ventana, "revisar". La intención (resistencia o el jinete que se para) no la ve la cámara: la evidencia lo dice."""
    n = int(max_s * fps)
    if f1 - f0 <= n:
        return []
    # desplazamiento neto máximo desde el inicio de cada ventana: robusto al ruido 3D (sumar pasos de 3 mm por
    # fotograma da metros en 15 s aunque el caballo esté quieto)
    xy = np.asarray(xy, float)
    stuck = np.zeros(len(xy), bool)
    for a in range(f0, f1 - n, max(1, int(fps // 5))):
        d = np.linalg.norm(xy[a:a + n] - xy[a], axis=1)
        if np.nanmax(d) < avance_m:
            stuck[a:a + n] = True
    ev = []
    for a, b in _runs(stuck):
        vis = float(np.mean(visible[a:b]))
        ev.append({"f0": int(a), "f1": int(b), "dur_s": round((b - a) / fps, 1),
                   "recorrido_m": round(float(np.nanmax(np.linalg.norm(xy[a:b] - xy[a], axis=1))), 2),
                   "visible": round(vis, 2),
                   "revisar": vis < U.VISIBLE_MIN_FRAC})
    return ev


def start_delay(t_campana_s: float | None, t_inicio_s: float, max_s: float = U.INICIO_MAX_S) -> dict | None:
    """Tiempo entre la campana y la entrada por A (Art. 19, pág. 23; cap. III, 1, pág. 26: más de 1 minuto, o empezar
    antes de la campana, descalifica). La hora de la campana no la ve la cámara: la da el operador (None = no
    evaluable)."""
    if t_campana_s is None:
        return None
    d = float(t_inicio_s - t_campana_s)
    return {"t_campana_s": round(float(t_campana_s), 1), "t_inicio_s": round(float(t_inicio_s), 1),
            "retraso_s": round(d, 1), "descalifica": bool(d > max_s or d < 0),
            "motivo": "antes de la campana" if d < 0 else ("más de 1 minuto" if d > max_s else "")}
