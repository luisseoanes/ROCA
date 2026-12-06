"""Modo en vivo de ROCA: detecta, triangula y avisa por voz al jinete mientras se graba (docs/fabrica/ESPEC_TIEMPO_REAL.md).

Reproducir una sesión grabada como si fuera directo:
    python scripts/run_live.py sesiones/pista_2026-11-12/session.json --replay --desde 273 --durante 20 --voz mac
    python scripts/run_live.py --replay sesiones/pista_2026-11-12/session.json --velocidad 1 --voz none

Cámaras en directo (índices de OpenCV o URL RTSP/HTTP), con la calibración de un config tipo session.json
(cameras[].name y cameras[].calibration) o con --calib (un json por cámara, en el mismo orden):
    python scripts/run_live.py config_pista.json --camaras 0 1 --voz web --grabar sesiones/2026-12-03
    python scripts/run_live.py --camaras 0 rtsp://192.168.1.20/live --calib calib/c0.json calib/c1.json --voz mac+web

Al terminar (fin del vídeo o Ctrl+C) deja en --salida: live_log.jsonl, cues.json y latencias.json. En modo cámaras
escribe además <grabar>/session.json (vídeos y csv del Recorder) y lanza scripts/run_video.py en segundo plano para
el 3D completo, con los avisos en la línea de tiempo del informe (<salida>/web/index.html), salvo con --sin-3d.

Licencia: el caballo por defecto es SuperAnimal (--caballo guided), solo_prototipo (no comercial). Para el producto,
--caballo onnx:<modelo.onnx> o none.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
try:
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
except Exception:
    pass

import numpy as np  # noqa: E402

from roca.reglas import CATEGORIA_POR_DEFECTO, CATEGORIAS  # noqa: E402
from roca.offline.analysis import tiene_hoja  # noqa: E402

# --categoria solo ofrece las categorías con hoja digitalizada (VERIFICACION V2): con las demás no hay reprise que
# seguir ni nota, y el 3D de después sale como sesión libre
CATEGORIAS_CON_HOJA = sorted(c for c in CATEGORIAS if tiene_hoja(c))
CATEGORIAS_SIN_HOJA = sorted(c for c in CATEGORIAS if c not in CATEGORIAS_CON_HOJA)

LINEA_BASE = "linea_base.json"
# Deriva entre el primer y el último frame (por ajuste lineal de t frente al número de frame, robusto al jitter de
# lectura) a partir de la cual `--remuestrear auto` remuestrea: 1 frame. Con una deriva lineal, el error medio de
# sincronía en la sesión es la mitad de la final, ½ frame (17 ms a 30 fps): la misma precisión que se aceptó al
# sincronizar a mano la sesión del 12-11 (LEEME). El Recorder usa ½ frame entre el primer y el último `t`, que con el
# jitter de lectura salta casi siempre (VERIFICACION F13: 18 ms en 12 s). Los frames perdidos remuestrean siempre.
DRIFT_RESAMPLE_FRAMES = 1.0


def log(*a):
    print(*a, flush=True)


# ----------------------------------------------------------------------------- argumentos

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", nargs="?", help="session.json (reproducción) o config con las calibraciones (cámaras)")
    ap.add_argument("--replay", nargs="?", const=True, default=None, metavar="SESSION_JSON",
                    help="reproducir una sesión grabada (la del argumento o la posicional)")
    ap.add_argument("--desde", type=float, default=0.0, help="segundo de la sesión en que empieza (reproducción)")
    ap.add_argument("--durante", type=float, default=None, help="segundos a reproducir")
    ap.add_argument("--velocidad", type=float, default=1.0, help="1 = tiempo real (reproducción)")
    ap.add_argument("--camaras", nargs="+", default=None, metavar="SPEC", help="índices de OpenCV o URLs")
    ap.add_argument("--calib", nargs="+", default=None, help="un json de calibración por cámara")
    ap.add_argument("--nombres", nargs="+", default=None, help="nombres de las cámaras")
    ap.add_argument("--fps", type=float, default=30.0, help="fps pedidos a las cámaras")
    ap.add_argument("--tam", default=None, help="tamaño pedido a las cámaras, p. ej. 1920x1080")
    ap.add_argument("--grabar", default=None, help="carpeta de la grabación (modo cámaras); por defecto <salida>/grabacion")
    ap.add_argument("--voz", default="mac", help="mac | web | mac+web | none")
    ap.add_argument("--voz-nombre", default="Paulina", help="voz de `say` (Paulina, Mónica)")
    ap.add_argument("--ritmo", type=int, default=190, help="palabras por minuto de `say`")
    ap.add_argument("--puerto", type=int, default=8770, help="puerto de la página del jinete")
    ap.add_argument("--salida", default=None, help="carpeta de salida (por defecto sesiones/<sesión>/live_<fecha>)")
    ap.add_argument("--sin-3d", action="store_true", help="no lanzar el 3D completo al terminar")
    ap.add_argument("--esperar-3d", action="store_true",
                    help="esperar a que termine el 3D y decir si ha dejado reconstrucción e informe")
    ap.add_argument("--sin-reprise", action="store_true", help="lo mismo que --modo libre (compatibilidad)")
    ap.add_argument("--categoria", default=None, choices=CATEGORIAS_CON_HOJA,
                    help="categoría (Art. 17): riendas y hoja. Por defecto la de session.json o senior_iniciados. "
                         "Sin hoja todavía (no se ofrecen): " + ", ".join(CATEGORIAS_SIN_HOJA))
    ap.add_argument("--modo", default=None, choices=("libre", "reprise", "foco"),
                    help="libre (por defecto): postura, aire y figura sin hoja; reprise: sigue la hoja de la "
                         "categoría; foco: solo las áreas de --foco y la seguridad")
    ap.add_argument("--nivel", default="medio", choices=("inicio", "medio", "avanzado"),
                    help="tolerancia de los avisos: inicio = menos avisos (como mucho 1 cada 8 s); avanzado = como la nota")
    ap.add_argument("--foco", nargs="+", default=None, metavar="AREA",
                    help="1-3 áreas para --modo foco (tronco, manos, pierna, mirada, asiento, contacto, aire, ritmo, "
                         "figura, rectitud, incurvacion) o categorías (jinete, caballo)")
    ap.add_argument("--jinete", default=None, help="nombre del jinete (session.json y evolución del binomio)")
    ap.add_argument("--nombre-caballo", default=None,
                    help="nombre del caballo (session.json, línea base y evolución del binomio)")
    ap.add_argument("--linea-base", default=None,
                    help="json de línea base del caballo; por defecto, la de la última sesión del mismo caballo "
                         "(linea_base.json en sesiones/), y si no hay, se aprende en los 2 primeros minutos")
    ap.add_argument("--remuestrear", choices=("auto", "si", "no"), default="auto",
                    help="al terminar, pasar los vídeos grabados a fps constantes en una rejilla común (auto: solo si "
                         "alguna cámara se ha desviado o ha perdido frames)")
    ap.add_argument("--ver", action="store_true", help="ventana con las cámaras, los puntos y el último aviso")
    ap.add_argument("--caballo", default="guided",
                    help="guided (SuperAnimal, solo_prototipo) | onnx:<ruta> | activo (roca modelo-instalar --activar) "
                         "| none")
    ap.add_argument("--caballo-cada", type=int, default=2, help="detectar el caballo 1 de cada N frames")
    ap.add_argument("--dispositivo", default="auto", help="auto | cpu")
    ap.add_argument("--fusion-hz", type=float, default=25.0)
    ap.add_argument("--max-s", type=float, default=None, help="parar tras N segundos de reloj de pared")
    a = ap.parse_args(argv)
    if a.sin_reprise:
        if a.modo not in (None, "libre"):
            ap.error("--sin-reprise es --modo libre: no va con --modo " + a.modo)
        a.modo = "libre"
    a.modo = a.modo or "libre"          # ESPEC_AMATEUR §3.3: libre por defecto en entrenamiento
    if a.modo == "foco" and not a.foco:
        ap.error("--modo foco necesita --foco <áreas> (1-3)")
    if a.foco and not 1 <= len(a.foco) <= 3:
        ap.error("--foco: entre 1 y 3 áreas")
    if a.replay is not None and a.camaras:
        ap.error("--replay y --camaras no van juntos")
    if a.replay is None and not a.camaras:
        ap.error("hace falta --replay o --camaras")
    if a.replay is not None:
        a.session = a.config if a.replay is True else a.replay
        if not a.session:
            ap.error("--replay necesita un session.json")
        if a.velocidad <= 0:
            ap.error("--velocidad debe ser > 0")
    return a


def _now_tag() -> str:
    return dt.datetime.now().strftime("%Y%m%d_%H%M%S")


# ----------------------------------------------------------------------------- piezas

def build_speaker(a):
    from roca.live.voice import build_speakers
    sp = build_speakers(a.voz, voice=a.voz_nombre, rate=a.ritmo, port=a.puerto)
    url = getattr(sp, "url", None)
    if url:
        log(f"Página del jinete: {url}")
    return sp


def build_coach(fps, a, categoria: str, horse: str | None, out: Path, search_roots: list[Path]):
    """Coach con modo, nivel, foco, categoría y línea base del caballo (ESPEC_AMATEUR §3.3)."""
    from roca.live.coach import Coach
    lb, origen = load_linea_base(a.linea_base, horse, search_roots)
    if lb:
        log(f"Línea base del caballo: {origen}")
    else:
        log("Línea base del caballo: se aprende en los 2 primeros minutos"
            + ("" if horse else " (sin --nombre-caballo no se reutiliza entre sesiones)"))
    if not tiene_hoja(categoria):        # p. ej. la categoría viene de un session.json antiguo
        log(f"AVISO: la categoría {categoria} no tiene hoja digitalizada: avisos sin hoja y 3D de después como "
            "sesión libre, sin nota")
    co = Coach(fps, modo=a.modo, nivel=a.nivel, foco=a.foco, categoria=categoria, linea_base=lb)
    log(f"Avisos: modo {a.modo}, nivel {a.nivel}" + (f", foco {', '.join(a.foco)}" if a.foco else "")
        + f", categoría {CATEGORIAS[categoria].nombre} ({CATEGORIAS[categoria].riendas.replace('_', ' ')})")
    return co


def _norm(s) -> str:
    return " ".join(str(s or "").split()).casefold()


def load_linea_base(path: str | None, horse: str | None, roots: list[Path]) -> tuple[dict | None, str]:
    """Línea base {aire: {"freq_hz", "speed_ms", ...}}: la de `path` o, si no, la más reciente de otra sesión del
    mismo caballo (`linea_base.json` con el mismo "caballo"). Se marca su origen para que el Coach no la reaprenda."""
    cands = []
    if path:
        cands = [Path(path)]
    elif _norm(horse):
        for r in roots:
            if Path(r).is_dir():
                cands += [p for p in Path(r).rglob(LINEA_BASE)]
        cands.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    for p in cands:
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not path and _norm(d.get("caballo")) != _norm(horse):
            continue
        lb = d.get("linea_base") or {}
        if not lb:
            continue
        origen = f"{p} ({d.get('fecha', '?')})"
        return {g: {**v, "origen": f"anterior:{d.get('fecha', '?')}"} for g, v in lb.items()}, origen
    return None, ""


def save_linea_base(coach, horse: str | None, dests: list[Path]) -> None:
    lb = coach.linea_base() if hasattr(coach, "linea_base") else {}
    if not lb:
        log("Línea base del caballo: no se ha podido aprender (pocos datos de aire estable)")
        return
    d = {"caballo": horse or "", "fecha": dt.datetime.now().isoformat(timespec="seconds"), "linea_base": lb}
    for dst in dests:
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(json.dumps(_jsonable(d), ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"Línea base guardada: {', '.join(str(x) for x in dests)} ({', '.join(sorted(lb))})")


def resolver_caballo(caballo: str) -> str:
    """`activo` -> `onnx:<modelo activado con roca modelo-instalar --activar>`."""
    if caballo != "activo":
        return caballo
    from roca.entrenamiento.paquete import modelo_activo
    onnx = modelo_activo(ROOT / "modelos")
    if onnx is None:
        raise SystemExit("No hay modelo activo: roca modelo-instalar <paquete.zip> --activar")
    return f"onnx:{onnx}"


def build_dets(n, fps, a):
    from roca.live.detect import build_detectors
    a.caballo = resolver_caballo(a.caballo)
    if a.caballo == "guided":
        log("Caballo: SuperAnimal-Quadruped (solo_prototipo: licencia no comercial; para el producto, "
            "--caballo onnx:<modelo>)")
    elif a.caballo.startswith("onnx:"):
        from roca.detectors.onnx_pose import ModeloPoseOnnx
        meta = ModeloPoseOnnx.leer_meta(a.caballo[5:])
        lic = meta.get("licencia") or {"estado": "revisar", "motivos": ["el modelo no declara su licencia"]}
        log(f"Caballo: {Path(a.caballo[5:]).name} ({meta.get('tipo', 'heatmap')}, licencia {lic.get('estado')})")
        if lic.get("estado") != "comercial":
            for m in lic.get("motivos", [])[:3]:
                log(f"  · {m}")
    t0 = time.time()
    dets = build_detectors(n, fps, {"horse": a.caballo, "horse_every": a.caballo_cada, "device": a.dispositivo})
    log(f"Detectores listos en {time.time() - t0:.1f} s")
    return dets


def warm_up(dets, images):
    """Primeras inferencias fuera del reloj: CoreML compila los modelos en la primera llamada (segundos) y, si se
    hiciera ya en marcha, los primeros estados saldrían con mucho retraso. Luego se olvida el seguimiento."""
    from roca.live.contracts import Frame
    t0 = time.time()
    for c, (d, img) in enumerate(zip(dets, images)):
        if img is None:
            continue
        for k in range(3):     # búsqueda (YOLOX + pose + detector del caballo) y seguimiento (solo pose)
            d(Frame(cam=c, index=k, t=k / 30.0, image=img, t_wall=time.monotonic()))
        # sin nadie en la imagen (cámaras: aún no hay frames reales) la pose no llega a correr: se fuerza una vez
        h, w = img.shape[:2]
        try:
            d.rider._pose(img, [(w * 0.4, h * 0.3, w * 0.1, h * 0.3)])
            if d.horse is not None:
                d.horse.pose(np.zeros((d.crop_px, d.crop_px, 3), np.uint8), (100.0, 100.0, 300.0, 300.0))
        except Exception:  # noqa: BLE001 - detector que no es FastDetector, o sin caballo: no hace falta
            pass
        if hasattr(d, "reset"):
            d.reset()
    log(f"Modelos en caliente en {time.time() - t0:.1f} s")


def first_images(paths, frames):
    from roca.core.video import _cv2
    cv2 = _cv2()
    out = []
    for p, f in zip(paths, frames):
        cap = cv2.VideoCapture(p)
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(f)))
        ok, img = cap.read()
        cap.release()
        out.append(img if ok else None)
    return out


def status_printer(names):
    def show(s):
        hz = " ".join(f"{n}:{h:4.1f}" for n, h in zip(names, s["hz"]))
        cov = "—" if s["cobertura"] is None else f"{s['cobertura'] * 100:3.0f} %"
        lat = "—" if s["latencia_p50_s"] is None else f"{s['latencia_p50_s'] * 1000:.0f} ms"
        c = s["ultimo_aviso"]
        cue = "—" if c is None else f"«{c['text']}» a {c['t']:.1f} s"
        t = "—" if s["t"] is None else f"{s['t']:.1f} s"
        log(f"[{s['t_wall_s']:6.1f} s] t={t}  Hz {hz}  cobertura {cov}  aire {s['aire'] or '—'}  "
            f"latencia {lat}  avisos {s['n_avisos']}  último {cue}")
    return show


# ----------------------------------------------------------------------------- reproducción

def run_replay(a):
    from roca.live.coach import Coach
    from roca.live.engine import LiveViewer, run_live
    from roca.live.fusion import Fusion, load_session_rig
    from roca.live.sources import open_session_source
    from roca.offline.session import frame_plan, load_session

    session = Path(a.session).resolve()
    cfg = load_session(session)
    out = Path(a.salida) if a.salida else session.parent / f"live_{_now_tag()}"
    out.mkdir(parents=True, exist_ok=True)
    rig, dists, fps = load_session_rig(str(session))
    src = open_session_source(str(session), speed=a.velocidad, start_s=a.desde, duration_s=a.durante)
    names = src.names
    # t de la sesión -> t del informe 3D de esa misma sesión (empieza en el primer frame del plan de run_video)
    base, _ = frame_plan([i.n_frames for i in src.infos], src.offsets, cfg.get("start_frame", 0) or 0,
                         cfg.get("stop_frame"), int(cfg.get("stride", 1)))
    report_offset = (int(base[0]) - src.offsets[0]) / fps
    log(f"Reproducción de {session.parent.name}: {len(names)} cámaras a {fps:g} fps, desde {a.desde:g} s"
        + (f" durante {a.durante:g} s" if a.durante else "") + f", velocidad ×{a.velocidad:g}")
    dets = build_dets(len(names), fps, a)
    o0 = src.offsets[0]
    first = [max(0, oc, src.start_frame - o0 + oc) for oc in src.offsets]
    warm_up(dets, first_images(src.paths, first))
    sp = build_speaker(a)
    fu = Fusion(rig, dists, fps, thr_px=float(cfg.get("thr_px", 12.0)))
    categoria = a.categoria or cfg.get("categoria") or CATEGORIA_POR_DEFECTO
    horse = a.nombre_caballo or cfg.get("horse") or None
    co = build_coach(fps, a, categoria, horse, out, [ROOT / "sesiones", session.parent])
    viewer = LiveViewer(names) if a.ver else None
    log(f"Salida: {out}   (Ctrl+C para parar)")
    try:
        res = run_live(src, dets, fu, co, sp, str(out), fusion_hz=a.fusion_hz, max_s=a.max_s,
                       on_status=status_printer(names), viewer=viewer, report_offset_s=report_offset)
    finally:
        if viewer is not None:
            viewer.close()
    summary(res, out)
    save_linea_base(co, horse, [out / LINEA_BASE])
    log(f"Informe 3D de esta sesión con los avisos: ROCA_CUES={out / 'cues.json'} "
        f"{sys.executable} scripts/run_video.py {session}")
    return res


# ----------------------------------------------------------------------------- cámaras

def _camera_rig(a):
    """Calibraciones y nombres de las cámaras: --calib (un json por cámara) o el config posicional."""
    from roca.core.calibration import load_camera
    n = len(a.camaras)
    if a.calib:
        paths = [str(Path(p).resolve()) for p in a.calib]
        names = a.nombres or [Path(p).stem for p in paths]
        cfg_extra = {}
    elif a.config:
        cfgp = Path(a.config).resolve()
        cfg_extra = json.loads(cfgp.read_text(encoding="utf-8"))
        cams = cfg_extra.get("cameras", [])
        paths = [str((cfgp.parent / c["calibration"]).resolve()) for c in cams]
        names = a.nombres or [c.get("name", f"CAM{k}") for k, c in enumerate(cams)]
    else:
        raise SystemExit("Con --camaras hace falta la calibración: un config con cameras[].calibration o --calib")
    if len(paths) != n:
        raise SystemExit(f"{n} cámaras y {len(paths)} calibraciones: tiene que haber una por cámara")
    rig, dists = [], []
    for p, nm in zip(paths, names):
        cam, D = load_camera(p)
        cam.name = nm
        rig.append(cam)
        dists.append(D)
    return rig, dists, paths, list(names), cfg_extra


def fit_drift_s(csv_path: str, fps: float) -> float | None:
    """Deriva de una grabación: (duración real) − (duración a fps nominales), con la duración real sacada del ajuste
    lineal de `t` frente al número de frame grabado (no del primer y último `t`, que llevan el jitter de lectura)."""
    t = []
    with open(csv_path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if str(row.get("descartado", "0")) == "0":
                t.append(float(row["t"]))
    if len(t) < 3:
        return None
    k = np.arange(len(t))
    slope = np.polyfit(k, np.asarray(t), 1)[0]
    return float((slope - 1.0 / fps) * (len(t) - 1))


def _first_t(csv_path: str) -> float | None:
    with open(csv_path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if str(row.get("descartado", "0")) == "0":
                return float(row["t"])
    return None


def write_session(rec_dir: Path, info: dict, names, calib_paths, fps, cfg_extra) -> tuple[Path, float]:
    """session.json para scripts/run_video.py con lo grabado. Devuelve la ruta y el `t` en vivo del frame 0 de la
    cámara 0 (origen del informe).

    Si el Recorder ha remuestreado (`videos_cfr`), se usan esos vídeos: todos en la misma rejilla `t0_cfr + k/fps`,
    así que `offset_frames` = 0 y el frame k es el mismo instante en todas, aunque una cámara haya ido a otros fps o
    haya perdido frames. Si no, los mp4 tal cual con desfases por el `t` del primer frame de cada csv (vale cuando
    las cámaras han dado los fps pedidos sin pérdidas, que es cuando el Recorder dice que no hace falta remuestrear)."""
    cdir = rec_dir / "calib"
    cdir.mkdir(parents=True, exist_ok=True)
    cfr = info.get("videos_cfr")
    if cfr:
        videos, offsets, t_origin = cfr, [0] * len(cfr), float(info["t0_cfr"])
    else:
        t0s = [_first_t(p) for p in info["timestamps"]]
        if any(t is None for t in t0s):
            raise RuntimeError("Alguna cámara no ha grabado ningún frame: no se puede preparar el 3D")
        T0 = max(t0s)
        videos, offsets, t_origin = info["videos"], [int(round((T0 - t0) * fps)) for t0 in t0s], t0s[0]
        bad = [n for n, need in zip(names, info.get("needs_resample", [])) if need]
        if bad:
            log(f"AVISO: {', '.join(bad)} se han desviado de {fps:g} fps o han perdido frames y no se ha remuestreado: "
                "el 3D derivará (usa --remuestrear auto)")
    cams = []
    for nm, vid, cp, off in zip(names, videos, calib_paths, offsets):
        dst = cdir / f"{nm}.json"
        if Path(cp).resolve() != dst.resolve():
            shutil.copy2(cp, dst)
        cams.append({"name": nm, "video": os.path.relpath(vid, rec_dir), "calibration": f"calib/{nm}.json",
                     "offset_frames": off})
    cfg = {"rider": cfg_extra.get("rider", ""), "horse": cfg_extra.get("horse", ""),
           "categoria": cfg_extra.get("categoria") or CATEGORIA_POR_DEFECTO, "cameras": cams,
           "sync": {"method": "offsets"}, "start_frame": 0, "stop_frame": None, "stride": 1,
           "min_conf": cfg_extra.get("min_conf", 0.4), "thr_px": cfg_extra.get("thr_px", 12),
           "smoother": cfg_extra.get("smoother", "butterworth"),
           "detectors": cfg_extra.get("detectors", {"horse": {"type": "rider_guided",
                                                              "detector_name": "fasterrcnn_mobilenet_v3_large_fpn"},
                                                    "rider": {"type": "rtmpose", "model": "wholebody"}}),
           "work_dir": "work", "live": {"grabado": dt.datetime.now().isoformat(timespec="seconds"),
                                        "fps_pedidos": fps, "remuestreado": bool(cfr),
                                        "fps_medidos": info.get("fps_measured"), "deriva_s": info.get("drift_s")}}
    p = rec_dir / "session.json"
    p.write_text(json.dumps(_jsonable(cfg), ensure_ascii=False, indent=1), encoding="utf-8")
    return p, t_origin


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    return o


def _retime_cues(cues_path: Path, t_origin: float) -> None:
    """t_informe = t en vivo - t del frame 0 de la cámara 0 (el informe empieza en ese frame)."""
    d = json.loads(cues_path.read_text(encoding="utf-8"))
    for c in d.get("emitidos", []):
        c["t_informe"] = round(c["t"] - t_origin, 3)
    d.setdefault("reloj", {})["report_offset_s"] = t_origin
    cues_path.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")


def launch_3d(session_json: Path, out: Path, cues: Path) -> subprocess.Popen:
    """scripts/run_video.py en segundo plano, con el informe en <salida>/web (no pisa web/data del repositorio).
    run_video guarda `work/reconstruction.npz` antes de analizar y, si la clase no es la reprise, hace un informe de
    sesión libre sin nota (roca/offline/free_session.py), así que una clase libre ya no se queda sin 3D ni informe."""
    web = out / "web"
    web.mkdir(parents=True, exist_ok=True)
    for f in ("index.html", "app.js", "styles.css"):
        shutil.copy2(ROOT / "web" / f, web / f)
    env = dict(os.environ, ROCA_CUES=str(cues))
    logf = open(out / "run_video.log", "w", encoding="utf-8")
    p = subprocess.Popen([sys.executable, str(ROOT / "scripts" / "run_video.py"), str(session_json), "--web",
                          str(web)], stdout=logf, stderr=subprocess.STDOUT, env=env, cwd=str(ROOT),
                         start_new_session=True)
    log(f"3D completo en segundo plano (pid {p.pid}): registro en {out / 'run_video.log'}; "
        f"al acabar, abre {web / 'index.html'}")
    return p


def run_cameras(a):
    from roca.live.coach import Coach
    from roca.live.engine import LiveViewer, run_live
    from roca.live.fusion import Fusion
    from roca.live.sources import CameraSource, Recorder

    rig, dists, calib_paths, names, cfg_extra = _camera_rig(a)
    out = Path(a.salida) if a.salida else (Path(a.grabar) if a.grabar else ROOT / "sesiones" / f"live_{_now_tag()}")
    out.mkdir(parents=True, exist_ok=True)
    rec_dir = Path(a.grabar) if a.grabar else out / "grabacion"
    specs = [int(s) if s.isdigit() else s for s in a.camaras]
    size = tuple(int(v) for v in a.tam.lower().split("x")) if a.tam else None
    src = CameraSource(specs, fps=a.fps, size=size, names=names)
    for nm, cam, sz in zip(names, rig, src.sizes):
        if sz != (0, 0) and (cam.width, cam.height) != tuple(sz):
            log(f"AVISO: {nm} da {sz[0]}x{sz[1]} y su calibración es {cam.width}x{cam.height}: el 3D saldrá mal")
    sizes = [tuple(s) if s != (0, 0) else (size or (rig[k].width, rig[k].height)) for k, s in enumerate(src.sizes)]
    rec = Recorder(str(rec_dir), names, a.fps, sizes)
    # CameraSource necesita abrir las cámaras para saber su tamaño, y el Recorder lo necesita para crear los mp4:
    # se le engancha después de abrirlas (antes de start(), así que no se pierde ningún frame)
    src.set_recorder(rec)
    log(f"Cámaras: {', '.join(f'{n} ({s})' for n, s in zip(names, a.camaras))} a {a.fps:g} fps; grabando en {rec_dir}")
    dets = build_dets(len(names), a.fps, a)
    warm_up(dets, [np.zeros((h, w, 3), np.uint8) for w, h in sizes])
    sp = build_speaker(a)
    fu = Fusion(rig, dists, a.fps)
    categoria = a.categoria or cfg_extra.get("categoria") or CATEGORIA_POR_DEFECTO
    horse = a.nombre_caballo or cfg_extra.get("horse") or None
    cfg_extra = {**cfg_extra, "categoria": categoria, "horse": horse or "",
                 "rider": a.jinete or cfg_extra.get("rider", "")}
    co = build_coach(a.fps, a, categoria, horse, out, [ROOT / "sesiones", out.parent, rec_dir.parent])
    viewer = LiveViewer(names) if a.ver else None
    log(f"Salida: {out}   (Ctrl+C para parar)")
    try:
        res = run_live(src, dets, fu, co, sp, str(out), fusion_hz=a.fusion_hz, max_s=a.max_s,
                       on_status=status_printer(names), viewer=viewer)
    finally:
        if viewer is not None:
            viewer.close()
        info = rec.close(resample=False)
    drift = [fit_drift_s(p, a.fps) for p in info["timestamps"]]
    info["drift_fit_s"] = drift
    info["needs_resample"] = [bool(dp > 0 or (d is not None and abs(d) > DRIFT_RESAMPLE_FRAMES / a.fps))
                              for dp, d in zip(info["dropped"], drift)]
    do_rs = {"auto": any(info["needs_resample"]), "si": True, "no": False}[a.remuestrear]
    t_rs = time.time()
    if do_rs:
        info = {**info, **rec.close(resample=True), "drift_fit_s": drift, "needs_resample": info["needs_resample"]}
    log(f"Grabado: {', '.join(f'{n} {w} frames ({d} descartados)' for n, w, d in zip(names, info['written'], info['dropped']))}")
    log(f"  fps medidos {[None if f is None else round(f, 2) for f in info['fps_measured']]}, deriva (ajuste) "
        f"{[None if d is None else round(d, 3) for d in drift]} s; umbral {1000 * DRIFT_RESAMPLE_FRAMES / a.fps:.0f} ms"
        + (f"; remuestreado a {a.fps:g} fps constantes en {time.time() - t_rs:.0f} s" if info.get("videos_cfr")
           else "; sin remuestrear"))
    summary(res, out)
    save_linea_base(co, horse, [out / LINEA_BASE, rec_dir / "work" / LINEA_BASE])
    cues = out / "cues.json"
    try:
        sess, t_origin = write_session(rec_dir, info, names, calib_paths, a.fps, cfg_extra)
        _retime_cues(cues, t_origin)
        work = rec_dir / "work"
        work.mkdir(exist_ok=True)
        shutil.copy2(cues, work / "cues.json")        # junto a la reconstrucción
        log(f"Sesión para el 3D: {sess}")
    except Exception as e:  # noqa: BLE001
        log(f"No se ha podido preparar el session.json: {e}")
        return res
    if a.sin_3d:
        log(f"3D no lanzado (--sin-3d). Para hacerlo: ROCA_CUES={cues} {sys.executable} scripts/run_video.py {sess}")
    elif len(names) < 2:
        log("3D no lanzado: run_video.py necesita al menos 2 cámaras")
    else:
        p = launch_3d(sess, out, cues)
        if a.esperar_3d:
            check_3d(p, rec_dir, out)
    return res


def check_3d(p: subprocess.Popen, rec_dir: Path, out: Path) -> bool:
    """Espera al 3D y dice qué ha dejado (reconstrucción, informe con nota, de sesión libre o mínimo) y por qué: el
    aviso de `run_video.log` o, si ha fallado, su última línea (VERIFICACION F11)."""
    t0 = time.time()
    log("Esperando al 3D completo…")
    code = p.wait()
    npz = rec_dir / "work" / "reconstruction.npz"
    rep = out / "web" / "data" / "report.json"
    ok = code == 0 and npz.exists() and rep.exists()
    lines = [x.strip() for x in (out / "run_video.log").read_text(encoding="utf-8", errors="replace").splitlines()
             if x.strip()] if (out / "run_video.log").exists() else []
    nota = ""
    if rep.exists():
        r = json.loads(rep.read_text(encoding="utf-8"))
        sc = r.get("score", {})
        kind = ("informe mínimo, sin datos 3D suficientes" if sc.get("empty") else
                "sesión libre, sin nota" if r["meta"].get("free") else f"nota {sc.get('percent')} %")
        plan = r.get("plan") or {}
        nota = (f"{kind}, {len(r.get('cues', []))} avisos en la línea de tiempo, "
                f"{len(plan.get('prioridades', []))} prioridades en el plan")
    motivo = next((x for x in reversed(lines) if "AVISO" in x), None) if ok else (lines[-1] if lines else "sin registro")
    log(f"3D {'terminado' if ok else 'con PROBLEMAS'} en {time.time() - t0:.0f} s (código {code}): reconstrucción "
        f"{'sí' if npz.exists() else 'NO'} ({npz}), informe {'sí' if rep.exists() else 'NO'} ({out / 'web' / 'index.html'})"
        + (f"; {nota}" if nota else "") + (f". Motivo: {motivo}" if motivo else "") + f". Registro: {out / 'run_video.log'}")
    return ok


def summary(res, out):
    lat = res["latencias"]

    def ms(v):
        return "—" if v is None else f"{v * 1000:.0f} ms"
    log("")
    log(f"Fin{' (interrumpido)' if res['interrumpido'] else ''}: {res['n_estados']} estados, {res['n_avisos']} avisos, "
        f"{lat['duracion_s']} s")
    log(f"  Hz por cámara: {lat['hz_por_camara']}   instantes {lat['instantes']}   "
        f"triangulado medio {lat['triangulado_medio']}")
    log(f"  imagen→estado p50 {ms(lat['imagen_a_estado_p50_s'])}  p95 {ms(lat['imagen_a_estado_p95_s'])}")
    log(f"  imagen→aviso  p50 {ms(lat['imagen_a_aviso_p50_s'])}  p95 {ms(lat['imagen_a_aviso_p95_s'])}")
    extra = lat.get("imagen_a_sonido_estimado_p95_s")
    log(f"  imagen→voz ({lat['voz_salida']}) p50 {ms(lat['imagen_a_voz_p50_s'])}  p95 {ms(lat['imagen_a_voz_p95_s'])}"
        + (f"  (sonido, estimado: p95 {ms(extra)})" if extra is not None else ""))
    cues = json.loads((out / "cues.json").read_text(encoding="utf-8"))
    for c in cues["emitidos"]:
        log(f"  {c['t']:8.2f} s  {'refuerzo' if c.get('tipo') == 'refuerzo' else 'aviso   '}  «{c['text']}»  "
            f"({c['key']}, {c['category']}, latencia {ms(c.get('latencia_s'))})")
    log(f"Ficheros: {out / 'live_log.jsonl'}, {out / 'cues.json'}, {out / 'latencias.json'}")


def main(argv=None):
    a = parse_args(argv)
    if a.replay is not None:
        run_replay(a)
    else:
        run_cameras(a)


if __name__ == "__main__":
    main()
