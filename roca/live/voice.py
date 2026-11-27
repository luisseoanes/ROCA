"""Voz del modo en vivo: el aviso del Coach llega al oído del jinete (docs/fabrica/ESPEC_TIEMPO_REAL.md §4.5).

Dos salidas, que se pueden usar a la vez (`MultiSpeaker`):
  * `MacSaySpeaker`: `say` de macOS por el altavoz o auricular del PC. Local y sin internet.
  * `WebSpeaker`: servidor HTTP propio (solo biblioteca estándar) con una página para el móvil del jinete. El móvil
    recibe los avisos por Server-Sent Events y los dice con `speechSynthesis` por su auricular Bluetooth. Así el
    jinete, a 40 m del ordenador, oye el aviso sin cables.

Política común (clase `_QueuedSpeaker`): el aviso tiene que llegar rápido, claro y una sola vez.
  * `say()` nunca bloquea al motor: solo deja el aviso y vuelve.
  * Si no se está hablando, el aviso empieza YA (se marca ocupado dentro de `say()`, sin esperar al hilo, para que
    una ráfaga de avisos no se reordene por una carrera con el hilo).
  * Si se está hablando, hay UNA plaza de espera: se queda el más prioritario (menor `priority`) y, a igualdad, el más
    reciente. Encolar más no tiene sentido: cuando por fin sonara, ya no describiría lo que pasa.
  * Un aviso que lleva más de `max_wait_s` (2 s) esperando se descarta por la misma razón.
  * Un aviso de seguridad (prioridad 0) no espera: corta lo que se está diciendo (`_interrupt()`) y suena al momento.
    El Coach ya solo manda el más grave, así que otro de prioridad 0 corta también al anterior. Los de prioridad > 0
    nunca cortan. La frase cortada queda en `history` con `cortada=True` y su `t_end` real.
  * `close()` espera a lo pendiente y para los hilos.

Cada aviso dicho queda en `history` con sus tiempos (`t_wall` del Cue, inicio y fin), para que el motor mida la
latencia imagen → voz.
"""
from __future__ import annotations

import json
import queue
import select
import shutil
import socket
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .contracts import Cue

MAX_WAIT_S = 2.0          # un aviso que espera más que esto ya no describe lo que pasa: se descarta
HEARTBEAT_S = 10.0        # latido SSE: mantiene abiertas las conexiones a través de routers y del móvil
WEB_LAST_N = 20           # avisos recientes que devuelve /estado


def _cue_dict(cue: Cue) -> dict:
    return {"t": float(cue.t), "key": cue.key, "text": cue.text, "priority": int(cue.priority),
            "category": cue.category}


# ----------------------------------------------------------------------------- política común

class _QueuedSpeaker:
    """Base con la cola de 1 y el hilo que habla. Las subclases implementan `_speak(cue)` (bloqueante)."""

    def __init__(self, max_wait_s: float = MAX_WAIT_S):
        self.max_wait_s = float(max_wait_s)
        self.history: list[dict] = []        # avisos dichos: key, text, priority, t, t_wall, t_start, t_end
        self.dropped: list[dict] = []        # avisos descartados y motivo (reemplazado, viejo)
        self._cv = threading.Condition()
        self._current: tuple[Cue, float] | None = None   # (aviso, momento en que entró) a punto de decirse
        self._pending: tuple[Cue, float] | None = None   # la única plaza de espera
        self._busy = False
        self._closing = False
        self._cut = threading.Event()        # se pidió cortar la frase en curso (aviso de seguridad)
        self._thread = threading.Thread(target=self._run, name=type(self).__name__, daemon=True)
        self._thread.start()

    # -- API Speaker
    def say(self, cue: Cue) -> None:
        now = time.monotonic()
        with self._cv:
            if self._closing:
                return
            if self._age(cue, now, now) > self.max_wait_s:
                self._drop(cue, "viejo")
                return
            if not self._busy:
                self._busy = True
                self._current = (cue, now)
                self._cv.notify_all()
                return
            if cue.priority == 0:
                # seguridad: no espera. Si el hilo aún no ha empezado el actual, se sustituye; si no, se corta.
                if self._current is not None:
                    self._drop(self._current[0], f"reemplazado por {cue.key}")
                    self._current = (cue, now)
                    self._cv.notify_all()
                    return
                if self._pending is not None:
                    self._drop(self._pending[0], f"reemplazado por {cue.key}")
                self._pending = (cue, now)
                self._cut.set()
                cut = True
            else:
                cut = False
            if cut:
                pass
            elif self._pending is None or cue.priority <= self._pending[0].priority:
                # a igualdad de prioridad gana el más reciente
                if self._pending is not None:
                    self._drop(self._pending[0], f"reemplazado por {cue.key}")
                self._pending = (cue, now)
            else:
                self._drop(cue, f"menos prioritario que {self._pending[0].key}")
        if cut:
            self._interrupt()      # fuera del cerrojo: no bloquea al motor ni al hilo

    def close(self) -> None:
        with self._cv:
            self._closing = True
            self._cv.notify_all()
        self._thread.join()
        self._on_close()

    def history_keys(self) -> list[str]:
        return [h["key"] for h in self.history]

    # -- internas
    @staticmethod
    def _age(cue: Cue, t_enq: float, now: float) -> float:
        """Edad del aviso: desde que el Coach lo emitió (`t_wall`) o, si no lo trae, desde que entró aquí."""
        ref = cue.t_wall if cue.t_wall > 0 else t_enq
        return now - ref

    def _drop(self, cue: Cue, why: str) -> None:
        self.dropped.append({**_cue_dict(cue), "motivo": why, "t_wall": cue.t_wall})

    def _run(self) -> None:
        while True:
            with self._cv:
                while self._current is None and not self._closing:
                    self._cv.wait()
                if self._current is None:      # cerrando y sin nada pendiente
                    self._busy = False
                    return
                cue, _ = self._current
                self._current = None
                self._cut.clear()
            t_start = time.monotonic()
            try:
                self._speak(cue)
            except Exception as e:  # noqa: BLE001 — una voz rota no puede tumbar el modo en vivo
                self._drop(cue, f"error: {e}")
            else:
                self.history.append({**_cue_dict(cue), "t_wall": cue.t_wall, "t_start": t_start,
                                     "t_end": time.monotonic(), "cortada": self._cut.is_set()})
            with self._cv:
                now = time.monotonic()
                nxt = self._pending
                self._pending = None
                if nxt is not None and self._age(nxt[0], nxt[1], now) > self.max_wait_s:
                    self._drop(nxt[0], "viejo")
                    nxt = None
                if nxt is not None:
                    self._current = nxt
                else:
                    self._busy = False

    def _speak(self, cue: Cue) -> None:
        raise NotImplementedError

    def _interrupt(self) -> None:
        """Corta la frase en curso (la llama `say()` con un aviso de seguridad). Por defecto no hace nada."""

    def _on_close(self) -> None:
        pass


# ----------------------------------------------------------------------------- implementaciones

class NullSpeaker:
    """Modo silencioso y tests: guarda los avisos en `said`."""

    def __init__(self):
        self.said: list[Cue] = []

    def say(self, cue: Cue) -> None:
        self.said.append(cue)

    def history_keys(self) -> list[str]:
        return [c.key for c in self.said]

    def close(self) -> None:
        pass


_VOICES_CACHE: dict[str, str] | None = None


def mac_voices() -> dict[str, str]:
    """Voces de `say` instaladas: {nombre: idioma}, p. ej. {"Paulina": "es_MX", "Mónica": "es_ES"}."""
    global _VOICES_CACHE
    if _VOICES_CACHE is None:
        out = subprocess.run(["say", "-v", "?"], capture_output=True, text=True, timeout=10).stdout
        voices = {}
        for line in out.splitlines():
            # "Paulina             es_MX    # Hola, me llamo Paulina." (el nombre puede llevar espacios)
            left = line.split("#", 1)[0].rstrip()
            parts = left.rsplit(None, 1)
            if len(parts) == 2:
                voices[parts[0].strip()] = parts[1]
        _VOICES_CACHE = voices
    return _VOICES_CACHE


class MacSaySpeaker(_QueuedSpeaker):
    """`say` de macOS en un hilo. Sin internet; la voz sale por la salida de audio del PC.

    `to_file_dir`: en vez de sonar escribe `<dir>/<n>_<key>.aiff` (`say -o`), para los tests y para medir.
    Si la voz pedida no está instalada se usa otra voz española (y se avisa), para no quedarse mudo en la pista.
    """

    def __init__(self, voice: str = "Paulina", rate: int = 190, to_file_dir: str | None = None,
                 max_wait_s: float = MAX_WAIT_S):
        if shutil.which("say") is None:
            raise RuntimeError("MacSaySpeaker necesita la orden `say` de macOS; en otro sistema usa --voz web o none")
        voices = mac_voices()
        if voices and voice not in voices:
            es = [v for v, lang in voices.items() if lang.startswith("es")]
            if not es:
                raise RuntimeError(f"La voz {voice!r} no está instalada y no hay ninguna voz española "
                                   "(Ajustes del Sistema → Accesibilidad → Contenido leído)")
            print(f"[voz] La voz {voice!r} no está instalada; uso {es[0]!r}")
            voice = es[0]
        self.voice = voice
        self.rate = int(rate)
        self.to_file_dir = Path(to_file_dir) if to_file_dir else None
        if self.to_file_dir:
            self.to_file_dir.mkdir(parents=True, exist_ok=True)
        self._n = 0
        self._proc: subprocess.Popen | None = None
        self._proc_lock = threading.Lock()
        super().__init__(max_wait_s=max_wait_s)

    def _interrupt(self) -> None:
        with self._proc_lock:
            p = self._proc
            if p is not None and p.poll() is None:
                p.terminate()

    def _speak(self, cue: Cue) -> None:
        cmd = ["say", "-v", self.voice, "-r", str(self.rate)]
        if self.to_file_dir:
            self._n += 1
            safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in cue.key)
            cmd += ["-o", str(self.to_file_dir / f"{self._n:03d}_{safe}.aiff")]
        cmd += ["--", cue.text]
        with self._proc_lock:
            proc = self._proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            if self._cut.is_set():       # el corte llegó entre que se decidió hablar y que `say` existía
                proc.terminate()
        _, err = proc.communicate()
        if proc.returncode != 0 and not self._cut.is_set():
            raise RuntimeError(f"say terminó con código {self._proc.returncode}: {err.decode(errors='replace')}")


def local_ip() -> str:
    """IP de esta máquina en la red local (la que usaría para salir). No envía nada: un socket UDP solo elige ruta."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        ip = s.getsockname()[0]
    except OSError:
        ip = "127.0.0.1"
    finally:
        s.close()
    return ip


def _peer_closed(sock: socket.socket) -> bool:
    """True si el otro extremo cerró la conexión (legible y sin datos). El cliente SSE nunca manda nada."""
    try:
        r, _, _ = select.select([sock], [], [], 0)
        return bool(r) and sock.recv(1, socket.MSG_PEEK) == b""
    except OSError:
        return True


class WebSpeaker(_QueuedSpeaker):
    """Servidor HTTP para el móvil del jinete: `GET /jinete` (página), `GET /eventos` (SSE), `GET /estado` (JSON).

    El servidor no sabe cuándo termina de hablar el móvil, así que estima la duración de la frase (ritmo de
    `speechSynthesis` ≈ 2,8 palabras/s más el pitido) y mantiene la misma política de cola que `say`: el móvil no
    recibe un aviso nuevo encima de otro que aún está diciendo, salvo que sea de seguridad, que se envía al momento
    y la página corta lo que estuviera diciendo.
    """

    def __init__(self, host: str = "0.0.0.0", port: int = 8770, max_wait_s: float = MAX_WAIT_S,
                 words_per_s: float = 2.8, verbose: bool = True):
        self.words_per_s = float(words_per_s)
        self._clients: set[queue.Queue] = set()
        self._clients_lock = threading.Lock()
        self._last: list[dict] = []
        # ids crecientes aunque se reinicie el servidor: la página ignora ids ya vistos al reconectar
        self._seq = int(time.time() * 1000)
        self._stop = threading.Event()
        self._t_sent: list[float] = []     # monotonic() de cada envío (para medir say() → evento)
        speaker = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):  # silencio: el motor ya registra lo que importa
                pass

            def do_GET(self):  # noqa: N802
                path = self.path.split("?", 1)[0]
                if path in ("/", "/jinete"):
                    self._send(200, "text/html; charset=utf-8", JINETE_HTML.encode("utf-8"))
                elif path == "/estado":
                    body = json.dumps(speaker.estado(), ensure_ascii=False).encode("utf-8")
                    self._send(200, "application/json; charset=utf-8", body)
                elif path == "/eventos":
                    speaker._serve_sse(self)
                else:
                    self._send(404, "text/plain; charset=utf-8", b"no existe")

            def _send(self, code, ctype, body):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

        class Server(ThreadingHTTPServer):
            daemon_threads = True
            allow_reuse_address = True

        self._server = Server((host, port), Handler)
        self.host = host
        self.port = int(self._server.server_address[1])
        url_host = local_ip() if host in ("", "0.0.0.0") else host
        self.url = f"http://{url_host}:{self.port}/jinete"
        self._srv_thread = threading.Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.2},
                                            name="WebSpeaker-http", daemon=True)
        self._srv_thread.start()
        if verbose:
            print(f"[voz] Página del jinete: {self.url}  (misma WiFi o hotspot del PC; pulsa «Activar voz»)")
        super().__init__(max_wait_s=max_wait_s)

    @property
    def clients(self) -> int:
        with self._clients_lock:
            return len(self._clients)

    def estado(self) -> dict:
        return {"clients": self.clients, "last": list(self._last), "url": self.url}

    def say(self, cue: Cue) -> None:
        # La seguridad no espera: se manda ya aunque el móvil esté diciendo otra cosa (la página la corta).
        if cue.priority == 0 and self._busy:
            self._broadcast(cue)
            self.history.append({**_cue_dict(cue), "t_wall": cue.t_wall, "t_start": time.monotonic(),
                                 "t_end": time.monotonic()})
            return
        super().say(cue)

    def _speak(self, cue: Cue) -> None:
        self._broadcast(cue)
        # ocupa la "voz" lo que tardaría el móvil en decirlo: pitido (0,25 s) + frase
        dur = 0.25 + max(1, len(cue.text.split())) / self.words_per_s
        self._stop.wait(dur)

    def _broadcast(self, cue: Cue) -> None:
        self._seq += 1
        ev = {**_cue_dict(cue), "id": self._seq}
        self._last = (self._last + [ev])[-WEB_LAST_N:]
        msg = f"id: {self._seq}\ndata: {json.dumps(ev, ensure_ascii=False)}\n\n".encode("utf-8")
        with self._clients_lock:
            for q in self._clients:
                q.put(msg)
        self._t_sent.append(time.monotonic())

    def _serve_sse(self, h: BaseHTTPRequestHandler) -> None:
        """Un hilo por móvil. Sin datos al conectar (la página pide /estado), solo `retry` y latidos."""
        q: queue.Queue = queue.Queue()
        try:
            h.send_response(200)
            h.send_header("Content-Type", "text/event-stream; charset=utf-8")
            h.send_header("Cache-Control", "no-store")
            h.send_header("Connection", "keep-alive")
            h.send_header("X-Accel-Buffering", "no")
            h.end_headers()
            h.wfile.write(b"retry: 1500\n: conectado\n\n")
            h.wfile.flush()
        except OSError:
            return
        with self._clients_lock:
            self._clients.add(q)
        try:
            t_beat = time.monotonic()
            while not self._stop.is_set():
                try:
                    msg = q.get(timeout=1.0)
                except queue.Empty:
                    if _peer_closed(h.connection):
                        break           # el móvil cerró: que no cuente en .clients hasta el próximo latido
                    if time.monotonic() - t_beat < HEARTBEAT_S:
                        continue
                    msg = b": latido\n\n"
                if msg is None:
                    break
                t_beat = time.monotonic()
                h.wfile.write(msg)
                h.wfile.flush()
        except OSError:
            pass   # el móvil se fue (pantalla apagada, cobertura): EventSource reconectará solo
        finally:
            with self._clients_lock:
                self._clients.discard(q)
            h.close_connection = True

    def _on_close(self) -> None:
        self._stop.set()
        with self._clients_lock:
            for q in self._clients:
                q.put(None)
        self._server.shutdown()
        self._server.server_close()


class MultiSpeaker:
    """Reparte cada aviso a varias salidas (p. ej. altavoz del PC y móvil). Cada una lleva su propia cola."""

    def __init__(self, speakers: list):
        self.speakers = list(speakers)

    def say(self, cue: Cue) -> None:
        for s in self.speakers:
            s.say(cue)

    def history_keys(self) -> list[str]:
        return self.speakers[0].history_keys() if self.speakers else []

    @property
    def url(self) -> str | None:
        return next((s.url for s in self.speakers if hasattr(s, "url")), None)

    def close(self) -> None:
        for s in self.speakers:
            s.close()


def build_speakers(spec: str, **kw):
    """"mac", "web", "mac+web" o "none". `kw` opcionales: voice, rate, host, port."""
    parts = [p.strip().lower() for p in (spec or "none").split("+") if p.strip()]
    out = []
    for p in parts:
        if p in ("none", "null", "ninguna"):
            continue
        if p == "mac":
            out.append(MacSaySpeaker(**{k: kw[k] for k in ("voice", "rate") if k in kw}))
        elif p == "web":
            out.append(WebSpeaker(**{k: kw[k] for k in ("host", "port") if k in kw}))
        else:
            raise ValueError(f"Salida de voz desconocida: {p!r} (usa mac, web, mac+web o none)")
    if not out:
        return NullSpeaker()
    return out[0] if len(out) == 1 else MultiSpeaker(out)


# ----------------------------------------------------------------------------- página del jinete

JINETE_HTML = """<!doctype html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="theme-color" content="#000000">
<title>ROCA · jinete</title>
<style>
  :root { --bg:#000; --fg:#fff; --ok:#2ecc71; --mal:#ff5a4f; --boton:#ffd60a; --gris:#9a9a9a; }
  * { box-sizing:border-box; }
  html,body { margin:0; height:100%; background:var(--bg); color:var(--fg);
    font-family:-apple-system,system-ui,"Segoe UI",Roboto,sans-serif; }
  body { display:flex; flex-direction:column; padding:16px; gap:16px; }
  #estado { display:flex; align-items:center; gap:10px; font-size:20px; color:var(--gris); }
  #punto { width:18px; height:18px; border-radius:50%; background:var(--mal); flex:none; }
  #estado.ok #punto { background:var(--ok); }
  #activar { flex:1; min-height:55vh; border:0; border-radius:28px; background:var(--boton); color:#000;
    font-size:clamp(40px,12vw,84px); font-weight:800; line-height:1.05; padding:24px; }
  #activar:active { filter:brightness(.85); }
  #aviso { flex:1; display:none; align-items:center; justify-content:center; text-align:center;
    font-size:clamp(44px,13vw,110px); font-weight:800; line-height:1.05; word-break:break-word; }
  #aviso.seguridad { color:var(--mal); }
  body.activo #activar { display:none; }
  body.activo #aviso { display:flex; }
  #pie { font-size:16px; color:var(--gris); text-align:center; }
  #probar { background:none; border:2px solid var(--gris); color:var(--fg); border-radius:14px;
    font-size:20px; padding:12px 18px; display:none; align-self:center; }
  body.activo #probar { display:block; }
</style>
</head>
<body>
  <div id="estado"><span id="punto"></span><span id="estado_txt">Conectando…</span></div>
  <button id="activar">Activar voz</button>
  <div id="aviso">—</div>
  <button id="probar">Probar voz</button>
  <div id="pie">ROCA · avisos de doma en vivo</div>
<script>
"use strict";
const $ = (id) => document.getElementById(id);
let ctx = null, voz = null, lang = "es-ES", activo = false, ultimoId = 0, wake = null;

// Voz española: primero es-ES, luego es-MX, luego cualquier es-*. Las voces llegan tarde en algunos navegadores.
function elegirVoz() {
  const vs = (window.speechSynthesis && speechSynthesis.getVoices()) || [];
  const es = vs.filter(v => (v.lang || "").toLowerCase().startsWith("es"));
  voz = es.find(v => /es[-_]ES/i.test(v.lang)) || es.find(v => /es[-_]MX/i.test(v.lang)) || es[0] || null;
  lang = voz ? voz.lang.replace("_", "-") : "es-ES";
}
if (window.speechSynthesis) { elegirVoz(); speechSynthesis.onvoiceschanged = elegirVoz; }

function pitido() {
  if (!ctx) return 0;
  const o = ctx.createOscillator(), g = ctx.createGain(), t = ctx.currentTime;
  o.type = "sine"; o.frequency.value = 1046;
  g.gain.setValueAtTime(0.0001, t);
  g.gain.exponentialRampToValueAtTime(0.6, t + 0.01);
  g.gain.exponentialRampToValueAtTime(0.0001, t + 0.15);
  o.connect(g); g.connect(ctx.destination); o.start(t); o.stop(t + 0.16);
  return 180;   // ms hasta empezar a hablar
}

function decir(texto, urgente) {
  if (!window.speechSynthesis) return;
  if (urgente || speechSynthesis.speaking) speechSynthesis.cancel();   // el servidor ya marca el ritmo
  const u = new SpeechSynthesisUtterance(texto);
  u.lang = lang; if (voz) u.voice = voz; u.rate = 1.05; u.volume = 1;
  setTimeout(() => speechSynthesis.speak(u), pitido());
}

function mostrar(ev) {
  const a = $("aviso");
  a.textContent = ev.text;
  a.className = ev.priority === 0 ? "seguridad" : "";
}

async function pedirWakeLock() {
  try { if ("wakeLock" in navigator && !wake) { wake = await navigator.wakeLock.request("screen");
        wake.addEventListener("release", () => { wake = null; }); } } catch (e) { /* no disponible */ }
}
document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "visible" && activo) { pedirWakeLock(); if (ctx) ctx.resume(); }
});

// El toque desbloquea el audio: WebAudio y speechSynthesis solo arrancan tras un gesto del usuario.
$("activar").addEventListener("click", () => {
  try { ctx = new (window.AudioContext || window.webkitAudioContext)(); ctx.resume(); } catch (e) { ctx = null; }
  activo = true;
  document.body.classList.add("activo");
  elegirVoz();
  decir("Voz activada", true);
  pedirWakeLock();
});
$("probar").addEventListener("click", () => decir("Prueba de voz", true));

function conectado(si, txt) {
  $("estado").className = si ? "ok" : "";
  $("estado_txt").textContent = txt;
}

fetch("estado").then(r => r.json()).then(e => {
  const l = e.last && e.last[e.last.length - 1];
  if (l) { mostrar(l); ultimoId = l.id || 0; }   // se muestra, no se dice: ya es viejo
}).catch(() => {});

// EventSource reconecta solo (retry: 1,5 s). Con `id` no se repite un aviso ya dicho.
const es = new EventSource("eventos");
es.onopen = () => conectado(true, "Conectado");
es.onerror = () => conectado(false, "Sin conexión, reintentando…");
es.onmessage = (m) => {
  let ev; try { ev = JSON.parse(m.data); } catch (e) { return; }
  if (ev.id && ev.id <= ultimoId) return;
  ultimoId = ev.id || ultimoId;
  mostrar(ev);
  if (activo) decir(ev.text, ev.priority === 0);
  if (navigator.vibrate && ev.priority === 0) navigator.vibrate([200, 80, 200]);
};
</script>
</body>
</html>
"""
