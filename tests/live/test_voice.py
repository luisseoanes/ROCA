"""Aceptación de roca/live/voice.py (agente roca-voz). ESPEC §4.5."""
import json
import shutil
import threading
import time
import urllib.request

import pytest

from roca.live.contracts import PRIORITY_FIGURE, PRIORITY_POSTURE, PRIORITY_SAFETY, Cue, Speaker

voice = pytest.importorskip("roca.live.voice", reason="roca/live/voice.py aún no existe (roca-voz)")


def cue(key, prio=PRIORITY_POSTURE, text=None, t=0.0):
    return Cue(t=t, key=key, text=text or key.replace("_", " "), priority=prio, category="jinete",
               t_wall=time.monotonic())


def test_null_speaker():
    s = voice.NullSpeaker()
    assert isinstance(s, Speaker)
    s.say(cue("manos_quietas"))
    s.close()
    assert [c.key for c in s.said] == ["manos_quietas"]


@pytest.mark.skipif(shutil.which("say") is None, reason="solo macOS")
def test_mac_say_no_bloquea_y_prioriza(tmp_path):
    s = voice.MacSaySpeaker(voice="Paulina", to_file_dir=str(tmp_path))   # escribe .aiff, no suena
    t0 = time.perf_counter()
    s.say(cue("primero", text="Hombros atrás, mira adelante, talón abajo"))
    s.say(cue("menos_urgente", PRIORITY_POSTURE))
    s.say(cue("urgente", PRIORITY_FIGURE))
    assert time.perf_counter() - t0 < 0.05, "say() no puede bloquear"
    s.close()   # espera a que termine lo pendiente
    assert s.history_keys() == ["primero", "urgente"]
    assert len(list(tmp_path.glob("*.aiff"))) == 2


@pytest.mark.skipif(shutil.which("say") is None, reason="solo macOS")
def test_mac_say_descarta_avisos_viejos(tmp_path):
    s = voice.MacSaySpeaker(voice="Paulina", to_file_dir=str(tmp_path))
    s.say(cue("largo", text="Una frase bastante larga para ocupar la voz durante un rato largo de verdad"))
    viejo = cue("viejo")
    viejo.t_wall -= 5.0          # lleva 5 s esperando
    s.say(viejo)
    s.close()
    assert "viejo" not in s.history_keys()


def _sse_reader(url, got, stop):
    with urllib.request.urlopen(url, timeout=5) as r:
        while not stop.is_set():
            line = r.readline().decode("utf-8", "replace")
            if line.startswith("data:"):
                got.append(json.loads(line[5:]))


def test_web_speaker():
    s = voice.WebSpeaker(host="127.0.0.1", port=0)
    try:
        assert isinstance(s, Speaker)
        base = f"http://127.0.0.1:{s.port}"
        assert s.url.startswith("http://")
        html = urllib.request.urlopen(base + "/jinete", timeout=3).read().decode("utf-8")
        assert "speechSynthesis" in html and "Activar voz" in html
        got, stop = [], threading.Event()
        th = threading.Thread(target=_sse_reader, args=(base + "/eventos", got, stop), daemon=True)
        th.start()
        t0 = time.time()
        while s.clients < 1 and time.time() - t0 < 3:
            time.sleep(0.05)
        assert s.clients >= 1
        s.say(cue("talon_abajo", PRIORITY_SAFETY, text="Talón abajo"))
        t0 = time.time()
        while not got and time.time() - t0 < 2:
            time.sleep(0.05)
        assert got and got[-1]["text"] == "Talón abajo" and got[-1]["key"] == "talon_abajo"
        est = json.loads(urllib.request.urlopen(base + "/estado", timeout=3).read())
        assert est["clients"] >= 1 and est["last"][-1]["key"] == "talon_abajo"
        stop.set()
    finally:
        s.close()


def test_build_speakers():
    s = voice.build_speakers("none")
    assert isinstance(s, Speaker)
    s.close()
    with pytest.raises(ValueError):
        voice.build_speakers("altavoz_inexistente")
