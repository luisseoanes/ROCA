"""V9b (2.ª verificación, ola 4): el aviso de seguridad corta la frase en curso de MacSaySpeaker.

Se usa un `say` falso (script en un directorio temporal al principio del PATH) que «habla» durmiendo, para que el
test no dependa del audio ni de la voz instalada y funcione también donde no hay `say`.
"""
import os
import stat
import time

import pytest

from roca.live.contracts import PRIORITY_POSTURE, PRIORITY_SAFETY, Cue

voice = pytest.importorskip("roca.live.voice")

FALSO_SAY = """#!/bin/sh
if [ "$1" = "-v" ] && [ "$2" = "?" ]; then echo "Paulina             es_MX    # Hola"; exit 0; fi
# la frase falsa dura 3 s si el texto lleva "largo" y 0,6 s si no (exec: terminar el script mata al sleep)
case "$*" in *largo*) exec sleep 3;; *) exec sleep 0.6;; esac
"""


@pytest.fixture
def say_falso(tmp_path, monkeypatch):
    d = tmp_path / "bin"
    d.mkdir()
    f = d / "say"
    f.write_text(FALSO_SAY)
    f.chmod(f.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{d}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr(voice, "_VOICES_CACHE", None)
    yield
    monkeypatch.setattr(voice, "_VOICES_CACHE", None)


def cue(key, prio, text):
    return Cue(t=0.0, key=key, text=text, priority=prio, category="jinete", t_wall=time.monotonic())


def test_seguridad_corta_la_frase_en_curso(say_falso):
    s = voice.MacSaySpeaker(voice="Paulina")
    s.say(cue("larga", PRIORITY_POSTURE, "frase largo"))
    time.sleep(0.5)
    t_llega = time.monotonic()
    s.say(cue("caida", PRIORITY_SAFETY, "Atención corta"))
    s.close()
    h = {x["key"]: x for x in s.history}
    assert s.history_keys() == ["larga", "caida"]
    assert h["caida"]["t_start"] - t_llega <= 0.3, "la seguridad debe sonar ya, no al acabar la anterior"
    assert h["larga"]["cortada"] is True
    assert h["larga"]["t_end"] - h["larga"]["t_start"] < 1.5, "la frase cortada no debe durar lo que dura entera"
    assert h["larga"]["t_end"] <= h["caida"]["t_start"] + 0.01
    assert h["caida"]["cortada"] is False


def test_seguridad_corta_a_otra_de_seguridad(say_falso):
    s = voice.MacSaySpeaker(voice="Paulina")
    s.say(cue("a", PRIORITY_SAFETY, "frase largo"))
    time.sleep(0.4)
    t_llega = time.monotonic()
    s.say(cue("b", PRIORITY_SAFETY, "otra"))
    s.close()
    h = {x["key"]: x for x in s.history}
    assert s.history_keys() == ["a", "b"] and h["a"]["cortada"] is True
    assert h["b"]["t_start"] - t_llega <= 0.3


def test_prioridad_mayor_que_cero_no_corta(say_falso):
    s = voice.MacSaySpeaker(voice="Paulina", max_wait_s=10)
    s.say(cue("larga", PRIORITY_POSTURE, "frase largo"))
    time.sleep(0.3)
    t_llega = time.monotonic()
    s.say(cue("figura", 1, "otra"))
    s.say(cue("postura", PRIORITY_POSTURE, "otra"))
    s.close()
    h = {x["key"]: x for x in s.history}
    assert s.history_keys() == ["larga", "figura"]
    assert h["larga"]["cortada"] is False
    assert h["larga"]["t_end"] - h["larga"]["t_start"] >= 2.9, "se dijo entera"
    assert h["figura"]["t_start"] - t_llega > 2.0, "esperó a que acabara"


def test_web_speaker_seguridad_al_momento():
    s = voice.WebSpeaker(port=0, verbose=False)
    try:
        s.say(cue("larga", PRIORITY_POSTURE, "una frase con muchas palabras para que dure bastante rato en el móvil"))
        t0 = time.monotonic()
        s.say(cue("caida", PRIORITY_SAFETY, "Atención"))
        assert "caida" in s.history_keys()
        h = [x for x in s.history if x["key"] == "caida"][0]
        assert h["t_start"] - t0 < 0.1
    finally:
        s.close()
