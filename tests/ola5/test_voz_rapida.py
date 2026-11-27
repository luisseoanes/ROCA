"""Ola 5 (docs/fabrica/ESPEC_OLA5.md §4.1): frases del catálogo preparadas de antemano, sin arrancar `say` cada vez.

Se salta hasta que MacSaySpeaker admita `precarga`. No suena: usa `silencio=True`, que reproduce a volumen 0 por el
mismo camino.
"""
import shutil
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from roca.live.catalog import CATALOG  # noqa: E402
from roca.live.contracts import PRIORITY_POSTURE, Cue  # noqa: E402

voice = pytest.importorskip("roca.live.voice")
pytestmark = pytest.mark.skipif(shutil.which("say") is None, reason="solo macOS")


def _spk(tmp_path):
    try:
        return voice.MacSaySpeaker(voice="Paulina", precarga=True, silencio=True, cache_dir=str(tmp_path))
    except TypeError:
        pytest.skip("MacSaySpeaker aún no admite precarga/silencio/cache_dir (ola 5, roca-voz)")


def test_precarga_todo_el_catalogo(tmp_path):
    s = _spk(tmp_path)
    try:
        faltan = [k for k, c in CATALOG.items() if "{" not in c["text"] and not s.en_cache(k)]
        assert not faltan, f"sin preparar: {faltan}"
    finally:
        s.close()


def test_frase_del_catalogo_sale_de_la_cache_y_rapido(tmp_path):
    s = _spk(tmp_path)
    try:
        key = "talon_abajo"
        retardos = []
        for i in range(5):
            c = Cue(t=float(i), key=key, text=CATALOG[key]["text"], priority=PRIORITY_POSTURE, category="jinete",
                    t_wall=time.monotonic())
            s.say(c)
            time.sleep(1.6)
        s.close()
        for h in s.history:
            assert h.get("fuente") == "cache", f"la frase del catálogo no debe arrancar `say`: {h}"
            retardos.append(h["t_start"] - h["t_wall"])
        retardos.sort()
        print("aviso → inicio de reproducción:", [round(r, 3) for r in retardos])
        assert retardos[len(retardos) // 2] <= 0.15, "con la frase preparada, el reproductor debe arrancar en ≤ 0,15 s"
    finally:
        s.close()


def test_frase_desconocida_sigue_funcionando(tmp_path):
    s = _spk(tmp_path)
    s.say(Cue(t=0.0, key="no_existe", text="Frase nueva", priority=PRIORITY_POSTURE, category="jinete",
              t_wall=time.monotonic()))
    s.close()
    assert s.history and s.history[-1].get("fuente") == "say"
