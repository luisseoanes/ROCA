"""Estado de la fábrica: ejecuta los tests de aceptación de cada módulo y dice qué está hecho.

    .venv-dlc/bin/python scripts/fabrica/estado.py            # tabla
    .venv-dlc/bin/python scripts/fabrica/estado.py --json     # para el orquestador
    .venv-dlc/bin/python scripts/fabrica/estado.py --rapido   # sin los tests lentos (detector y CLI con vídeo real)

Un módulo está "listo" solo si sus tests pasan y NINGUNO se salta por falta del módulo.
Los tests saltados por otros motivos (sin cámara, sin `say`) se listan aparte.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODULES = [
    ("captura", "roca-captura", "tests/live/test_sources.py"),
    ("detector", "roca-detector", "tests/live/test_detect.py"),
    ("fusion", "roca-fusion", "tests/live/test_fusion.py"),
    ("avisos", "roca-avisos", "tests/live/test_coach.py"),
    ("voz", "roca-voz", "tests/live/test_voice.py tests/live/test_voice_corte.py"),
    ("integracion", "roca-integrador", "tests/live/test_engine.py tests/live/test_engine_3d.py"),
    # ola 4 (docs/fabrica/ESPEC_AMATEUR.md); varios ficheros separados por espacios
    ("ola4-avisos", "roca-avisos", "tests/live/test_coach_amateur.py tests/live/test_coach_hoja.py tests/live/test_coach_frases.py"),
    ("ola4-reglas", "roca-reglas", "tests/test_reglas.py tests/test_reglas_verificacion.py"),
    # ola 5 (docs/fabrica/ESPEC_OLA5.md)
    ("ola5-detector", "roca-detector", "tests/ola5/test_offline_rapido.py"),
    ("ola5-voz", "roca-voz", "tests/ola5/test_voz_rapida.py"),
    ("ola5-modelo", "roca-detector", "tests/ola5/test_modelo_propio.py"),
]
SLOW = {"tests/live/test_detect.py::test_velocidad_dos_camaras_en_paralelo", "tests/live/test_engine.py::test_cli_replay_12_11"}


def run(target: str, extra: list[str]) -> dict:
    t0 = time.time()
    r = subprocess.run([sys.executable, "-m", "pytest", *target.split(), "-q", "-rs", "-p", "no:cacheprovider", *extra],
                       cwd=ROOT, capture_output=True, text=True)
    out = r.stdout + r.stderr
    counts = {k: 0 for k in ("passed", "failed", "skipped", "error")}
    # la línea de resumen de pytest (las librerías pueden escribir después, p. ej. CoreML en stderr)
    summary = [ln for ln in out.splitlines() if re.search(r"\d+ (passed|failed|skipped|errors?)\b.* in [\d.]+s", ln)]
    for n, k in re.findall(r"(\d+) (passed|failed|skipped|errors?)", summary[-1] if summary else ""):
        counts["error" if k.startswith("error") else k] += int(n)
    missing = "aún no existe" in out or "aún no admite" in out or "falta el modelo" in out
    skips = [ln.split("] ", 1)[-1] for ln in out.splitlines() if ln.startswith("SKIPPED")]
    fails = [ln for ln in out.splitlines() if ln.startswith(("FAILED", "ERROR"))]
    if missing and counts["passed"] == 0:
        status = "pendiente"
    elif counts["failed"] or counts["error"] or r.returncode not in (0, 5):
        status = "falla"
    elif missing:
        status = "incompleto"
    else:
        status = "listo"
    return {"status": status, **counts, "skips": skips, "fails": fails, "secs": round(time.time() - t0, 1),
            "tail": "\n".join(out.splitlines()[-40:]) if status == "falla" else ""}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--rapido", action="store_true", help="excluye los tests lentos con vídeo real")
    a = ap.parse_args()
    extra = []
    if a.rapido:
        for s in SLOW:
            extra += ["--deselect", s]
    res = {}
    for key, agent, target in MODULES:
        res[key] = {"agente": agent, "tests": target, **run(target, extra)}
    # sin tests/ola5: tienen su propia fila y sus saltos «pendiente» no deben marcar la suite antigua
    res["suite_antigua"] = {"agente": "-", "tests": "tests (sin live ni ola5)",
                            **run("tests", ["--ignore=tests/live", "--ignore=tests/ola5", *extra])}
    bench = ROOT / "docs" / "fabrica" / "bench.json"
    res["_bench"] = json.loads(bench.read_text()) if bench.exists() else None
    if a.json:
        print(json.dumps(res, ensure_ascii=False, indent=1))
        return
    print(f"{'módulo':<14}{'agente':<18}{'estado':<12}{'ok':>4}{'fallan':>8}{'saltados':>10}{'s':>7}")
    for key, r in res.items():
        if key.startswith("_"):
            continue
        print(f"{key:<14}{r['agente']:<18}{r['status']:<12}{r['passed']:>4}{r['failed'] + r['error']:>8}"
              f"{r['skipped']:>10}{r['secs']:>7}")
        for f in r["fails"]:
            print(f"    {f}")
        for s in r["skips"]:
            if "aún no existe" not in s:
                print(f"    (saltado) {s}")
    print("\nbench.json:", "sí" if res["_bench"] else "todavía no")


if __name__ == "__main__":
    main()
