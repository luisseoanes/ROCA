"""Instala en este Mac un modelo del caballo entrenado en el PC (paquete .zip de training/entrenar_caballo.py).

    roca modelo-instalar roca_modelo_r0_pferd_20261210-1830.zip --activar

Qué hace, en orden, y se para si algo no cuadra:
  1. descomprime en `modelos/<nombre>/` y comprueba el sha256 de cada fichero (paquete dañado o tocado: no se
     instala);
  2. muestra la licencia del modelo (con sus motivos), si se aceptó en la evaluación y sus métricas;
  3. **paridad**: el ONNX en CPU frente a CoreML (lo que usa el modo en vivo) con recortes de la sesión del 12-11 si
     está, o con patrones sintéticos. CoreML puede calcular en fp16: se mide cuánto se mueven los puntos;
  4. **velocidad** con CoreML: inferencias por segundo de un recorte, para saber si llega a ≥ 8 Hz por cámara con 2;
  5. con `--activar`, lo deja como el modelo de `roca live --caballo activo`.

Todo queda en `modelos/<nombre>/roca/instalacion.json`.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from roca.detectors.onnx_pose import ModeloPoseOnnx  # noqa: E402
from roca.entrenamiento import paquete as P  # noqa: E402

SESION = ROOT / "sesiones" / "pista_2026-11-12" / "videos" / "CAM_IPHONE.mp4"
TOL_MEDIANA_PX = 1.0     # en píxeles de la entrada del modelo (256): ~2-3 px de la imagen en 1080p


def recortes_de_prueba(modelo: ModeloPoseOnnx, n: int = 12) -> list[np.ndarray]:
    """Recortes del tamaño de la entrada: de la sesión real si está (zona baja del centro, donde pasa el caballo),
    y si no, patrones con estructura (los aleatorios dan máximos planos y no prueban nada)."""
    out = []
    if SESION.exists():
        import cv2

        cap = cv2.VideoCapture(str(SESION))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1000
        for f in np.linspace(total * 0.2, total * 0.8, n).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
            ok, img = cap.read()
            if not ok:
                continue
            h, w = img.shape[:2]
            rec = img[h // 3: h // 3 + h // 2, w // 4: w // 4 + w // 2]
            out.append(cv2.cvtColor(cv2.resize(rec, (modelo.in_w, modelo.in_h)), cv2.COLOR_BGR2RGB))
        cap.release()
    rng = np.random.default_rng(0)
    while len(out) < n:
        yy, xx = np.mgrid[0:modelo.in_h, 0:modelo.in_w]
        k = len(out)
        r = 127 + 120 * np.sin(xx / (6 + k) + rng.uniform(0, 6)) * np.cos(yy / (8 + k))
        out.append(np.repeat(r[..., None], 3, 2).clip(0, 255).astype(np.uint8))
    return out


def paridad(onnx: Path) -> dict:
    cpu = ModeloPoseOnnx(onnx, provider="cpu")
    try:
        cml = ModeloPoseOnnx(onnx, provider="coreml")
    except Exception as e:  # noqa: BLE001 - sin CoreML (otro sistema): se informa, no se para
        return {"coreml": False, "motivo": str(e)}
    difs, todas, dconf = [], [], []
    for rec in recortes_de_prueba(cpu):
        a, b = cpu.inferir(rec), cml.inferir(rec)
        ok = (a[:, 2] > 0.1) & (b[:, 2] > 0.1)
        difs += list(np.linalg.norm(a[ok, :2] - b[ok, :2], axis=1))
        todas += list(np.linalg.norm(a[:, :2] - b[:, :2], axis=1))
        dconf.append(float(np.abs(a[:, 2] - b[:, 2]).max()))
    # sin puntos con confianza (recortes sin caballo, modelo poco entrenado) se comparan todos: la posición del
    # máximo es igual de determinista aunque la confianza sea baja
    if not difs:
        difs = todas
    d = np.asarray(difs)
    return {"coreml": True, "puntos": int(len(d)),
            "mediana_px_entrada": float(np.median(d)) if len(d) else None,
            "p95_px_entrada": float(np.percentile(d, 95)) if len(d) else None,
            "max_dif_confianza": float(max(dconf)) if dconf else None,
            "proveedores": cml.session.get_providers()}


def velocidad(onnx: Path, n: int = 40) -> dict:
    m = ModeloPoseOnnx(onnx, provider="coreml")
    rec = recortes_de_prueba(m, 1)[0]
    for _ in range(5):          # CoreML compila en las primeras llamadas
        m.inferir(rec)
    t = []
    for _ in range(n):
        t0 = time.perf_counter()
        m.inferir(rec)
        t.append(time.perf_counter() - t0)
    med = float(np.median(t))
    return {"ms_mediana": round(med * 1000, 2), "ms_p95": round(float(np.percentile(t, 95)) * 1000, 2),
            "hz_un_recorte": round(1 / med, 1)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paquete", help=".zip de training/entrenar_caballo.py")
    ap.add_argument("--modelos", default=str(ROOT / "modelos"), help="carpeta de modelos (fuera de git)")
    ap.add_argument("--nombre", default=None, help="nombre de la carpeta (por defecto, el del paquete)")
    ap.add_argument("--sobrescribir", action="store_true")
    ap.add_argument("--activar", action="store_true", help="usarlo en `roca live --caballo activo`")
    ap.add_argument("--sin-comprobar", action="store_true", help="no medir paridad ni velocidad")
    a = ap.parse_args(argv)

    destino = P.instalar(a.paquete, a.modelos, a.nombre, a.sobrescribir)
    man = json.loads((destino / "manifiesto.json").read_text(encoding="utf-8"))
    onnx = destino / "roca" / "caballo.onnx"
    print(f"Instalado en {destino} (huellas de {len(man['ficheros'])} ficheros comprobadas)")
    lic = man.get("licencia") or {}
    print(f"\nLicencia: {lic.get('estado', '¿?').upper()}")
    for mot in lic.get("motivos", []):
        print(f"  - {mot}")
    ac = man.get("aceptacion") or {}
    print(f"\nEvaluación: {'ACEPTADO' if ac.get('aceptado') else 'NO ACEPTADO'}"
          + ("" if ac.get("aceptado") else f" ({'; '.join(ac.get('motivos', [])) or 'sin evaluar'})"))
    for parte, r in (man.get("resumen") or {}).items():
        med, pck = r.get("mediana_px"), r.get("pck_0.1")
        print(f"  {parte}: {r.get('imagenes')} imágenes · mediana {'—' if med is None else f'{med:.1f}'} px · "
              f"PCK@0,1 {'—' if pck is None else f'{pck:.3f}'}"
              + (f" · frente a SuperAnimal: {r['frente_a_referencia']}" if r.get("frente_a_referencia") else ""))

    inst = {"fecha": dt.datetime.now().isoformat(timespec="seconds"), "paquete": Path(a.paquete).name}
    inst["detector_cajas"] = any(destino.glob("dlc-models-pytorch/**/snapshot-detector-*.pt"))
    if not inst["detector_cajas"]:
        print("\n! El paquete no trae detector de cajas (se entrenó con detector.epocas 0): el modo en vivo funciona "
              "(la caja sale del jinete), pero el carril de después con \"dlc_project\" no.")
    if not a.sin_comprobar:
        inst["paridad"] = par = paridad(onnx)
        if par.get("coreml"):
            fmt = lambda v: "—" if v is None else f"{v:.3f}"  # noqa: E731
            print(f"\nCoreML frente a CPU: mediana {fmt(par['mediana_px_entrada'])} px, p95 "
                  f"{fmt(par['p95_px_entrada'])} px (píxeles de la entrada) en {par['puntos']} puntos")
            if par["mediana_px_entrada"] is not None and par["mediana_px_entrada"] > TOL_MEDIANA_PX:
                print(f"  ! CoreML se desvía más de {TOL_MEDIANA_PX} px: usa --dispositivo cpu en el modo en vivo")
            inst["velocidad"] = vel = velocidad(onnx)
            print(f"Velocidad (CoreML, un recorte): {vel['ms_mediana']} ms de mediana · {vel['hz_un_recorte']} Hz")
            if vel["hz_un_recorte"] < 16:
                print("  ! < 16 Hz con un recorte: con 2 cámaras puede no llegar a 8 Hz por cámara (--caballo-cada 2)")
        else:
            print(f"\nSin CoreML: {par.get('motivo')}")
    (destino / "roca" / "instalacion.json").write_text(json.dumps(inst, ensure_ascii=False, indent=1), encoding="utf-8")
    if a.activar:
        P.activar(destino, a.modelos)
        print(f"\nActivado: roca live <sesión> --caballo activo")
    print(f"\nUso:\n  en vivo:   roca live <sesión> --caballo onnx:{onnx}\n"
          f"  después:   \"horse\": {{\"type\": \"dlc_project\", \"config\": \"{destino / 'config.yaml'}\"}} en session.json\n"
          f"  informe:   {destino / 'roca' / 'evaluacion.md'}")


if __name__ == "__main__":
    main()
