"""Exporta un proyecto DeepLabCut entrenado (el del caballo) a ONNX para el modo en vivo (ESPEC_OLA5 §2.2).

    python scripts/fabrica/exportar_onnx.py --config modelos/<proyecto>/config.yaml --out modelos/caballo.onnx
    python scripts/fabrica/exportar_onnx.py --superanimal --out referencia.onnx     # referencia sin ajustar

Escribe `<out>.onnx` y `<out>.json` (bodyparts, tipo, tamaño de entrada, normalización, licencia y comprobación
frente a PyTorch). Implementación: `roca/entrenamiento/exportar.py`. El paquete de `training/entrenar_caballo.py` ya
trae el ONNX; esto sirve para reexportar en el Mac o para proyectos hechos a mano.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--config", help="config.yaml del proyecto DeepLabCut")
    g.add_argument("--superanimal", action="store_true", help="exportar SuperAnimal-Quadruped sin ajustar")
    ap.add_argument("--out", required=True, help="ruta del .onnx (el .json va al lado)")
    ap.add_argument("--shuffle", type=int, default=1)
    ap.add_argument("--snapshot", default="mejor", help="mejor | ultimo | <ruta .pt>")
    ap.add_argument("--tolerancia-px", type=float, default=0.5, help="diferencia máxima con PyTorch (px de la entrada)")
    a = ap.parse_args(argv)

    from roca.entrenamiento.exportar import exportar_proyecto, exportar_superanimal

    if a.superanimal:
        meta = exportar_superanimal(a.out)
    else:
        meta = exportar_proyecto(a.config, a.out, a.shuffle, a.snapshot, a.tolerancia_px)
    c = meta["comprobacion"]
    print(f"{a.out}: {meta['tipo']} {meta['input_size']}, {len(meta['bodyparts'])} puntos · diferencia con PyTorch "
          f"{c['max_px_entrada']} px · licencia {meta['licencia']['estado']}")


if __name__ == "__main__":
    main()
