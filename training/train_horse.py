"""Compatibilidad: entrena el caballo con la orden antigua, traducida a una receta de `entrenar_caballo.py`.

Lo recomendado es una receta versionada (`training/recetas/*.yaml`) y:

    python training/entrenar_caballo.py todo --receta training/recetas/r0_pferd.yaml --salida entrenos/r0_pferd

Esta orden crea esa receta a partir de sus opciones (en `<project-dir>/receta_train_horse.json`) y lanza lo mismo:
revisión de etiquetas, división sin fugas, ajuste fino, ONNX, evaluación y paquete. Para continuar desde un modelo
anterior, `inicio: roca` en la receta (sustituye a --init-snapshot).

    python training/train_horse.py --project-dir modelos --labeled data/pferd_dlc/labeled-data --epochs 60
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project-dir", required=True)
    ap.add_argument("--labeled", nargs="+", required=True, help="carpetas labeled-data/ a combinar")
    ap.add_argument("--name", default="roca-horse")
    ap.add_argument("--net", default="hrnet_w32")
    ap.add_argument("--detector", default="fasterrcnn_mobilenet_v3_large_fpn")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--detector-epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--detector-batch-size", type=int, default=4)
    ap.add_argument("--save-epochs", type=int, default=5)
    ap.add_argument("--test-horses", nargs="*", default=["ID_1"], help="caballos reservados para la prueba")
    ap.add_argument("--device", help="cpu | mps | cuda")
    ap.add_argument("--init-snapshot", help="obsoleto: usa una receta con inicio: roca y paquete_inicio")
    a = ap.parse_args()
    if a.init_snapshot:
        raise SystemExit("--init-snapshot ya no se usa: crea una receta con «inicio: roca» y «paquete_inicio: <paquete "
                         "o carpeta del modelo anterior>» (ver training/recetas/r1_pista.yaml).")
    receta = {"nombre": a.name, "descripcion": "creada por train_horse.py",
              "modelo": {"arquitectura": a.net, "inicio": "superanimal_quadruped" if a.net == "hrnet_w32" else "imagenet",
                         "detector": a.detector},
              "datos": {"fuentes": [{"ruta": str(Path(p).resolve())} for p in a.labeled],
                        "division": {"prueba_caballos": a.test_horses}},
              "entrenamiento": {"epocas": a.epochs, "lote": a.batch_size, "guardar_cada": a.save_epochs,
                                "detector": {"epocas": a.detector_epochs, "lote": a.detector_batch_size}}}
    salida = Path(a.project_dir)
    salida.mkdir(parents=True, exist_ok=True)
    rp = salida / "receta_train_horse.json"
    rp.write_text(json.dumps(receta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Receta: {rp}")
    from training.entrenar_caballo import main as todo

    todo(["todo", "--receta", str(rp), "--salida", str(salida)] + (["--dispositivo", a.device] if a.device else []))


if __name__ == "__main__":
    main()
