"""Orden única `roca <subcomando> [opciones]`: da acceso a todas las herramientas de scripts/ y training/.

    roca                      lista los subcomandos
    roca live ... --help      ayuda de un subcomando (la misma que el script)

Cada subcomando ejecuta su script tal cual (runpy), así que `python scripts/run_live.py ...` sigue funcionando igual.
"""
from __future__ import annotations

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# subcomando -> (script, descripción). Agrupados como en el README.
COMANDOS: dict[str, tuple[str, str]] = {
    # día a día
    "live": ("scripts/run_live.py", "Modo en vivo: avisos por voz mientras se graba (cámaras o reproducción)"),
    "video": ("scripts/run_video.py", "Análisis de después: vídeos sincronizados -> 3D -> nota e informe"),
    "revisar-campo": ("scripts/check_field.py", "Comprobación de cámaras y montaje en la pista"),
    "demo": ("scripts/run_poc.py", "Recorrido sintético de punta a punta (sin cámaras)"),
    # calibración
    "charuco": ("scripts/make_charuco.py", "Genera el tablero ChArUco para imprimir"),
    "calibrar-intrinsecos": ("scripts/calibrate_intrinsics.py", "Intrínsecos de una cámara con el tablero"),
    "calibrar": ("scripts/calibrate_extrinsics.py", "Pose de cada cámara con las letras de la pista"),
    # datos y entrenamiento
    "seleccionar": ("scripts/select_frames.py", "Elige los frames que más enseñan para etiquetar"),
    "etiquetar": ("scripts/label_tool.py", "Herramienta de etiquetado multivista en el navegador"),
    "pseudo": ("scripts/make_pseudolabels.py", "Pseudo-etiquetas a partir de varias cámaras de acuerdo"),
    "entrenar": ("training/entrenar_caballo.py", "Ajuste fino del caballo desde una receta (en el PC con GPU)"),
    "modelo-instalar": ("scripts/instalar_modelo.py", "Instala en el Mac un modelo entrenado (paquete .zip)"),
    "modelo-exportar": ("scripts/fabrica/exportar_onnx.py", "Exporta un proyecto DeepLabCut a ONNX para el vivo"),
    "pferd-descargar": ("scripts/download_pferd.py", "Descarga PFERD (solo investigación, no comercial)"),
    "pferd-a-dlc": ("training/pferd_to_dlc.py", "Convierte PFERD al formato de DeepLabCut"),
    "pferd-validar": ("scripts/validate_pferd.py", "Valida la reconstrucción 3D frente al mocap de PFERD"),
    "pferd-informe": ("scripts/pferd_report.py", "Informe web de una sesión de PFERD"),
    "pferd-overlay": ("scripts/pferd_overlay.py", "Vídeo con los puntos superpuestos"),
    "ver-detecciones": ("scripts/preview_detections.py", "Vídeo de revisión de las detecciones 2D"),
    "jueces": ("scripts/compare_judges.py", "Compara la nota de ROCA con hojas de jueces"),
    # documentos
    "documento": ("scripts/build_doc.py", "Genera la propuesta técnica (HTML/PDF)"),
    "html-unico": ("scripts/build_standalone.py", "Informe en un solo HTML para enviar"),
    "demo-pista": ("scripts/demo_pista.py", "Pista real de la demo: 3D sobre el vídeo de una sesión grabada"),
    "capturas": ("scripts/capturas_web.py", "Capturas del informe web"),
    # fábrica de agentes
    "estado": ("scripts/fabrica/estado.py", "Estado de la fábrica: tests de aceptación por módulo"),
    "bench": ("scripts/fabrica/bench_live.py", "Benchmark del detector en vivo"),
}


def _ayuda() -> None:
    print("Uso: roca <subcomando> [opciones]   (roca <subcomando> --help para sus opciones)\n")
    w = max(map(len, COMANDOS))
    for k, (_, d) in COMANDOS.items():
        print(f"  {k:<{w}}  {d}")


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in ("-h", "--help", "ayuda"):
        _ayuda()
        return 0
    cmd, rest = argv[0], argv[1:]
    if cmd not in COMANDOS:
        print(f"Subcomando desconocido: {cmd}\n")
        _ayuda()
        return 2
    script = ROOT / COMANDOS[cmd][0]
    sys.argv = [str(script), *rest]
    sys.path.insert(0, str(script.parent))
    try:
        runpy.run_path(str(script), run_name="__main__")
    except SystemExit as e:
        return int(e.code or 0) if not isinstance(e.code, str) else (print(e.code) or 1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
