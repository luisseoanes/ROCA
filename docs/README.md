# Documentación de ROCA

| Carpeta | Para quién | Qué hay |
|---|---|---|
| [producto/](producto/) | Socios, clubes, inversores | [HOJA_DE_RUTA.md](producto/HOJA_DE_RUTA.md) (fases y riesgos), propuesta técnica ([PDF](producto/ROCA_Propuesta_Tecnica.pdf) y [HTML](producto/propuesta_tecnica.html), regenerables con `roca capturas` + `roca documento`) e imágenes |
| [tecnico/](tecnico/) | Desarrollo | [ARQUITECTURA.md](tecnico/ARQUITECTURA.md) (diseño y hardware), [ENTRENAMIENTO_PC.md](tecnico/ENTRENAMIENTO_PC.md) (ajuste fino en el PC con GPU: receta → paquete → instalar en el Mac), [REENTRENAMIENTO.md](tecnico/REENTRENAMIENTO.md) (etiquetado multivista y pseudo-etiquetas) |
| [campo/](campo/) | Quien monta y graba en la pista | [VISITA_CAMPO.md](campo/VISITA_CAMPO.md): qué llevar, cómo colocar las cámaras y cómo grabar |
| [fabrica/](fabrica/) | Agentes y quien los dirige | Especificaciones ([tiempo real](fabrica/ESPEC_TIEMPO_REAL.md), [amateurs adultos](fabrica/ESPEC_AMATEUR.md)), [tablero](fabrica/TAREAS.md) y [verificación](fabrica/VERIFICACION.md) |
| `reglas/` | Jueces y desarrollo | `TRAZABILIDAD.md`: cada regla y umbral con su artículo y página, el código y el test (la escribe `roca-reglas`) |
| `documentacionDOMA/` | Solo en local | Reglamento RFHE, manuales FEI y USDF, artículos de bienestar. **Excluida de git** (derechos de autor); `txt/` tiene el texto extraído |

Cada grabación lleva su propio `LEEME.md` en `sesiones/<sesión>/`, con las cámaras, la sincronización y la
calibración de ese día.
