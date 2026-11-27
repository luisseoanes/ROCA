---
name: fabrica
description: Orquesta la fábrica de agentes que construye el modo en vivo de ROCA (captura multicámara, detección rápida, triangulación en vivo, avisos de doma y voz al jinete). Lanza las olas de agentes, comprueba los tests de aceptación, reparte los fallos a su agente dueño y repite hasta que el verificador da APTO. Úsalo cuando el usuario escriba /fabrica o pida avanzar, continuar o ver el estado del modo en vivo.
---

# /fabrica: orquestador del modo en vivo

Argumentos opcionales: `estado` (solo informa), `ola 1|2|3` (fuerza una ola), `<módulo>` (`captura`, `detector`,
`fusion`, `avisos`, `voz` o `integracion`: relanza solo ese agente). Sin argumentos se avanza todo lo posible.

Referencias: `docs/fabrica/ESPEC_TIEMPO_REAL.md` y `docs/fabrica/ESPEC_AMATEUR.md` (qué; la segunda manda en reglas
y avisos), `docs/fabrica/TAREAS.md` (quién y estado),
`roca/live/contracts.py` (interfaces) y `.claude/agents/roca-*.md` (cada agente).

## Paso 0. Estado real
```
.venv-dlc/bin/python scripts/fabrica/estado.py --json --rapido
```
El estado lo deciden **los tests**, no lo que diga `TAREAS.md`. Si no coinciden, manda el resultado de los tests y
corrige la fila. Con `estado`, enseña la tabla al usuario y para.

## Paso 1. Ola 1: piezas en paralelo
Para cada módulo de `captura`, `detector`, `fusion`, `avisos` y `voz` cuyo estado no sea `listo`, lanza **en el
mismo mensaje** (en paralelo) un Agent con `subagent_type` igual a su agente (`roca-captura`, `roca-detector`,
`roca-fusion`, `roca-avisos`, `roca-voz`). **Sin** `isolation: "worktree"`: el árbol de trabajo tiene cambios sin
commit que los worktrees no verían, y los ficheros de cada agente no se solapan.

Prompt de cada agente:
> Ejecuta tu paquete de trabajo de la fábrica de ROCA según tu definición. Estado actual de tus tests:
> <estado, fallos y cola del módulo, del JSON>. <Si es un reintento: los fallos concretos que hay que arreglar y lo que
> dijo el verificador.> Termina con tu informe tal como pide tu definición.

Espera a que terminen todos. Luego vuelve al paso 0.
- Los módulos en `falla` o `incompleto` vuelven a su agente (SendMessage al mismo agente si sigue disponible; si
  no, uno nuevo) con la cola de los tests. **Máximo 3 reintentos por módulo.** Después, márcalo `bloqueado` en
  `TAREAS.md` y sigue con lo demás.
- Si un agente pide un cambio de contrato, no lo resuelvas tú: queda para el integrador.

`detector` necesita los vídeos reales y es lento. Si sus tests se saltan porque falta la sesión del 12-11 o rtmlib,
dilo y no lo cuentes como `listo`.

## Paso 2. Ola 2: integración
Cuando `captura`, `fusion`, `avisos` y `voz` estén `listo`, lanza `roca-integrador`. `detector` puede estar en curso
o bloqueado: el integrador puede trabajar con el detector oráculo de los tests, pero la prueba real
(`test_cli_replay_12_11`) necesita el detector. Pásale los informes de la ola 1 (resumidos) y los cambios de contrato
pedidos. Vuelve al paso 0 con los tests completos (sin `--rapido`).

## Paso 3. Ola 3: verificación
Cuando todo esté `listo`, lanza `roca-verificador`.
- Si da **NO APTO**: reparte cada fallo a su agente dueño. Los independientes van en paralelo; los de integración
  van después de los de las piezas. Repite el paso 3. Máximo 3 ciclos de verificación.
- Si da **APTO**: pasa al paso 4.

## Paso 4. Informe al usuario
En español, breve:
- tabla de módulos con estado y números clave (Hz por cámara, latencia p95, MPJPE causal, avisos falsos por
  minuto), sacados de `estado.py` y `VERIFICACION.md`;
- veredicto del verificador y fallos abiertos;
- cómo probarlo:
  `.venv-dlc/bin/python scripts/run_live.py sesiones/pista_2026-11-12/session.json --replay --desde 273 --durante 60 --voz mac+web`;
- qué falta para la pista (cámaras en B y E, red, auricular) y qué queda como `solo_prototipo` por licencias.

## Ola 4: reglas y avisos para amateurs adultos (ESPEC_AMATEUR §5)
1. En paralelo: `roca-reglas` (§2 completo) y `roca-avisos` (§3, la parte que no depende de las hojas nuevas).
2. `roca-avisos` otra vez, cuando `roca-reglas` esté listo: avisos que dependen de las hojas.
3. `roca-integrador`: `categoria`, `modo`, `nivel` y `foco` de punta a punta, y plan de entrenamiento en el informe.
4. `roca-verificador`: todo frente a ESPEC_AMATEUR y frente a los PDFs (`docs/documentacionDOMA/txt/`).
Los fallos se reparten igual que en las olas 1–3.

## Reglas del orquestador
- Tú no escribes el código de los módulos: lo hacen los agentes. Tú lanzas, compruebas con tests y repartes.
- No relajes criterios ni tests para cerrar antes. Lo que no se cumpla se informa tal cual.
- No hagas commits. Al final ofrece al usuario hacer un commit (sin línea de coautor).
- Avisa al usuario en una línea al empezar cada ola y al terminarla.
