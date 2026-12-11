/* ROCA — secciones de la demo completa, encima del informe de app.js:
 *   Informe de la prueba (app.js) · Pista real (vídeo real + 3D) · En vivo · Validación PFERD · Cómo funciona.
 * Datos: window.ROCA_PISTA (data/pista_local.js, scripts/demo_pista.py: vídeo de personas reales, solo en local y
 * dentro de dist/ROCA.html), window.ROCA_REPORT (avisos del modo en vivo sobre el recorrido, scripts/run_poc.py) y
 * window.ROCA_PFERD. Se carga DESPUÉS de app.js: app.js engancha todos los `.seg button` que existen al arrancar, y
 * este fichero crea su HTML después para no heredar esos manejadores.
 */
(function () {
  "use strict";
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
  const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const fmt = (v, d = 1) => (v == null || Number.isNaN(v) ? "—" : Number(v).toLocaleString("es-ES", { minimumFractionDigits: d, maximumFractionDigits: d }));
  const fmtT = (t) => { t = Math.max(0, t); const m = Math.floor(t / 60); const s = Math.floor(t % 60); return `${m}:${String(s).padStart(2, "0")}`; };
  const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  const R = window.ROCA_REPORT || {};
  const PI = window.ROCA_PISTA;
  const PF = window.ROCA_PFERD;

  // ------------------------------------------------------------------ secciones
  const MODOS = [
    { id: "informe", label: "Informe de la prueba", sub: () => (R.meta ? R.meta.test : "") },
    { id: "pista", label: "Pista real · vídeo y 3D", sub: () => "Grabación real con dos móviles: el 3D de ROCA sobre el vídeo" },
    { id: "vivo", label: "En vivo · avisos por voz", sub: () => "Correcciones al jinete mientras monta" },
    { id: "pferd", label: "Validación con mocap", sub: () => "PFERD: vídeo de 10 cámaras y mocap de 132 marcadores" },
    { id: "como", label: "Cómo funciona", sub: () => "De las cámaras a la nota, con lo medido en cada paso" },
  ];
  const main = $("main.layout");
  main.dataset.modo = "informe";
  const nav = document.createElement("nav");
  nav.className = "modos";
  nav.setAttribute("aria-label", "Secciones de la demo");
  nav.innerHTML = MODOS.filter((m) => m.id !== "pferd" || PF).map((m) => `<button data-modo="${m.id}">${esc(m.label)}</button>`).join("");
  main.before(nav);
  const secciones = {};
  ["pista", "vivo", "como"].forEach((id) => {
    const s = document.createElement("section");
    s.className = "modo";
    s.dataset.modo = id;
    s.hidden = true;
    main.after(s);
    secciones[id] = s;
  });
  const subOriginal = $("#test-name").textContent;
  const quienOriginal = $("#rider-name").textContent;
  const QUIEN = { pista: "Sesión real · 2 móviles · 12-11-2026", vivo: "Modo en vivo", como: "Tecnología y medidas" };
  let modo = "informe";
  const alCambiar = [];
  function irA(id) {
    if (id === "pferd") { irA("informe"); $('.tabs button[data-tab="real"]')?.click(); return; }
    modo = id;
    main.hidden = id !== "informe";
    Object.entries(secciones).forEach(([k, s]) => { s.hidden = k !== id; });
    $$(".modos button").forEach((b) => b.classList.toggle("on", b.dataset.modo === id));
    resaltarInforme();
    const m = MODOS.find((x) => x.id === id);
    $("#test-name").textContent = id === "informe" ? subOriginal : m.sub();
    $("#rider-name").textContent = id === "informe" ? quienOriginal : QUIEN[id] || "";
    $(".hero").style.visibility = id === "informe" ? "" : "hidden";
    $("#synthetic-badge").hidden = !(id === "informe" && R.meta && R.meta.synthetic);
    alCambiar.forEach((fn) => fn(id));
    window.scrollTo({ top: 0 });
  }
  // dentro del informe, la pestaña de PFERD se resalta como su propia sección
  function resaltarInforme() {
    if (modo !== "informe") return;
    const pf = $(".pane.on")?.dataset.pane === "real";
    $$(".modos button").forEach((b) => b.classList.toggle("on", b.dataset.modo === (pf ? "pferd" : "informe")));
  }
  $$(".tabs button").forEach((b) => b.addEventListener("click", () => setTimeout(resaltarInforme, 0)));
  nav.addEventListener("click", (e) => { const b = e.target.closest("[data-modo]"); if (b) irA(b.dataset.modo); });
  // los saltos «ver en 3D» de las otras secciones llevan al informe (app.js hace el salto)
  document.addEventListener("click", (e) => { if (e.target.closest("[data-jump]") && modo !== "informe") irA("informe"); }, true);

  // ------------------------------------------------------------------ Pista real
  function pistaSinDatos() {
    secciones.pista.innerHTML = `<div class="panel modo-panel"><h2>Pista real</h2>
      <p class="secondary">Esta copia no trae la grabación (vídeo de personas reales: solo en la copia local y en
      <code>dist/ROCA.html</code>). Para generarla: <code>python scripts/demo_pista.py</code>.</p></div>`;
  }

  function pista() {
    if (!PI) return pistaSinDatos();
    const M = PI.medidas, n = PI.n, fps = PI.fps, J = PI.nombres.length, NH = PI.nh;
    const cams = PI.camaras;
    const kpi = (v, l) => `<div class="kpi"><div class="v num">${v}</div><div class="l">${l}</div></div>`;
    const lat = PI.live && PI.live.latencias;
    secciones.pista.innerHTML = `
    <div class="panel modo-panel">
      <div class="modo-head"><div><h2>Pista real · 12 de noviembre de 2026</h2>
        <p class="secondary">Dos móviles en la cabecera C de una pista cubierta, a 1,3 m de altura y separados 9,3 m. Sincronizados
        por el audio (64,684 s de desfase, 2,5 ms de error medido) y calibrados con las letras, las paredes y los palos del slalom.
        El esqueleto naranja (caballo) y azul (jinete) <b>no es la detección 2D</b>: es el <b>3D reconstruido, proyectado de vuelta</b>
        sobre cada cámara. Si cae encima del binomio en las dos a la vez, el 3D es correcto.</p></div>
        <span class="badge nowrap">Tramo T = ${fmt(PI.desde_s, 1)}–${fmt(PI.hasta_s, 1)} s</span></div>
      <div class="kpis kpis6">
        ${kpi(`${fmt(M.reproyeccion_px_mediana, 1)} px`, "Error de reproyección (mediana)")}
        ${kpi(`${fmt(M.cobertura_caballo * 100, 0)} %`, "Tiempo con caballo en 3D (≥ 10 puntos)")}
        ${kpi(`${fmt(M.altura_cascos_m, 2)} m`, "Altura de los cascos (mediana; el suelo es 0)")}
        ${kpi(`${fmt(M.altura_cruz_m, 2)} m`, "Altura de la cruz (mediana)")}
        ${kpi(`${fmt(M.velocidad_mediana_ms, 1)} m/s`, "Velocidad del caballo (mediana)")}
        ${kpi(lat ? `${fmt(lat.hz_por_camara[0], 0)} / ${fmt(lat.hz_por_camara[1], 0)} Hz` : "—", "En vivo sobre este tramo (por cámara)")}
      </div>
      <p class="secondary">Cascos a ~0 m y cruz a ~1,5 m son medidas físicas que no se usaron para calibrar: si la calibración o la
        sincronización estuvieran mal, saldrían caballos flotando o hundidos.</p>
      <div class="pv-bar">
        <div class="seg" role="group" aria-label="Encuadre">
          <button data-encuadre="sigue" class="on">Seguir al binomio</button><button data-encuadre="completo">Plano completo</button>
        </div>
        <label class="pv-check"><input type="checkbox" id="ps-esq" checked> Esqueleto 3D reproyectado</label>
        <span class="secondary" id="ps-estado"></span>
      </div>
      <div class="ps-videos">${cams.map((c, i) => `<figure class="ps-cam"><div class="ps-vwrap"><video id="ps-v${i}" muted playsinline preload="auto"></video>
        <canvas id="ps-c${i}"></canvas></div><figcaption>${esc(c.nombre.replace("CAM_", ""))} · ${c.ancho}×${c.alto}</figcaption></figure>`).join("")}</div>
      <div class="transport">
        <button id="ps-play" class="icon-btn" aria-label="Reproducir">▶</button>
        <div class="timeline"><input type="range" id="ps-scrub" min="0" max="${n - 1}" value="0" step="1" aria-label="Frame"></div>
        <span class="time" id="ps-time">0:00</span>
        <select id="ps-vel" aria-label="Velocidad"><option value="0.25">0.25×</option><option value="0.5">0.5×</option><option value="1" selected>1×</option></select>
      </div>
      <div class="ps-3dhead"><h3>El mismo instante en 3D, en la pista de 40 × 20 m</h3>
        <div class="seg" role="group" aria-label="Vista 3D"><button data-v3="sigue" class="on">Seguir</button><button data-v3="camaras">Desde las cámaras</button><button data-v3="cenital">Cenital</button><button data-v3="libre">Libre</button></div></div>
      <div class="pv-stage" id="ps-3d"><div class="pv-legend"><span class="lg"><i style="background:#ff8c00"></i>Caballo</span>
        <span class="lg"><i style="background:#2f9bff"></i>Jinete</span><span class="lg"><i style="background:#8a8a8a"></i>Recorrido (cruz)</span>
        <span class="lg"><i style="background:#d03b3b"></i>Cámaras</span></div><div class="ps-hud" id="ps-hud"></div></div>
      <div class="grid2 section">
        <div><h3>Qué demuestra</h3><ul class="secondary">
          <li>El sistema completo funciona con vídeo real de móviles corrientes: sincronización sin claqueta, calibración sin tablero, detección, triangulación y suavizado.</li>
          <li>Errores de reproyección de ~2 px y alturas físicas correctas.</li>
          <li>El mismo tramo, reproducido como si fuera en directo, va a ${lat ? `${fmt(lat.hz_por_camara[0], 0)} y ${fmt(lat.hz_por_camara[1], 0)} Hz por cámara con ${fmt(lat.imagen_a_estado_p50_s * 1000, 0)} ms de la imagen al 3D` : "tiempo real"} (sección <button class="link" data-ir="vivo">En vivo</button>).</li>
        </ul></div>
        <div><h3>Límites de esta grabación</h3><ul class="secondary">
          <li>Solo dos cámaras, juntas y bajas: cada punto tiene que verse en las dos a la vez, así que el caballo lejano o tapado se pierde (huecos sin esqueleto). Con 4–6 cámaras alrededor y a 2–3 m de altura desaparece.</li>
          <li>Al fondo de la pista la profundidad tiene más error que la posición lateral (a 25 m, 1 px ≈ 0,7 m en el suelo).</li>
          <li>Detectores de prototipo (SuperAnimal guiado por el jinete y RTMW, licencias no comerciales). El modelo propio se entrena con la cadena de ajuste fino (<button class="link" data-ir="como">Cómo funciona</button>).</li>
        </ul></div>
      </div>
    </div>`;

    // ---- datos
    const X = PI.X, P = PI.proy, caja = cams.map((c) => c.caja_sigue);
    const p3 = (f, j) => { const k = (f * J + j) * 3; return X[k] == null ? null : [X[k], X[k + 1], X[k + 2]]; };
    const vids = cams.map((_, i) => $(`#ps-v${i}`)), canv = cams.map((_, i) => $(`#ps-c${i}`));
    let encuadre = "sigue", f = 0;
    function fuentes() {
      const t = vids[0].currentTime || 0;
      vids.forEach((v, i) => { v.src = encuadre === "sigue" ? cams[i].video_sigue : cams[i].video; v.currentTime = t; });
    }
    fuentes();

    // ---- esqueleto sobre el vídeo
    const aristas = PI.aristas_caballo.map((e) => [e, "#ff8c00"]).concat(PI.aristas_jinete.map((e) => [e, "#2f9bff"]));
    function dibujar2d() {
      cams.forEach((c, i) => {
        const cv = canv[i], v = vids[i];
        const w = v.clientWidth, h = v.clientHeight;
        if (!w) return;
        const dpr = window.devicePixelRatio || 1;
        if (cv.width !== Math.round(w * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); }
        const g = cv.getContext("2d");
        g.setTransform(dpr, 0, 0, dpr, 0, 0);
        g.clearRect(0, 0, w, h);
        if (!$("#ps-esq").checked) return;
        let ox = 0, oy = 0, s = w / c.ancho;
        if (encuadre === "sigue") { const b = caja[i]; ox = b[f * 4]; oy = b[f * 4 + 1]; s = w / b[f * 4 + 2]; }
        const uv = (j) => { const k = (f * J + j) * 2, a = P[c.nombre]; return a[k] == null ? null : [(a[k] - ox) * s, (a[k + 1] - oy) * s]; };
        g.lineWidth = encuadre === "sigue" ? 3 : 2; g.lineCap = "round";
        aristas.forEach(([[a, b], col]) => {
          const p = uv(a), q = uv(b);
          if (!p || !q) return;
          g.strokeStyle = col; g.beginPath(); g.moveTo(p[0], p[1]); g.lineTo(q[0], q[1]); g.stroke();
        });
        for (let j = 0; j < J; j++) {
          const p = uv(j); if (!p) continue;
          g.fillStyle = j < NH ? "#ff8c00" : "#2f9bff"; g.beginPath(); g.arc(p[0], p[1], encuadre === "sigue" ? 3 : 2, 0, 7); g.fill();
        }
      });
    }

    // ---- escena 3D de la pista
    const host = $("#ps-3d");
    let tres = null;
    if (window.THREE && window.THREE.OrbitControls) tres = escena3d(host);
    function escena3d(host) {
      const T = window.THREE;
      const L = PI.pista.largo, W = PI.pista.ancho;
      const w3 = (x, y, z) => new T.Vector3(x - L / 2, z, -y);       // pista (x, y, z arriba) -> three
      const renderer = new T.WebGLRenderer({ antialias: true });
      renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
      host.appendChild(renderer.domElement);
      const scene = new T.Scene();
      const camera = new T.PerspectiveCamera(45, 16 / 9, 0.1, 400);
      const controls = new T.OrbitControls(camera, renderer.domElement);
      controls.enableDamping = true; controls.maxPolarAngle = Math.PI * 0.495;
      scene.add(new T.HemisphereLight(0xffffff, 0x888877, 1.0));
      const suelo = new T.Mesh(new T.PlaneGeometry(L + 8, W + 8), new T.MeshLambertMaterial({ color: 0xd9c9a8 }));
      suelo.rotation.x = -Math.PI / 2; suelo.position.y = -0.01; scene.add(suelo);
      const borde = new T.BufferGeometry().setFromPoints([w3(0, -W / 2, 0), w3(L, -W / 2, 0), w3(L, W / 2, 0), w3(0, W / 2, 0), w3(0, -W / 2, 0)]);
      scene.add(new T.Line(borde, new T.LineBasicMaterial({ color: 0xffffff })));
      const valla = new T.LineBasicMaterial({ color: 0x9a8f7a });
      [[0, -W / 2, L, -W / 2], [L, -W / 2, L, W / 2], [L, W / 2, 0, W / 2], [0, W / 2, 0, -W / 2]].forEach(([a, b, c, d]) =>
        scene.add(new T.Line(new T.BufferGeometry().setFromPoints([w3(a, b, 0.6), w3(c, d, 0.6)]), valla)));
      function cartel(txt, color = "#1d1d1b", fondo = "#ffffff", tam = 1.4) {
        const cv = document.createElement("canvas"); cv.width = cv.height = 128;
        const g = cv.getContext("2d"); g.fillStyle = fondo; g.beginPath(); g.arc(64, 64, 60, 0, 7); g.fill();
        g.fillStyle = color; g.font = "bold 76px system-ui, sans-serif"; g.textAlign = "center"; g.textBaseline = "middle"; g.fillText(txt, 64, 68);
        const sp = new T.Sprite(new T.SpriteMaterial({ map: new T.CanvasTexture(cv), depthTest: false }));
        sp.scale.set(tam, tam, 1); return sp;
      }
      Object.entries(PI.pista.letras).forEach(([k, [x, y]]) => {
        const dentro = Math.abs(y) < W / 2 - 0.1 && x > 0.1 && x < L - 0.1;
        const ox = x <= 0.1 ? -1.2 : x >= L - 0.1 ? 1.2 : 0, oy = dentro ? 0 : Math.sign(y) * 1.2;
        const sp = cartel(k, dentro ? "#52514e" : "#1d1d1b", dentro ? "rgba(255,255,255,0.6)" : "#ffffff", dentro ? 0.9 : 1.4);
        sp.position.copy(w3(x + ox, y + oy, dentro ? 0.1 : 1.0)); scene.add(sp);
      });
      // cámaras: pirámide hacia donde miran
      const centros = [], marcas = [];   // marcas: lo que dibuja las cámaras (se oculta al mirar desde ellas)
      cams.forEach((c) => {
        const C = w3(...c.centro), d = new T.Vector3(c.mira[0], c.mira[2], -c.mira[1]).normalize();
        centros.push(C);
        const cono = new T.Mesh(new T.ConeGeometry(0.45, 0.9, 4), new T.MeshLambertMaterial({ color: 0xd03b3b }));
        cono.position.copy(C).addScaledVector(d, 0.45);
        cono.quaternion.setFromUnitVectors(new T.Vector3(0, -1, 0), d); scene.add(cono); marcas.push(cono);
        const poste = new T.BufferGeometry().setFromPoints([C, new T.Vector3(C.x, 0, C.z)]);
        scene.add(new T.Line(poste, new T.LineBasicMaterial({ color: 0xd03b3b })));
        const et = cartel(c.nombre.replace("CAM_", "")[0], "#ffffff", "#d03b3b", 0.8); et.position.copy(C).add(new T.Vector3(0, 0.9, 0)); scene.add(et); marcas.push(et);
      });
      // estela de la cruz (todo el tramo, tenue) y el tramo ya recorrido (marcado)
      const E = PI.estela, puntos = [];
      for (let i = 0; i < n; i++) if (E[2 * i] != null) puntos.push(w3(E[2 * i], E[2 * i + 1], 0.02));
      scene.add(new T.Line(new T.BufferGeometry().setFromPoints(puntos), new T.LineBasicMaterial({ color: 0x8a8a8a, transparent: true, opacity: 0.45 })));
      const hecho = new T.BufferGeometry(); hecho.setAttribute("position", new T.Float32BufferAttribute(new Float32Array(n * 3), 3));
      const lineaHecha = new T.Line(hecho, new T.LineBasicMaterial({ color: 0x52514e })); scene.add(lineaHecha);
      function esqueleto(lista, color, tam) {
        const geo = new T.BufferGeometry(); geo.setAttribute("position", new T.Float32BufferAttribute(new Float32Array(lista.length * 6), 3));
        const lin = new T.LineSegments(geo, new T.LineBasicMaterial({ color }));
        scene.add(lin); return { lista, lin };
      }
      const skH = esqueleto(PI.aristas_caballo, 0xff8c00), skR = esqueleto(PI.aristas_jinete, 0x2f9bff);
      const pg = new T.BufferGeometry(); pg.setAttribute("position", new T.Float32BufferAttribute(new Float32Array(J * 3), 3));
      const nubes = new T.Points(pg, new T.PointsMaterial({ color: 0x333333, size: 0.12 })); scene.add(nubes);
      // centro del caballo en cada frame (huecos: el último conocido, y al principio el primero): la vista «Seguir»
      // siempre tiene a dónde mirar, también antes del primer frame con 3D
      const centro = new Array(n).fill(null);
      for (let i = 0; i < n; i++) {
        const c = new T.Vector3(); let k = 0;
        for (let j = 0; j < NH; j++) { const p = p3(i, j); if (p) { c.add(w3(...p)); k++; } }
        if (k >= 6) centro[i] = c.multiplyScalar(1 / k);
      }
      const primero = centro.find((c) => c) || new T.Vector3(0, 0.8, 0);
      for (let i = 0, ult = primero; i < n; i++) { if (centro[i]) ult = centro[i]; else centro[i] = ult; }
      const ultimo = primero.clone();
      function poner(f) {
        [skH, skR].forEach((sk) => {
          const pa = sk.lin.geometry.attributes.position;
          sk.lista.forEach(([a, b], i) => {
            const p = p3(f, a), q = p3(f, b);
            if (p && q) { const u = w3(...p), v = w3(...q); pa.setXYZ(2 * i, u.x, u.y, u.z); pa.setXYZ(2 * i + 1, v.x, v.y, v.z); }
            else { pa.setXYZ(2 * i, 0, -99, 0); pa.setXYZ(2 * i + 1, 0, -99, 0); }
          });
          pa.needsUpdate = true; sk.lin.geometry.computeBoundingSphere();
        });
        const pp = pg.attributes.position; const c = new T.Vector3(); let k = 0;
        for (let j = 0; j < J; j++) { const p = p3(f, j); if (p) { const u = w3(...p); pp.setXYZ(j, u.x, u.y, u.z); if (j < NH) { c.add(u); k++; } } else pp.setXYZ(j, 0, -99, 0); }
        pp.needsUpdate = true; pg.computeBoundingSphere();
        let m = 0; const ha = hecho.attributes.position;
        for (let i = 0; i <= f; i++) if (E[2 * i] != null) { const u = w3(E[2 * i], E[2 * i + 1], 0.03); ha.setXYZ(m++, u.x, u.y, u.z); }
        hecho.setDrawRange(0, m); ha.needsUpdate = true;
        ultimo.copy(centro[f]);
        return k > 0;
      }
      let vista = "sigue";
      function colocar(salto) {
        const destino = ultimo.clone();
        if (vista === "sigue") {
          const d = destino.clone().sub(controls.target);
          controls.target.add(d); camera.position.add(d);
          if (salto) { camera.position.copy(destino).add(new T.Vector3(-7, 5, 9)); controls.target.copy(destino); }
        }
      }
      function ponerVista(v) {
        vista = v;
        marcas.forEach((m) => { m.visible = v !== "camaras"; });
        const mc = centros.reduce((a, b) => a.clone().add(b)).multiplyScalar(1 / centros.length);
        if (v === "camaras") { camera.position.copy(mc).add(new T.Vector3(3.5, 2.2, 0)); controls.target.copy(ultimo); }
        else if (v === "cenital") { camera.position.set(0, 46, 0.01); controls.target.set(0, 0, 0); }
        else if (v === "libre") { camera.position.set(-8, 24, 30); controls.target.set(0, 0.8, 0); }
        else colocar(true);
      }
      let ancho = 0;
      function tam() {
        const w = host.clientWidth || 800, h = Math.round(Math.min(520, w * 0.5));
        ancho = w; renderer.setSize(w, h, false);
        renderer.domElement.style.width = "100%"; renderer.domElement.style.height = `${h}px`;
        camera.aspect = w / h; camera.updateProjectionMatrix();
      }
      function fondo() { scene.background = new T.Color(css("--stage-bg") || "#e9e7e1"); }
      fondo(); window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", fondo);
      return {
        poner, ponerVista, colocar, render() {
          if (host.clientWidth && host.clientWidth !== ancho) tam();
          if (vista === "camaras") controls.target.lerp(ultimo, 0.15);
          controls.update(); renderer.render(scene, camera);
        },
        get vista() { return vista; },
      };
    }

    // ---- reloj: el vídeo de la primera cámara manda; la otra se corrige si se aleja más de 1,5 frames
    const play = $("#ps-play"), scrub = $("#ps-scrub");
    let jugando = false, primera = true;
    function frameDe(t) { return Math.min(n - 1, Math.max(0, Math.floor(t * fps + 0.25))); }
    function actualizar() {
      const t = vids[0].currentTime || 0;
      f = frameDe(t);
      for (let i = 1; i < vids.length; i++) if (Math.abs(vids[i].currentTime - t) > 1.5 / fps) vids[i].currentTime = t;
      scrub.value = f;
      $("#ps-time").textContent = `${fmtT(t)} · T ${fmt(PI.desde_s + t, 1)} s`;
      dibujar2d();
      if (tres) {
        const hay = tres.poner(f);
        tres.colocar(primera); primera = false;
        const okh = (() => { let k = 0; for (let j = 0; j < NH; j++) if (p3(f, j)) k++; return k; })();
        const okr = (() => { let k = 0; for (let j = NH; j < J; j++) if (p3(f, j)) k++; return k; })();
        $("#ps-hud").innerHTML = `<div class="hud-row"><span class="k">Puntos en 3D</span><span>caballo ${okh}/${NH} · jinete ${okr}/${J - NH}</span></div>`
          + (hay ? "" : `<div class="hud-row"><span class="k">Sin 3D</span><span>no lo ven bien las dos cámaras a la vez</span></div>`);
      }
      $("#ps-estado").textContent = "";
    }
    function alternar() {
      jugando = !jugando;
      play.textContent = jugando ? "❚❚" : "▶"; play.setAttribute("aria-label", jugando ? "Pausa" : "Reproducir");
      vids.forEach((v) => (jugando ? v.play().catch(() => {}) : v.pause()));
    }
    play.addEventListener("click", alternar);
    vids[0].addEventListener("ended", () => { if (jugando) alternar(); });
    scrub.addEventListener("input", () => { const t = (+scrub.value + 0.5) / fps; vids.forEach((v) => (v.currentTime = t)); });
    $("#ps-vel").addEventListener("change", (e) => vids.forEach((v) => (v.playbackRate = +e.target.value)));
    vids.forEach((v) => v.addEventListener("seeked", actualizar));
    vids[0].addEventListener("loadeddata", actualizar);
    $("#ps-esq").addEventListener("change", dibujar2d);
    $$("[data-encuadre]").forEach((b) => b.addEventListener("click", () => {
      encuadre = b.dataset.encuadre;
      $$("[data-encuadre]").forEach((x) => x.classList.toggle("on", x === b));
      const seguir = jugando; if (jugando) alternar();
      fuentes(); if (seguir) vids[0].addEventListener("loadeddata", () => alternar(), { once: true });
    }));
    $$("[data-v3]").forEach((b) => b.addEventListener("click", () => {
      $$("[data-v3]").forEach((x) => x.classList.toggle("on", x === b)); if (tres) tres.ponerVista(b.dataset.v3);
    }));
    window.addEventListener("resize", dibujar2d);
    function bucle() {
      requestAnimationFrame(bucle);
      if (modo !== "pista") return;
      if (jugando || f !== frameDe(vids[0].currentTime || 0)) actualizar();
      if (tres) tres.render();
    }
    requestAnimationFrame(bucle);
    alCambiar.push((id) => { if (id !== "pista" && jugando) alternar(); if (id === "pista") setTimeout(actualizar, 50); });
  }

  // ------------------------------------------------------------------ En vivo
  function vivo() {
    const lat = PI && PI.live && PI.live.latencias;
    const cues = (R.cues || []).slice().sort((a, b) => a.t - b.t);
    const res = (R.meta && R.meta.avisos_en_vivo) || null;
    const TIPO = { aviso: ["Corrección", "c-corr"], anticipado: ["Anticipo de la reprise", "c-ant"], refuerzo: ["«Bien»: corregido", "c-ref"] };
    const CAT = { seguridad: "Seguridad", aire: "Aire", figura: "Figura", jinete: "Jinete", caballo: "Caballo" };
    const hayVoz = "speechSynthesis" in window;
    const etapa = (titulo, valor, nota) => `<div class="etapa"><div class="et-t">${titulo}</div><div class="et-v num">${valor}</div><div class="et-n">${nota}</div></div>`;
    secciones.vivo.innerHTML = `
    <div class="panel modo-panel">
      <h2>En vivo: el jinete oye la corrección mientras monta</h2>
      <p class="secondary">Mientras se graba, ROCA detecta en cada cámara, triangula, mide en ventanas de 2 s y decide <b>una</b>
        corrección corta (≤ 6 palabras) por el auricular del jinete. Para amateurs adultos: pocas y buenas, separadas al menos 4 s,
        solo cuando el dato es fiable y el error persiste, con el «Bien» cuando lo corrige. Al terminar, los avisos quedan en la línea
        de tiempo del informe 3D.</p>
      <h3>Con el vídeo real del 12-11 (reproducido como si fuera en directo)</h3>
      ${lat ? `<div class="etapas">
        ${etapa("Cámaras", `${fmt(lat.hz_por_camara[0], 1)} / ${fmt(lat.hz_por_camara[1], 1)} Hz`, "imágenes procesadas por segundo y cámara (meta ≥ 8)")}
        ${etapa("Detección 2D", `${fmt(lat.inferencia_ms_p50[0], 0)} / ${fmt(lat.inferencia_ms_p50[1], 0)} ms`, "jinete y caballo por imagen (mediana)")}
        ${etapa("Fusión 3D", `${fmt(lat.fusion_ms_p50, 1)} ms`, "triangulación + Kalman causal")}
        ${etapa("Avisos", `${fmt(lat.coach_ms_p50, 1)} ms`, "métricas y decisión")}
        ${etapa("Imagen → 3D", `${fmt(lat.imagen_a_estado_p50_s * 1000, 0)} ms`, `p95 ${fmt(lat.imagen_a_estado_p95_s * 1000, 0)} ms`)}
      </div>
      <p class="secondary">${fmt(lat.duracion_s, 0)} s de la sesión (T = ${fmt(PI.desde_s, 1)}–${fmt(PI.hasta_s, 1)} s), ${lat.n_estados} estados 3D
        (${lat.instantes.completos} con las dos cámaras), <b>${lat.n_avisos} avisos</b>. Es lo que debe pasar: en este tramo el jinete
        va bien sentado y, cuando el binomio se aleja o lo ve una sola cámara, ROCA calla en vez de adivinar. En la sesión entera
        (7 min) da 0,29 avisos/min. Un aviso falso le quita la confianza al jinete; uno que falta, no.
        <br>Medido con <code>roca live sesiones/pista_2026-11-12/session.json --replay --desde ${PI.desde_s} --durante ${Math.round(lat.duracion_s)} --voz none</code>.</p>`
      : `<p class="secondary">Sin la medida en vivo de la grabación real en esta copia (<code>scripts/run_live.py --replay</code> y <code>scripts/demo_pista.py</code>).</p>`}
      <h3>Con errores conocidos: los avisos que habría oído el jinete</h3>
      <p class="secondary">El recorrido de demostración (${esc(R.meta?.categoria_nombre || "")}, con errores puestos a propósito) pasado
        por el <b>mismo código del modo en vivo</b> (detecciones 2D de 6 cámaras → fusión causal → avisos), sin mirar al futuro:
        ${res ? `<b>${res.avisos} avisos en ${fmt(res.min, 1)} min</b>; fusión ${fmt(res.fusion_ms_p50, 1)} ms y decisión ${fmt(res.coach_ms_p50, 1)} ms por instante.` : ""}
        Los «Prepara…» anticipan el siguiente ejercicio de la hoja, como haría el profesor desde la pista.</p>
      ${hayVoz ? `<p><button class="btn" id="vv-todos">▶ Escuchar todos en orden</button> <span class="secondary">voz del navegador; en la pista, la del móvil o el Mac</span></p>` : ""}
      <div class="scroll-x"><table class="vv-tabla"><thead><tr><th>Momento</th><th>Aviso</th><th>Tipo</th><th>Área</th><th></th></tr></thead><tbody>
      ${cues.map((c, i) => `<tr><td class="num">${fmtT(c.t)}</td><td><b>«${esc(c.text)}»</b></td>
        <td><span class="etq ${TIPO[c.tipo]?.[1] || ""}">${esc(TIPO[c.tipo]?.[0] || c.tipo)}</span></td><td>${esc(CAT[c.category] || c.category || "")}</td>
        <td class="n">${hayVoz ? `<button class="link" data-oir="${i}">oír</button> · ` : ""}<button class="link" data-jump="${Math.max(0, c.t - 3)}">ver en 3D</button></td></tr>`).join("")}
      </tbody></table></div>
      <div class="grid2 section">
        <div><h3>Cómo llega al jinete</h3><ul class="secondary">
          <li><b>Auricular con el móvil:</b> el jinete abre una página en su móvil (misma wifi) y oye cada aviso.</li>
          <li><b>Altavoz del Mac</b> en la pista, para el profesor.</li>
          <li>Modos: <b>libre</b> (entreno), <b>reprise</b> (sigue la hoja de la categoría y anticipa) y <b>foco</b> (una o dos áreas).</li>
        </ul></div>
        <div><h3>Cómo se lanza</h3><pre class="cmd">roca live config_pista.json --camaras 0 1 --voz mac+web \\
  --categoria senior_iniciados --modo reprise</pre>
          <p class="secondary">Al terminar se calcula el 3D completo y los avisos aparecen en la línea de tiempo del informe.</p></div>
      </div>
    </div>`;
    if (hayVoz) {
      const decir = (txt) => {
        const u = new SpeechSynthesisUtterance(txt); u.lang = "es-ES";
        const v = speechSynthesis.getVoices().find((x) => x.lang && x.lang.toLowerCase().startsWith("es")); if (v) u.voice = v;
        speechSynthesis.speak(u);
      };
      secciones.vivo.addEventListener("click", (e) => {
        const b = e.target.closest("[data-oir]"); if (!b) return;
        speechSynthesis.cancel(); decir(cues[+b.dataset.oir].text);
      });
      $("#vv-todos")?.addEventListener("click", () => { speechSynthesis.cancel(); cues.forEach((c) => decir(c.text)); });
      alCambiar.push((id) => { if (id !== "vivo") speechSynthesis.cancel(); });
    }
  }

  // ------------------------------------------------------------------ Cómo funciona
  function como() {
    const V = R.validation || {};
    const lat = PI && PI.live && PI.live.latencias;
    const best = PF && PF.runs ? PF.runs.filter((r) => r.kind === "referencia")[0] : null;
    const paso = (n, t, txt, dato, cmd) => `<div class="paso"><div class="p-n">${n}</div><div><h3>${t}</h3><p class="secondary">${txt}</p>
      ${dato ? `<div class="p-d">${dato}</div>` : ""}${cmd ? `<code class="p-c">${esc(cmd)}</code>` : ""}</div></div>`;
    secciones.como.innerHTML = `
    <div class="panel modo-panel">
      <h2>Cómo funciona, con lo medido en cada paso</h2>
      <p class="secondary">Cada cifra sale de una ejecución reproducible (la orden va debajo). Lo que todavía no se cumple se dice tal cual.</p>
      <div class="pasos">
        ${paso(1, "Grabar", "Móviles o cámaras alrededor de la pista. Sin claqueta: los vídeos se sincronizan por el audio.",
          "Sesión del 12-11: 2 móviles, 1080p a 30 fps, desfase de 64,684 s recuperado con 2,5 ms de error medido.", "roca revisar-campo grabacion/toma1")}
        ${paso(2, "Calibrar", "La posición de cada cámara sale de lo que ya hay en la pista: letras, paredes, palos.",
          "Letras reproyectadas a 0,2–4,8 px; cascos a ~0 m y cruz a ~1,5 m sin haberlos usado para calibrar.", "")}
        ${paso(3, "Detectar en 2D", "Jinete (RTMW, 133 puntos de cuerpo completo) y caballo (26 puntos anatómicos con menudillos y cascos).",
          lat ? `En vivo: ${fmt(lat.inferencia_ms_p50[0], 0)}–${fmt(lat.inferencia_ms_p50[1], 0)} ms por imagen en un Mac sin GPU dedicada.` : "", "")}
        ${paso(4, "Triangular en 3D", "RANSAC entre cámaras, corrección epipolar y suavizado; en vivo, Kalman causal.",
          `Sintético con 6 cámaras: error 3D de ${fmt(V.mpjpe_cm, 1)} cm. Pista real: reproyección de ${PI ? fmt(PI.medidas.reproyeccion_px_mediana, 1) : "—"} px.${best ? ` PFERD con 2D exacto: ${fmt(best.mpjpe_cm, 2)} cm (solo calibración y triangulación).` : ""}`, "roca video sesion/session.json")}
        ${paso(5, "Medir y puntuar", "Aires, pisadas, transiciones, figuras, nuca, posición del jinete; nota por ejercicio con la hoja de la categoría (RFHE 2026, Anexo II de seniors) y las penalizaciones del Art. 19.",
          R.score ? `Demo: ${fmt(R.score.percent, 2)} % (${fmt(R.score.total, 1)} de ${R.score.max}); cada nota lleva su regla y su artículo.` : "", "roca demo")}
        ${paso(6, "Avisar en vivo", "Una corrección corta cuando el error es fiable y persiste; el «Bien» al corregir.",
          lat ? `Imagen → 3D: ${fmt(lat.imagen_a_estado_p50_s * 1000, 0)} ms (p95 ${fmt(lat.imagen_a_estado_p95_s * 1000, 0)} ms) con vídeo real; sesión real: 0,29 avisos/min, sin falsos.` : "", "roca live … --voz mac+web")}
        ${paso(7, "Informe para el jinete", "Visor 3D, hoja con notas, mejoras ordenadas por puntos recuperables, comparación con el juez. Un único archivo HTML que funciona sin internet.", "", "roca html-unico")}
      </div>
      <h3>Modelo propio del caballo: la cadena de ajuste fino, lista para entrenar</h3>
      <p class="secondary">El detector de la demo es de prototipo (licencia no comercial). El modelo propio se entrena en un PC con GPU con
        una sola orden y vuelve al Mac como un paquete verificado. Todo está construido y probado; falta la ejecución en el PC.</p>
      <div class="cadena">
        ${["Receta versionada", "Revisión de etiquetas", "División sin fugas<br><small>caballos enteros a prueba</small>", "Entrenar (PC con GPU)",
          "ONNX comprobado<br><small>0,0 px frente a PyTorch</small>", "Evaluación en caballo no visto<br><small>frente a SuperAnimal</small>",
          "Paquete con huellas<br><small>y licencia</small>", "Instalar en el Mac<br><small>CoreML = CPU: 0,000 px</small>"]
          .map((t, i) => `<div class="eslabon ${i === 3 ? "pend" : ""}">${t}</div>`).join('<div class="flecha">→</div>')}
      </div>
      <div class="kpis">
        <div class="kpi"><div class="v num">0,83 px</div><div class="l">Vía ONNX en vivo frente a PyTorch (vídeo real, 1049 puntos)</div></div>
        <div class="kpi"><div class="v num">21 ms</div><div class="l">por imagen con ONNX (34 ms con PyTorch)</div></div>
        <div class="kpi"><div class="v num">8 ms</div><div class="l">HRNet-w32 en CoreML (124 Hz)</div></div>
        <div class="kpi"><div class="v num">263</div><div class="l">pruebas automáticas en verde</div></div>
      </div>
      <pre class="cmd">python training/entrenar_caballo.py todo --receta training/recetas/r0_pferd.yaml --salida entrenos/r0_pferd --dispositivo cuda
roca modelo-instalar roca_modelo_r0_pferd_&lt;fecha&gt;.zip --activar</pre>
      <p class="secondary">Cada modelo lleva su linaje de licencias: lo que parte de SuperAnimal o de PFERD queda como «solo prototipo»
        y el modo en vivo avisa; el camino al producto es la receta comercial (RTMPose desde ImageNet con datos propios).</p>
    </div>`;
  }

  pista(); vivo(); como();
  document.addEventListener("click", (e) => { const b = e.target.closest("[data-ir]"); if (b) irA(b.dataset.ir); });
  const inicial = (location.hash || "").replace("#", "");
  irA(MODOS.some((m) => m.id === inicial) ? inicial : "informe");
})();
