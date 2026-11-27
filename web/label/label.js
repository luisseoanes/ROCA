/* ROCA — herramienta de etiquetado multivista (servida por scripts/label_tool.py serve). */
(function () {
  "use strict";
  const $ = (s) => document.querySelector(s);
  const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const COL = { auto: "#ff9f1c", manual: "#2ecc71", epi: "#2ad4e8", edge: "rgba(255,255,255,0.45)", cur: "#ffffff" };

  let P = null;          // proyecto
  let fi = 0;            // índice de frame
  let ji = 0;            // índice del punto activo
  let F = null;          // estado del frame actual (frame_view)
  const views = {};      // por cámara: {canvas, ctx, img, scale, ox, oy, w, h}
  let hoverCam = null;

  async function api(path, body) {
    const r = await fetch(path, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {});
    const d = await r.json();
    if (!r.ok) throw new Error(d.error || r.statusText);
    return d;
  }

  function frameId() { return String(P.frames[fi]); }
  function joint() { return P.joints[ji]; }

  // ------------------------------------------------------------------ vistas
  function buildViews() {
    const box = $("#views");
    box.innerHTML = "";
    P.cams.forEach((cam) => {
      const el = document.createElement("div");
      el.className = "view";
      el.dataset.cam = cam;
      el.innerHTML = `<header><b>${esc(cam)}</b><span class="muted" data-info></span></header><canvas></canvas>`;
      box.appendChild(el);
      const canvas = el.querySelector("canvas");
      const [w, h] = P.sizes[cam];
      views[cam] = { el, canvas, ctx: canvas.getContext("2d"), img: null, scale: 1, ox: 0, oy: 0, w, h, fit: true };
      attach(cam);
    });
    let lastW = 0;
    new ResizeObserver(() => {
      if (box.clientWidth === lastW) return;
      lastW = box.clientWidth;
      frameViews(false);
    }).observe(box);
  }

  function layout(cam) {
    const v = views[cam];
    const cw = v.el.clientWidth || 400;
    const ch = Math.round(cw * (v.h / v.w));
    const dpr = window.devicePixelRatio || 1;
    v.canvas.width = Math.round(cw * dpr);
    v.canvas.height = Math.round(ch * dpr);
    v.canvas.style.height = `${ch}px`;
    v.dpr = dpr;
    if (v.fit) { v.scale = (cw * dpr) / v.w; v.ox = 0; v.oy = 0; }
  }

  const toImg = (v, x, y) => [x * v.dpr / v.scale + v.ox, y * v.dpr / v.scale + v.oy];
  const toScr = (v, u, w) => [(u - v.ox) * v.scale, (w - v.oy) * v.scale];

  function attach(cam) {
    const v = views[cam];
    let down = null;
    v.canvas.addEventListener("mouseenter", () => { hoverCam = cam; });
    v.canvas.addEventListener("mousedown", (e) => { if (e.button === 0) down = { x: e.offsetX, y: e.offsetY, ox: v.ox, oy: v.oy, moved: false }; });
    v.canvas.addEventListener("mousemove", (e) => {
      if (!down) return;
      const dx = e.offsetX - down.x, dy = e.offsetY - down.y;
      if (Math.abs(dx) + Math.abs(dy) > 4) down.moved = true;
      if (down.moved) {
        v.fit = false;
        v.ox = down.ox - dx * v.dpr / v.scale;
        v.oy = down.oy - dy * v.dpr / v.scale;
        draw(cam);
      }
    });
    window.addEventListener("mouseup", (e) => {
      if (!down) return;
      const d = down;
      down = null;
      if (!d.moved && e.target === v.canvas) setPoint(cam, toImg(v, e.offsetX, e.offsetY));
    });
    v.canvas.addEventListener("contextmenu", (e) => { e.preventDefault(); setPoint(cam, null); });
    v.canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      const [u, w] = toImg(v, e.offsetX, e.offsetY);
      const k = Math.exp(-e.deltaY * 0.0015);
      const minScale = v.canvas.width / v.w;
      v.scale = Math.min(minScale * 16, Math.max(minScale, v.scale * k));
      v.fit = v.scale === minScale;
      v.ox = u - e.offsetX * v.dpr / v.scale;
      v.oy = w - e.offsetY * v.dpr / v.scale;
      if (v.fit) { v.ox = 0; v.oy = 0; }
      draw(cam);
    }, { passive: false });
  }

  function loadImages() {
    P.cams.forEach((cam) => {
      const img = new Image();
      img.onload = () => { if (views[cam].pending === img) { views[cam].img = img; draw(cam); } };
      views[cam].pending = img;
      img.src = `/img/${encodeURIComponent(cam)}/${frameId()}.jpg`;
    });
  }

  function draw(cam) {
    const v = views[cam];
    const g = v.ctx;
    g.setTransform(1, 0, 0, 1, 0, 0);
    g.fillStyle = "#000";
    g.fillRect(0, 0, v.canvas.width, v.canvas.height);
    if (v.img) {
      g.setTransform(v.scale, 0, 0, v.scale, -v.ox * v.scale, -v.oy * v.scale);
      g.drawImage(v.img, 0, 0, v.w, v.h);
      g.setTransform(1, 0, 0, 1, 0, 0);
    }
    if (!F) return;
    const r = 3.2 * v.dpr;
    const pos = (name) => {
      const j = F.joints[name];
      const p = (j.clicks && j.clicks[cam]) || (j.proj && j.proj[cam]);
      return p ? toScr(v, p[0], p[1]) : null;
    };
    // esqueleto
    g.strokeStyle = COL.edge;
    g.lineWidth = 1.2 * v.dpr;
    P.edges.forEach(([a, b]) => {
      const p = pos(P.joints[a]), q = pos(P.joints[b]);
      if (p && q) { g.beginPath(); g.moveTo(p[0], p[1]); g.lineTo(q[0], q[1]); g.stroke(); }
    });
    // línea epipolar del punto activo
    const cj = F.joints[joint()];
    const epi = cj && cj.epi && cj.epi[cam];
    if (epi && epi.length > 1) {
      g.strokeStyle = COL.epi;
      g.lineWidth = 1.5 * v.dpr;
      g.setLineDash([6 * v.dpr, 4 * v.dpr]);
      g.beginPath();
      epi.forEach(([u, w], i) => { const [x, y] = toScr(v, u, w); i ? g.lineTo(x, y) : g.moveTo(x, y); });
      g.stroke();
      g.setLineDash([]);
    }
    // puntos
    P.joints.forEach((name) => {
      const j = F.joints[name];
      const p = pos(name);
      if (!p || j.status === "absent") return;
      const cur = name === joint();
      g.fillStyle = j.status === "manual" ? COL.manual : COL.auto;
      g.beginPath();
      g.arc(p[0], p[1], cur ? r * 1.6 : r, 0, 2 * Math.PI);
      g.fill();
      if (j.clicks && j.clicks[cam]) {
        g.strokeStyle = "#fff";
        g.lineWidth = 2 * v.dpr;
        g.beginPath();
        g.arc(p[0], p[1], r * 2.6, 0, 2 * Math.PI);
        g.stroke();
      }
      if (cur) {
        g.font = `${12 * v.dpr}px system-ui, sans-serif`;
        g.lineWidth = 3 * v.dpr;
        g.strokeStyle = "#000";
        g.strokeText(name, p[0] + 8 * v.dpr, p[1] - 8 * v.dpr);
        g.fillStyle = COL.cur;
        g.fillText(name, p[0] + 8 * v.dpr, p[1] - 8 * v.dpr);
      }
    });
    const info = v.el.querySelector("[data-info]");
    const nc = cj && cj.clicks ? Object.keys(cj.clicks).length : 0;
    info.textContent = cj && cj.clicks && cj.clicks[cam] ? "clic" : nc && cj.proj && cj.proj[cam] ? "proyectado" : "";
  }

  const drawAll = () => P.cams.forEach(draw);

  // ------------------------------------------------------------------ lista de puntos
  function renderJoints() {
    const list = $("#joint-list");
    const item = (name, i) => {
      const st = F ? F.joints[name].status : "auto";
      const has = F && (Object.values(F.joints[name].proj || {}).some(Boolean) || Object.keys(F.joints[name].clicks || {}).length);
      return `<button class="joint${i === ji ? " on" : ""}" data-i="${i}"><span class="dot ${has || st === "absent" ? st : ""}"></span>${esc(name)}</button>`;
    };
    list.innerHTML = `<h4>Caballo</h4>${P.joints.slice(0, P.n_horse).map((n, i) => item(n, i)).join("")}
      <h4>Jinete</h4>${P.joints.slice(P.n_horse).map((n, i) => item(n, i + P.n_horse)).join("")}`;
    list.querySelectorAll(".joint").forEach((b) => b.addEventListener("click", () => selectJoint(+b.dataset.i)));
    const j = F && F.joints[joint()];
    $("#cur-name").textContent = joint();
    const nc = j ? Object.keys(j.clicks || {}).length : 0;
    $("#cur-info").textContent = !j ? "" : j.status === "absent" ? "Marcado como no visible"
      : nc >= 2 ? `Triangulado con ${nc} clics${j.err_px != null ? ` · ${j.err_px} px entre clics` : ""}`
        : nc === 1 ? "1 clic: corregido sobre ese rayo. Un 2º clic en otra cámara lo fija en 3D."
          : j.status === "auto" ? "Del detector. Si está bien, no hace falta tocarlo." : "";
    $("#absent").textContent = j && j.status === "absent" ? "Volver a visible" : "No visible";
  }

  function selectJoint(i) {
    ji = (i + P.joints.length) % P.joints.length;
    renderJoints();
    drawAll();
    const b = document.querySelector(`.joint[data-i="${ji}"]`);
    if (b) b.scrollIntoView({ block: "nearest" });
  }

  // ------------------------------------------------------------------ acciones
  function apply(d) {
    F = d;
    $("#done").checked = !!d.done;
    if (d.progress) $("#progress").textContent = `${d.progress.done}/${d.progress.total} frames revisados · ${d.progress.manual_points} puntos corregidos`;
    renderJoints();
    drawAll();
  }

  async function setPoint(cam, uv) {
    const before = F.joints[joint()].clicks ? Object.keys(F.joints[joint()].clicks).length : 0;
    try {
      apply(await api("/api/point", { frame: frameId(), joint: joint(), cam, uv }));
      const after = Object.keys(F.joints[joint()].clicks || {}).length;
      if (uv && after >= 2 && before < 2 && $("#auto-adv").checked) selectJoint(ji + 1);
    } catch (e) { alert(e.message); }
  }

  // Encuadra cada vista en los puntos del frame (en pista el caballo ocupa una parte pequeña de la imagen 4K)
  function frameViews(full) {
    P.cams.forEach((cam) => {
      const v = views[cam];
      layout(cam);
      const pts = full || !F ? [] : Object.values(F.joints).map((j) => (j.clicks && j.clicks[cam]) || (j.proj && j.proj[cam])).filter(Boolean);
      const minScale = v.canvas.width / v.w;
      if (pts.length < 3) { v.fit = true; v.scale = minScale; v.ox = 0; v.oy = 0; draw(cam); return; }
      const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
      const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
      const bw = Math.max(80, (x1 - x0) * 1.5), bh = Math.max(80, (y1 - y0) * 1.5);
      v.scale = Math.min(minScale * 16, Math.max(minScale, Math.min(v.canvas.width / bw, v.canvas.height / bh)));
      v.fit = false;
      v.ox = (x0 + x1) / 2 - v.canvas.width / v.scale / 2;
      v.oy = (y0 + y1) / 2 - v.canvas.height / v.scale / 2;
      draw(cam);
    });
  }

  async function loadFrame(i) {
    fi = (i + P.frames.length) % P.frames.length;
    $("#frame-pos").textContent = `Frame ${fi + 1} / ${P.frames.length} (sesión ${frameId()})`;
    P.cams.forEach((c) => { views[c].img = null; });
    loadImages();
    apply(await api(`/api/frame/${frameId()}`));
    frameViews(false);
  }

  function bind() {
    $("#prev").addEventListener("click", () => loadFrame(fi - 1));
    $("#next").addEventListener("click", () => loadFrame(fi + 1));
    $("#done").addEventListener("change", async (e) => apply(await api("/api/done", { frame: frameId(), done: e.target.checked })));
    $("#absent").addEventListener("click", async () => {
      const ab = F.joints[joint()].status !== "absent";
      apply(await api("/api/absent", { frame: frameId(), joint: joint(), absent: ab }));
    });
    document.addEventListener("keydown", async (e) => {
      if (e.target.tagName === "INPUT" && e.target.type !== "checkbox") return;
      if (e.key === "ArrowRight") { e.preventDefault(); loadFrame(fi + 1); }
      else if (e.key === "ArrowLeft") { e.preventDefault(); loadFrame(fi - 1); }
      else if (e.key === "ArrowDown") { e.preventDefault(); selectJoint(ji + 1); }
      else if (e.key === "ArrowUp") { e.preventDefault(); selectJoint(ji - 1); }
      else if (e.key === " ") { e.preventDefault(); $("#done").click(); }
      else if (e.key === "x" || e.key === "X") $("#absent").click();
      else if (e.key === "r" || e.key === "R") frameViews(true);
      else if (e.key === "c" || e.key === "C") frameViews(false);
      else if (e.key === "f" || e.key === "F") {
        const box = $("#views");
        const on = !box.classList.contains("focus");
        P.cams.forEach((c) => views[c].el.classList.toggle("focused", on && c === (hoverCam || P.cams[0])));
        box.classList.toggle("focus", on);
        frameViews(false);
      }
    });
  }

  async function init() {
    P = await api("/api/project");
    document.title = `ROCA · Etiquetado · ${P.session.split(/[\\/]/).slice(-2, -1)[0] || ""}`;
    buildViews();
    bind();
    P.cams.forEach(layout);
    await loadFrame(0);
  }
  init().catch((e) => { document.body.innerHTML = `<p style="padding:20px">Error: ${esc(e.message)}</p>`; });
})();
