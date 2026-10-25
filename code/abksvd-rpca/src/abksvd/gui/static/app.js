// ABKSVD operator console. No framework, no build: state in, DOM and canvas out.

const $ = (id) => document.getElementById(id);
const token = new URLSearchParams(location.search).get("token");
const withToken = (path) => (token ? `${path}${path.includes("?") ? "&" : "?"}token=${encodeURIComponent(token)}` : path);
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const fmt = (v, d = 1) => (v === null || v === undefined || Number.isNaN(v) ? "—" : Number(v).toFixed(d));

const STAGES = [
  ["condition", "Condition", "--stage-condition"],
  ["separate", "Separate", "--stage-separate"],
  ["detect", "Detect", "--stage-detect"],
  ["ai", "Vision model", "--stage-ai"],
  ["track", "Track", "--stage-track"],
];
const LAYER_NOTES = {
  scene: "Sensor view with overlays",
  background: "Learned low-rank background",
  evidence: "Residual z-score, per-pixel noise scale",
  foreground: "Pixels above the false-alarm threshold",
};

const store = {
  get(key, fallback) { try { const v = localStorage.getItem(`abksvd.${key}`); return v === null ? fallback : JSON.parse(v); } catch { return fallback; } },
  set(key, value) { try { localStorage.setItem(`abksvd.${key}`, JSON.stringify(value)); } catch { /* private mode */ } },
};

const ui = {
  info: null,
  state: null,
  layer: store.get("layer", "scene"),
  overlays: store.get("overlays", { tracks: true, detections: true, rois: true, trails: true }),
  trails: new Map(),
  history: { ms: [], temp: [] },
  lastFrame: -1,
  image: null,
  loading: false,
  pending: false,
};

// ------------------------------------------------------------------ network

async function api(path, body) {
  const res = await fetch(withToken(path), body === undefined ? {} : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.message || data.error || `HTTP ${res.status}`);
  return data;
}

async function command(cmd, quiet = false) {
  try {
    const r = await api("/api/control", cmd);
    if (!quiet) toast(r.message || "done");
    return true;
  } catch (err) {
    toast(err.message, true);
    return false;
  }
}

function connect() {
  const es = new EventSource(withToken("/api/stream"));
  es.onmessage = (ev) => onState(JSON.parse(ev.data));
  es.onerror = () => {
    setRunState("Reconnecting", "error");
    es.close();
    setTimeout(connect, 1500);
  };
}

// --------------------------------------------------------------------- state

function onState(s) {
  ui.state = s;
  const r = s.result;
  renderHeader(s);
  if (!r) return;
  if (s.frame_size) {
    const ar = `${s.frame_size[0]} / ${s.frame_size[1]}`;
    if ($("stage").style.aspectRatio !== ar) $("stage").style.aspectRatio = ar;
  }
  if (r.frame !== ui.lastFrame) {
    ui.lastFrame = r.frame;
    pushHistory(s);
    updateTrails(r);
    requestFrame();
  }
  renderPipeline(s);
  renderGovernor(s);
  renderScene(r);
  renderAI(s);
  renderTracks(r);
  renderEvents(s.events);
}

function pushHistory(s) {
  const total = Object.values(s.result.timings_ms).reduce((a, b) => a + b, 0);
  ui.history.ms.push(total);
  if (s.telemetry.temp_c !== null) ui.history.temp.push(s.telemetry.temp_c);
  for (const k of ["ms", "temp"]) if (ui.history[k].length > 240) ui.history[k].shift();
}

function updateTrails(r) {
  const seen = new Set();
  for (const t of r.tracks) {
    seen.add(t.id);
    const [x0, y0, x1, y1] = t.bbox;
    const pts = ui.trails.get(t.id) || [];
    pts.push([(x0 + x1) / 2, (y0 + y1) / 2]);
    if (pts.length > 24) pts.shift();
    ui.trails.set(t.id, pts);
  }
  for (const id of ui.trails.keys()) if (!seen.has(id)) ui.trails.delete(id);
}

// -------------------------------------------------------------------- header

function setRunState(text, cls) {
  const el = $("run-state");
  el.className = `pill ${cls}`;
  el.querySelector("b").textContent = text;
}

function renderHeader(s) {
  const st = s.stats;
  if (st.error) setRunState("Error", "error");
  else if (st.finished) setRunState("Ended", "ended");
  else if (st.paused) setRunState("Paused", "paused");
  else setRunState("Live", "live");
  $("pause-glyph").setAttribute("d", st.paused ? "M7 5l12 7-12 7z" : "M8 5v14M16 5v14");
  $("m-fps").textContent = fmt(st.fps, 1);
  const total = s.result ? Object.values(s.result.timings_ms).reduce((a, b) => a + b, 0) : null;
  $("m-ms").textContent = fmt(total, 2);
  const lvl = $("m-level");
  lvl.textContent = `L${s.governor.level} ${s.governor.name}${s.governor.pinned !== null ? " · held" : ""}`;
  lvl.className = `pill level l${s.governor.level}`;
  $("m-temp").textContent = fmt(s.telemetry.temp_c, 0);
  $("m-temp-wrap").hidden = s.telemetry.temp_c === null;
}

// ------------------------------------------------------------------- frames

function requestFrame() {
  if (ui.loading) { ui.pending = true; return; }
  ui.loading = true;
  const img = new Image();
  img.onload = () => {
    ui.image = img;
    ui.loading = false;
    draw();
    if (ui.pending) { ui.pending = false; requestFrame(); }
  };
  img.onerror = () => { ui.loading = false; };
  img.src = withToken(`/api/frame/${ui.layer}.png?v=${ui.lastFrame}`);
}

const LUTS = {};
function lut(name) {
  if (LUTS[name]) return LUTS[name];
  const stops = name === "evidence"
    ? [[0, [4, 6, 14]], [0.25, [50, 18, 92]], [0.5, [168, 44, 96]], [0.75, [242, 120, 40]], [1, [252, 236, 140]]]
    : [[0, [5, 8, 11]], [1, hexToRgb(css("--accent") || "#2dd4bf")]];
  const table = new Uint8ClampedArray(256 * 3);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let k = 0;
    while (k < stops.length - 2 && t > stops[k + 1][0]) k++;
    const [t0, c0] = stops[k], [t1, c1] = stops[k + 1];
    const u = Math.min(1, Math.max(0, (t - t0) / (t1 - t0)));
    for (let c = 0; c < 3; c++) table[i * 3 + c] = c0[c] + (c1[c] - c0[c]) * u;
  }
  return (LUTS[name] = table);
}

function hexToRgb(hex) {
  const h = hex.replace("#", "");
  return [0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16));
}

function colorize(img, name) {
  const c = document.createElement("canvas");
  c.width = img.naturalWidth; c.height = img.naturalHeight;
  const g = c.getContext("2d");
  g.drawImage(img, 0, 0);
  if (name === "scene" || name === "background") return c;
  const data = g.getImageData(0, 0, c.width, c.height);
  const px = data.data, table = lut(name);
  for (let i = 0; i < px.length; i += 4) {
    const v = px[i] * 3;
    px[i] = table[v]; px[i + 1] = table[v + 1]; px[i + 2] = table[v + 2];
  }
  g.putImageData(data, 0, 0);
  return c;
}

function draw() {
  const canvas = $("canvas"), stage = $("stage");
  const s = ui.state, r = s && s.result;
  if (!ui.image || !r) return;
  const dpr = window.devicePixelRatio || 1;
  const W = stage.clientWidth, H = stage.clientHeight;
  if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
    canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr);
  }
  const g = canvas.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.fillStyle = "#05080b";
  g.fillRect(0, 0, W, H);

  const [fw, fh] = s.frame_size || [ui.image.naturalWidth, ui.image.naturalHeight];
  const scale = Math.min(W / fw, H / fh);
  const ox = (W - fw * scale) / 2, oy = (H - fh * scale) / 2;
  g.imageSmoothingEnabled = ui.layer === "scene";
  g.drawImage(colorize(ui.image, ui.layer), ox, oy, fw * scale, fh * scale);

  const X = (x) => ox + x * scale, Y = (y) => oy + y * scale;
  const rect = (b) => [X(b[0]), Y(b[1]), (b[2] - b[0]) * scale, (b[3] - b[1]) * scale];
  g.lineJoin = "round";

  if (ui.overlays.rois) {
    g.setLineDash([3, 4]); g.lineWidth = 1.2; g.strokeStyle = css("--model");
    for (const b of r.rois) g.strokeRect(...rect(b));
    g.setLineDash([]);
  }
  if (ui.overlays.detections) {
    g.lineWidth = 1;
    for (const d of r.detections) {
      if (d.score < 0.1) continue;
      g.strokeStyle = css(d.source === "motion" ? "--motion" : d.source === "ai" ? "--model" : "--fused");
      g.globalAlpha = 0.45 + 0.55 * d.score;
      g.strokeRect(...rect(pad(d.bbox, 1.5)));
    }
    g.globalAlpha = 1;
  }
  if (ui.overlays.trails) {
    g.lineWidth = 1.6;
    for (const t of r.tracks) {
      const pts = ui.trails.get(t.id);
      if (!pts || pts.length < 2 || t.state === "tentative") continue;
      for (let i = 1; i < pts.length; i++) {
        g.strokeStyle = withAlpha(css("--accent"), (i / pts.length) ** 2 * 0.75);
        g.beginPath(); g.moveTo(X(pts[i - 1][0]), Y(pts[i - 1][1])); g.lineTo(X(pts[i][0]), Y(pts[i][1])); g.stroke();
      }
    }
  }
  if (ui.overlays.tracks) {
    g.font = `600 11px ${css("--sans")}`;
    for (const t of r.tracks) {
      if (t.state === "tentative") continue;
      const coasting = t.state === "coasting";
      const color = coasting ? css("--coast") : css("--accent");
      const [x, y, w, h] = rect(pad(t.bbox, 3));
      g.lineWidth = 2; g.strokeStyle = color; g.setLineDash(coasting ? [5, 4] : []);
      corners(g, x, y, w, h, Math.min(10, w / 3, h / 3));
      g.setLineDash([]);
      // On a small view, the id alone: full labels would cover the targets they name.
      const compact = fw * scale < 480;
      const label = `#${t.id}${t.label && !compact ? " " + t.label : ""}${t.verified === true ? " ✓" : ""}`;
      const tw = g.measureText(label).width + 10;
      const ty = y - 18 < 2 ? y + h + 2 : y - 18;
      g.fillStyle = withAlpha(color, 0.92);
      roundRect(g, x, ty, tw, 16, 4); g.fill();
      g.fillStyle = css("--accent-ink") || "#062a26";
      g.fillText(label, x + 5, ty + 12);
    }
  }
  $("corner").textContent = `frame ${r.frame} · ${fw}×${fh} · grid ${r.scene.grid[1]}×${r.scene.grid[0]}`;
  const banner = $("banner");
  if (r.scene.phase === "bootstrap") { banner.hidden = false; banner.textContent = "Learning the background…"; }
  else if (s.stats.paused) { banner.hidden = false; banner.textContent = "Paused"; }
  else banner.hidden = true;
}

const pad = (b, p) => [b[0] - p, b[1] - p, b[2] + p, b[3] + p];

function withAlpha(color, a) {
  if (color.startsWith("#")) { const [r, g, b] = hexToRgb(color); return `rgba(${r},${g},${b},${a})`; }
  return color;
}

function roundRect(g, x, y, w, h, r) {
  g.beginPath();
  g.moveTo(x + r, y); g.arcTo(x + w, y, x + w, y + h, r); g.arcTo(x + w, y + h, x, y + h, r);
  g.arcTo(x, y + h, x, y, r); g.arcTo(x, y, x + w, y, r); g.closePath();
}

function corners(g, x, y, w, h, k) {
  g.beginPath();
  for (const [cx, cy, dx, dy] of [[x, y, 1, 1], [x + w, y, -1, 1], [x, y + h, 1, -1], [x + w, y + h, -1, -1]]) {
    g.moveTo(cx + dx * k, cy); g.lineTo(cx, cy); g.lineTo(cx, cy + dy * k);
  }
  g.stroke();
  g.globalAlpha = 0.35; g.strokeRect(x, y, w, h); g.globalAlpha = 1;
}

// ----------------------------------------------------------------- side cards

function renderPipeline(s) {
  const t = s.result.timings_ms;
  const total = STAGES.reduce((a, [k]) => a + (t[k] || 0), 0);
  const period = s.governor.period_ms;
  const span = Math.max(total, period || 0) || 1;
  const bar = $("stage-bar");
  bar.innerHTML = STAGES.map(([k, , v]) => `<i style="width:${(100 * (t[k] || 0)) / span}%;background:${css(v)}"></i>`).join("")
    + (period ? `<b class="budget" style="left:${(100 * period) / span}%" title="Frame period"></b>` : "");
  $("stage-list").innerHTML = STAGES.map(([k, label, v]) =>
    `<li><i class="dot" style="background:${css(v)}"></i><span>${label}</span><b class="num">${fmt(t[k] || 0, 2)} ms</b></li>`).join("");
  $("budget-note").textContent = period ? `${fmt(total, 1)} of ${fmt(period, 1)} ms` : `${fmt(total, 2)} ms`;
  spark($("spark-ms"), ui.history.ms, css("--stage-separate"), period);
}

function renderGovernor(s) {
  const levels = ui.info ? ui.info.levels : [];
  $("ladder").innerHTML = levels.map((lv, i) => {
    const bits = [`grid ×${lv.grid_scale}`, lv.learn_every > 1 ? `learn 1/${lv.learn_every}` : "learn every frame",
      lv.ai_roi ? (lv.ai_keyframe_scale > 0 ? "model looks + sweeps" : "model looks") : "no model",
      lv.frame_stride > 1 ? `every ${lv.frame_stride}nd frame` : null].filter(Boolean).join(" · ");
    return `<li class="${i === s.governor.level ? "on" : ""}"><b>L${i}</b><div><span>${lv.name}</span><small>${bits}</small></div></li>`;
  }).join("");
  const sel = $("level-pin");
  const want = s.governor.pinned === null ? "auto" : String(s.governor.pinned);
  if (document.activeElement !== sel && sel.value !== want) sel.value = want;
  const u = s.telemetry.utilization || 0;
  $("util-bar").style.width = `${Math.min(100, u * 100)}%`;
  $("util-val").textContent = `${fmt(u * 100, 0)}%`;
  const temp = s.telemetry.temp_c;
  const throttle = ui.info && ui.info.device.throttle_c;
  $("temp-val").textContent = temp === null ? "n/a" : `${fmt(temp, 1)} °C`;
  $("temp-bar").style.width = temp === null ? "0" : `${Math.min(100, ((temp - 20) / 80) * 100)}%`;
  if (throttle) $("throttle-mark").style.left = `${((throttle - 20) / 80) * 100}%`;
  spark($("spark-temp"), ui.history.temp, css("--warn"), throttle);
}

function renderScene(r) {
  const sc = r.scene;
  const ph = $("scene-phase");
  ph.textContent = sc.phase; ph.className = `phase ${sc.phase}`;
  $("s-rank").textContent = sc.rank;
  $("s-sep").textContent = sc.separability === null ? "—" : fmt(sc.separability, 3);
  $("s-noise").textContent = sc.noise === null ? "—" : Number(sc.noise).toPrecision(3);
  $("s-fg").textContent = `${fmt(sc.foreground * 100, 2)}%`;
  $("s-grid").textContent = `${sc.grid[1]}×${sc.grid[0]}`;
  $("s-dets").textContent = r.detections.length;
  $("diff-bar").style.width = `${sc.difficulty * 100}%`;
  $("diff-val").textContent = fmt(sc.difficulty, 2);
}

function renderAI(s) {
  const card = $("ai-card"), model = ui.info && ui.info.model;
  const toggle = $("ai-toggle");
  toggle.disabled = !model;
  toggle.checked = !!s.ai_enabled;
  card.classList.toggle("off", !s.ai_enabled);
  if (!model) { $("ai-note").textContent = "Run with --model simulated or an .onnx detector to enable."; return; }
  const ai = s.result.ai;
  $("ai-jobs").textContent = ai.jobs ? `${ai.rois} look${ai.rois === 1 ? "" : "s"}${ai.keyframe ? " + sweep" : ""}` : "none";
  $("ai-spent").textContent = `${fmt(ai.spent_ms, 1)} ms`;
  $("ai-budget").textContent = ai.budget_ms ? `${fmt(ai.budget_ms, 1)} ms` : "unbounded";
  const asyncMode = ui.info.model.mode === "async";
  $("ai-bank-label").textContent = asyncMode ? "In flight" : "Banked";
  $("ai-pending").textContent = asyncMode ? `${ai.pending} job${ai.pending === 1 ? "" : "s"}` : `${fmt(s.tokens_ms, 0)} ms`;
  $("ai-note").textContent = ai.skipped ? `Idle: ${ai.skipped}` : "";
}

function renderTracks(r) {
  const rows = r.tracks.slice().sort((a, b) => a.id - b.id);
  $("track-count").textContent = rows.filter((t) => t.state !== "tentative").length;
  $("track-rows").innerHTML = rows.length ? rows.map((t) => {
    const speed = Math.hypot(t.velocity[0], t.velocity[1]);
    const verdict = t.verified === null ? `<span class="tag">—</span>`
      : t.verified ? `<span class="tag yes">seen</span>` : `<span class="tag no">not seen</span>`;
    return `<tr><td class="num">${t.id}</td><td><span class="state ${t.state}"><i></i>${t.state}</span></td>`
      + `<td>${t.label ? `${escapeHtml(t.label)} <span class="sub">${fmt(t.label_score * 100, 0)}%</span>` : "<span class='sub'>—</span>"}</td>`
      + `<td class="num">${fmt(t.score, 2)}</td><td>${verdict}</td><td class="num">${fmt(speed, 0)}</td><td class="num">${fmt(t.age_s, 1)}s</td></tr>`;
  }).join("") : `<tr class="empty"><td colspan="7">No tracks yet</td></tr>`;
}

function renderEvents(events) {
  $("event-count").textContent = events.length;
  if (!events.length) return;
  $("events").innerHTML = events.slice().reverse().map((e) =>
    `<li class="${e.severity}"><i class="sev"></i><span class="frame">#${e.frame}</span>`
    + `<span class="msg"><span class="kind">${escapeHtml(e.kind.replace(/_/g, " "))}</span>${escapeHtml(e.message)}</span></li>`).join("");
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function spark(canvas, values, color, ref) {
  const dpr = window.devicePixelRatio || 1;
  const W = canvas.clientWidth, H = canvas.clientHeight || Number(canvas.getAttribute("height"));
  canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr);
  const g = canvas.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, W, H);
  if (values.length < 2) return;
  const hi = Math.max(...values, ref || 0) * 1.1 || 1, lo = Math.min(...values, 0);
  const x = (i) => (i / (values.length - 1)) * W, y = (v) => H - 3 - ((v - lo) / (hi - lo)) * (H - 6);
  if (ref) {
    g.strokeStyle = css("--faint"); g.setLineDash([3, 3]); g.lineWidth = 1;
    g.beginPath(); g.moveTo(0, y(ref)); g.lineTo(W, y(ref)); g.stroke(); g.setLineDash([]);
  }
  const grad = g.createLinearGradient(0, 0, 0, H);
  grad.addColorStop(0, withAlpha(color, 0.28)); grad.addColorStop(1, withAlpha(color, 0));
  g.beginPath(); g.moveTo(0, H);
  values.forEach((v, i) => g.lineTo(x(i), y(v)));
  g.lineTo(W, H); g.closePath(); g.fillStyle = grad; g.fill();
  g.beginPath(); values.forEach((v, i) => (i ? g.lineTo(x(i), y(v)) : g.moveTo(x(i), y(v))));
  g.strokeStyle = color; g.lineWidth = 1.5; g.stroke();
}

// ------------------------------------------------------------------ settings

function buildSettings(info) {
  $("source-name").textContent = `${info.source.name} · ${info.source.modality}`;
  const sel = $("level-pin");
  sel.innerHTML = `<option value="auto">Automatic</option>` + info.levels.map((lv, i) => `<option value="${i}">Hold L${i} ${lv.name}</option>`).join("");
  if (info.model) {
    $("ai-name").textContent = info.model.name;
    $("ai-meta").textContent = `${info.model.backend} · ${info.model.mode} · ${info.model.input}px input${info.model.labels ? ` · ${info.model.labels} classes` : ""}`;
  }
  const box = $("scenario-box");
  box.hidden = !info.source.synthetic;
  const current = (info.source.name.split(":")[1] || "");
  $("scenarios").innerHTML = info.scenarios.map((n) => `<button data-scenario="${n}" class="${n === current ? "on" : ""}">${n}</button>`).join("");
  $("controls").innerHTML = info.controls.map((c, i) => {
    const [min, max, val] = c.log ? [Math.log10(c.min), Math.log10(c.max), Math.log10(c.value)] : [c.min, c.max, c.value];
    const step = c.type === "int" ? 1 : c.log ? 0.1 : (max - min) / 200;
    return `<div class="control"><label for="ctl-${i}">${c.label}<output id="out-${i}">${showValue(c, c.value)}</output></label>`
      + `<input type="range" id="ctl-${i}" data-index="${i}" min="${min}" max="${max}" step="${step}" value="${val}"></div>`;
  }).join("");
  $("about").innerHTML = `<p>ABKSVD ${info.version} · device profile <b>${info.device.name}</b>${info.device.verified ? "" : " (not hardware-verified)"}</p>`
    + `<p>${escapeHtml(info.device.description)}</p><p>Thermal readings: ${info.device.thermal}.</p>`;
}

function showValue(c, v) {
  if (c.log) return Number(v).toExponential(1);
  return c.type === "int" ? String(Math.round(v)) : Number(v).toFixed(3).replace(/0+$/, "").replace(/\.$/, "");
}

function wire() {
  for (const b of document.querySelectorAll("#layer-tabs button")) {
    b.setAttribute("aria-selected", String(b.dataset.layer === ui.layer));
    b.onclick = () => setLayer(b.dataset.layer);
  }
  for (const box of document.querySelectorAll("#overlay-toggles input")) {
    box.checked = ui.overlays[box.dataset.overlay] !== false;
    box.onchange = () => { ui.overlays[box.dataset.overlay] = box.checked; store.set("overlays", ui.overlays); draw(); };
  }
  $("layer-note").textContent = LAYER_NOTES[ui.layer];
  $("btn-pause").onclick = () => command({ op: ui.state && ui.state.stats.paused ? "resume" : "pause" });
  $("btn-step").onclick = () => command({ op: "step" }, true);
  $("btn-reset").onclick = $("btn-relearn").onclick = () => command({ op: "reset_background" });
  $("btn-clear").onclick = () => command({ op: "reset_tracks" });
  $("btn-settings").onclick = () => openDrawer(true);
  $("btn-close").onclick = $("scrim").onclick = () => openDrawer(false);
  $("level-pin").onchange = (e) => command({ op: "pin_level", level: e.target.value === "auto" ? null : Number(e.target.value) });
  $("ai-toggle").onchange = (e) => command({ op: "ai", enabled: e.target.checked });
  $("scenarios").onclick = async (e) => {
    const name = e.target.dataset && e.target.dataset.scenario;
    if (!name) return;
    const size = ui.state && ui.state.frame_size;
    const params = { scenario: name, ...(size ? { width: size[0], height: size[1] } : {}) };
    if (await command({ op: "source", kind: "synthetic.camera", params })) {
      ui.trails.clear();
      ui.info = await api("/api/info");
      buildSettings(ui.info);
    }
  };
  let timer = null;
  $("controls").oninput = (e) => {
    const i = Number(e.target.dataset.index);
    if (Number.isNaN(i)) return;
    const c = ui.info.controls[i];
    const v = c.log ? 10 ** Number(e.target.value) : Number(e.target.value);
    $(`out-${i}`).textContent = showValue(c, v);
    clearTimeout(timer);
    timer = setTimeout(() => command({ op: "set", key: c.key, value: c.type === "int" ? Math.round(v) : v }), 180);
  };
  window.addEventListener("keydown", (e) => {
    if (e.target.closest("input, select, textarea")) return;
    if (e.key === " ") { e.preventDefault(); $("btn-pause").click(); }
    else if (e.key === ".") $("btn-step").click();
    else if (e.key === "s") openDrawer(!$("drawer").classList.contains("open"));
    else if (e.key === "Escape") openDrawer(false);
    else if ("1234".includes(e.key)) setLayer(["scene", "background", "evidence", "foreground"][Number(e.key) - 1]);
  });
  new ResizeObserver(() => draw()).observe($("stage"));
}

function setLayer(layer) {
  ui.layer = layer;
  store.set("layer", layer);
  for (const b of document.querySelectorAll("#layer-tabs button")) b.setAttribute("aria-selected", String(b.dataset.layer === layer));
  $("layer-note").textContent = LAYER_NOTES[layer];
  requestFrame();
}

function openDrawer(open) {
  $("drawer").classList.toggle("open", open);
  $("drawer").setAttribute("aria-hidden", String(!open));
  $("scrim").hidden = !open;
}

let toastTimer = null;
function toast(msg, bad = false) {
  const el = $("toast");
  el.textContent = msg;
  el.className = `toast show${bad ? " bad" : ""}`;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { el.className = "toast"; }, 2600);
}

// ---------------------------------------------------------------------- boot

(async function boot() {
  wire();
  try {
    ui.info = await api("/api/info");
    buildSettings(ui.info);
  } catch (err) {
    setRunState(err.message.includes("401") || err.message.includes("token") ? "Token required" : "Offline", "error");
    return;
  }
  connect();
})();
