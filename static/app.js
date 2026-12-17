/* Data Cleaning & EDA Sandbox - front end.  Plotly renders every chart; Three.js renders the 3-D data cube. */
'use strict';

/* ============================== helpers ============================== */
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const esc = v => String(v ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const fmt = (n, d = 2) => (n === null || n === undefined || Number.isNaN(n)) ? '—' : (Math.abs(n) >= 1e6 || (n !== 0 && Math.abs(n) < 1e-3)) ? Number(n).toExponential(2) : Number(n).toLocaleString(undefined, { maximumFractionDigits: d });
const fmtInt = n => (n === null || n === undefined) ? '—' : Number(n).toLocaleString();
const debounce = (fn, ms = 350) => { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; };
const md = s => esc(s).replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>').replace(/\*(.+?)\*/g, '<em>$1</em>');
function h(html) { const t = document.createElement('template'); t.innerHTML = html.trim(); return t.content.firstElementChild; }

let busyCount = 0;
function busy(on) { busyCount += on ? 1 : -1; $('#busy').classList.toggle('on', busyCount > 0); }
async function api(path, opts = {}) {
  busy(true);
  try {
    const init = { method: opts.method || 'GET', headers: {} };
    if (opts.body instanceof FormData) init.body = opts.body;
    else if (opts.body !== undefined) { init.headers['Content-Type'] = 'application/json'; init.body = JSON.stringify(opts.body); }
    const r = await fetch(path, init);
    const txt = await r.text();
    let j; try { j = JSON.parse(txt); } catch { j = { error: txt.slice(0, 300) }; }
    if (!r.ok) throw new Error(j.error || `Request failed (${r.status})`);
    return j;
  } finally { busy(false); }
}
const GET = p => api(p);
const POST = (p, body = {}) => api(p, { method: 'POST', body });
const qs = o => '?' + Object.entries(o).filter(([, v]) => v !== undefined && v !== null && v !== '').map(([k, v]) => `${encodeURIComponent(k)}=${encodeURIComponent(v)}`).join('&');

function toast(msg, kind = 'info', ms = 4500) {
  const t = h(`<div class="toast ${kind}">${esc(msg)}</div>`);
  $('#toasts').appendChild(t);
  setTimeout(() => t.remove(), ms);
}
const fail = e => { console.error(e); toast(e.message || String(e), 'err', 7000); };

/* ============================== global state ============================== */
const S = { st: { loaded: false }, tab: 'data', sub: 'insights', dirty: new Set(), pins: [], builder: null, pend: {} };
const TABS = ['data', 'clean', 'eda', 'charts', 'export'];
const cols = (...kinds) => (S.st.columns || []).filter(c => !kinds.length || kinds.includes(c.kind)).map(c => c.name);
const kindOf = n => (S.st.columns || []).find(c => c.name === n)?.kind;
const colOpts = (list, blank) => (blank !== undefined ? `<option value="">${esc(blank)}</option>` : '') + list.map(c => `<option value="${esc(c)}">${esc(c)}</option>`).join('');
const nonId = list => { const f = list.filter(c => !/(^|[^a-z])id$|^id([^a-z]|$)|uuid|^s\.?no\.?$/i.test(c.trim())); return f.length ? f : list; };
const keepSel = (sel, v) => { if (v && [...sel.options].some(o => o.value === v)) sel.value = v; };

/* ============================== Plotly wrappers ============================== */
const isDark = () => document.documentElement.dataset.theme === 'dark';
function themed(layout, dark = isDark()) {
  const L = JSON.parse(JSON.stringify(layout || {}));
  delete L.template; delete L.height; // height is set by the container below
  const fg = dark ? '#e2e8f0' : '#0f172a', grid = dark ? 'rgba(148,163,184,.17)' : 'rgba(15,23,42,.10)';
  L.paper_bgcolor = dark ? 'rgba(0,0,0,0)' : '#ffffff'; L.plot_bgcolor = 'rgba(0,0,0,0)';
  L.font = Object.assign({ family: 'Inter, Segoe UI, system-ui, sans-serif', size: 12 }, L.font, { color: fg });
  L.hoverlabel = Object.assign({}, L.hoverlabel, { font: { color: '#fff' }, bgcolor: dark ? '#1e293b' : '#334155' });
  const style = ax => Object.assign(ax || {}, { gridcolor: grid, linecolor: grid, zerolinecolor: grid, tickfont: Object.assign({}, ax?.tickfont, { color: fg }) });
  for (const k of Object.keys(L)) if (/^[xy]axis\d*$/.test(k)) L[k] = style(L[k]);
  if (!L.xaxis) L.xaxis = style({}); if (!L.yaxis) L.yaxis = style({});
  if (L.scene) for (const a of ['xaxis', 'yaxis', 'zaxis']) { L.scene[a] = Object.assign(L.scene[a] || {}, { gridcolor: grid, backgroundcolor: 'rgba(0,0,0,0)', color: fg }); }
  if (L.legend) L.legend.font = { color: fg };
  L.autosize = true;
  return L;
}
const PLOT_CFG = { responsive: true, displaylogo: false, modeBarButtonsToRemove: ['sendDataToCloud', 'toImage'] };

function drawPlot(div, fig, height) {
  const L = themed(fig.layout); L.height = height || fig.layout.height || 420;
  div.style.height = L.height + 'px';
  const cfg = Object.assign({}, PLOT_CFG, { modeBarButtonsToAdd: [{ name: 'Download PNG', icon: Plotly.Icons.camera, click: gd => exportPNG(gd._card) }] });
  return Plotly.react(div, JSON.parse(JSON.stringify(fig.data)), L, cfg);
}
function download(blob, name) { const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = name; document.body.appendChild(a); a.click(); setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 500); }
async function exportPNG(card) {
  try {
    const f = card._fig, w = Math.max(900, card.clientWidth), hh = f.layout.height || 480;
    const tmp = document.createElement('div'); tmp.style.cssText = `position:fixed;left:-99999px;top:0;width:${w}px;height:${hh}px`; document.body.appendChild(tmp);
    const L = themed(f.layout, false); L.width = w; L.height = hh;
    await Plotly.newPlot(tmp, JSON.parse(JSON.stringify(f.data)), L, { staticPlot: true });
    await Plotly.downloadImage(tmp, { format: 'png', width: w, height: hh, scale: 2, filename: (card._title || 'chart').replace(/[^\w\-]+/g, '_') });
    Plotly.purge(tmp); tmp.remove();
  } catch (e) { fail(e); }
}
async function exportHTML(card) {
  try {
    const f = card._fig, L = themed(f.layout, false); L.height = f.layout.height || 480; delete L.autosize;
    const r = await fetch('/api/export/chart_html', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ data: f.data, layout: L }) });
    if (!r.ok) throw new Error('HTML export failed');
    download(await r.blob(), (card._title || 'chart').replace(/[^\w\-]+/g, '_') + '.html');
  } catch (e) { fail(e); }
}
/** Build a chart card (title, PNG/HTML buttons, note, plot) inside `parent`. */
function chartCard(parent, c, extra = '') {
  const card = h(`<div class="chart-card"><div class="chart-head"><h3>${esc(c.title)}</h3>${extra}
    <button class="btn sm" data-a="png" title="Download PNG">⬇ PNG</button><button class="btn sm" data-a="html" title="Download interactive HTML">⬇ HTML</button></div>
    ${c.note ? `<div class="chart-note">ⓘ ${esc(c.note)}</div>` : ''}<div class="plot"></div></div>`);
  card._fig = c.figure; card._title = c.title;
  const div = $('.plot', card); div._card = card;
  $('[data-a=png]', card).onclick = () => exportPNG(card);
  $('[data-a=html]', card).onclick = () => exportHTML(card);
  parent.appendChild(card);
  drawPlot(div, c.figure, c.figure.layout.height);
  return card;
}
function renderInsights(parent, list, title = '💡 Insights') {
  const icon = { info: 'ℹ️', warn: '⚠️', good: '✅', tip: '💡' };
  const box = h(`<div><h2 style="margin-bottom:10px">${title}</h2></div>`);
  (list || []).forEach(i => box.appendChild(h(`<div class="ins ${i.level}"><div class="ic">${icon[i.level] || 'ℹ️'}</div><div><b class="ti">${esc(i.title)}</b><div class="tx">${md(i.text)}</div></div></div>`)));
  if (!list?.length) box.appendChild(h('<div class="muted">No insights for this selection.</div>'));
  parent.appendChild(box); return box;
}
function statGrid(obj, skip = []) {
  const items = Object.entries(obj).filter(([k, v]) => !skip.includes(k) && (typeof v !== 'object' || v === null));
  return h(`<div class="stat-grid">${items.map(([k, v]) => `<div><span>${esc(k.replace(/_/g, ' '))}</span><b>${typeof v === 'number' ? fmt(v, 3) : esc(v ?? '—')}</b></div>`).join('')}</div>`);
}
function resizePlots(root = document) { $$('.plot', root).forEach(p => { try { if (p.data) Plotly.Plots.resize(p); } catch { } }); }
function relayoutAll() { $$('.plot').forEach(p => { if (p._card && p.data) { try { drawPlot(p, p._card._fig, p.layout.height); } catch { } } }); }

/* ============================== MultiSelect widget ============================== */
function MultiSelect(options, { placeholder = 'Select…', selected = [], onChange } = {}) {
  const root = h(`<div class="ms"><button type="button"><span class="lab"></span><span>▾</span></button></div>`);
  let sel = new Set(selected), opts = options, pop = null;
  const btn = $('button', root), lab = $('.lab', root);
  const update = () => { lab.textContent = sel.size ? (sel.size <= 2 ? [...sel].join(', ') : `${sel.size} selected`) : placeholder; lab.style.opacity = sel.size ? 1 : .6; };
  const close = () => { pop?.remove(); pop = null; document.removeEventListener('mousedown', outside); };
  const outside = e => { if (!root.contains(e.target)) close(); };
  function open() {
    pop = h(`<div class="pop"><input type="text" placeholder="Search…"><div class="list"></div><div class="acts"><button type="button" class="btn sm" data-a="all">All</button><button type="button" class="btn sm" data-a="none">None</button></div></div>`);
    const list = $('.list', pop), inp = $('input', pop);
    const draw = () => { list.innerHTML = ''; opts.filter(o => o.toLowerCase().includes(inp.value.toLowerCase())).forEach(o => { const l = h(`<label><input type="checkbox" ${sel.has(o) ? 'checked' : ''}> <span>${esc(o)}</span></label>`); $('input', l).onchange = e => { e.target.checked ? sel.add(o) : sel.delete(o); update(); onChange?.([...sel]); }; list.appendChild(l); }); };
    inp.oninput = draw; draw();
    $('[data-a=all]', pop).onclick = () => { opts.forEach(o => sel.add(o)); draw(); update(); onChange?.([...sel]); };
    $('[data-a=none]', pop).onclick = () => { sel.clear(); draw(); update(); onChange?.([...sel]); };
    root.appendChild(pop); inp.focus(); document.addEventListener('mousedown', outside);
  }
  btn.onclick = () => pop ? close() : open();
  root.get = () => [...sel]; root.set = v => { sel = new Set(v); update(); };
  root.setOptions = o => { opts = o; sel = new Set([...sel].filter(x => o.includes(x))); update(); };
  update(); return root;
}

/* ============================== Three.js 3-D data cube ============================== */
const Cube = (() => {
  let T = null, renderer, scene, camera, group, mesh, pts, cvs = $('#cubeCanvas'), data = null, N = 0, cur = [], tgt = [], colorT = [], mouse = { x: 0, y: 0 }, t0 = performance.now(), mode = 'none', ctx2d;
  const COLORS = { 1: [0.94, 0.27, 0.27], 2: [0.96, 0.62, 0.04], 3: [0.66, 0.33, 0.97] };
  const loadScript = src => new Promise((res, rej) => { const s = document.createElement('script'); s.src = src; s.onload = res; s.onerror = rej; document.head.appendChild(s); });
  async function ensureThree() {
    if (window.THREE) return true;
    for (const src of ['/vendor/three.min.js', 'https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js', 'https://unpkg.com/three@0.128.0/build/three.min.js']) {
      try { await loadScript(src); if (window.THREE) return true; } catch { }
    } return false;
  }
  function size() { const r = cvs.parentElement.getBoundingClientRect(); return [Math.max(300, r.width), r.height]; }
  async function init() {
    if (!(await ensureThree())) { mode = '2d'; ctx2d = cvs.getContext('2d'); $('#cubeNote').textContent = '(3-D engine unavailable offline – 2-D fallback; run fetch_vendor.py)'; resize2d(); loop(); return; }
    try {
      T = window.THREE; mode = '3d';
      renderer = new T.WebGLRenderer({ canvas: cvs, antialias: true, alpha: true });
      renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
      scene = new T.Scene(); camera = new T.PerspectiveCamera(38, 2, 0.1, 200);
      scene.add(new T.AmbientLight(0xffffff, 0.55));
      const d1 = new T.DirectionalLight(0xffffff, 0.9); d1.position.set(6, 12, 8); scene.add(d1);
      const p1 = new T.PointLight(0x22d3ee, 0.8, 60); p1.position.set(-10, 6, 4); scene.add(p1);
      group = new T.Group(); scene.add(group);
      const MAXN = 14 * 24;
      mesh = new T.InstancedMesh(new T.BoxGeometry(0.78, 1, 0.78), new T.MeshStandardMaterial({ roughness: 0.35, metalness: 0.25 }), MAXN);
      mesh.instanceMatrix.setUsage(T.DynamicDrawUsage);
      const c0 = new T.Color(0x6366f1); for (let i = 0; i < MAXN; i++) mesh.setColorAt(i, c0);
      group.add(mesh);
      const pg = new T.BufferGeometry(), P = new Float32Array(260 * 3);
      for (let i = 0; i < P.length; i++) P[i] = (Math.random() - 0.5) * (i % 3 === 1 ? 14 : 38);
      pg.setAttribute('position', new T.BufferAttribute(P, 3));
      pts = new T.Points(pg, new T.PointsMaterial({ color: 0x93c5fd, size: 0.09, transparent: true, opacity: 0.55 })); scene.add(pts);
      addEventListener('pointermove', e => { const r = cvs.getBoundingClientRect(); mouse.x = ((e.clientX - r.left) / r.width - .5) * 2; mouse.y = ((e.clientY - r.top) / r.height - .5) * 2; });
      resize3d(); loop();
    } catch (e) { console.warn('Three.js init failed, using 2-D fallback', e); mode = '2d'; ctx2d = cvs.getContext('2d'); resize2d(); loop(); }
  }
  function resize3d() { const [w, hh] = size(); renderer.setSize(w, hh, false); camera.aspect = w / hh; camera.updateProjectionMatrix(); const wide = w > 700; group.position.x = wide ? 5.5 : 0; camera.position.set(wide ? 4 : 0, 12.5, 19); camera.lookAt(wide ? 5.5 : 0, 0, 0); }
  function resize2d() { const [w, hh] = size(); const dpr = devicePixelRatio || 1; cvs.width = w * dpr; cvs.height = hh * dpr; ctx2d.setTransform(dpr, 0, 0, dpr, 0, 0); }
  function update(d) {
    data = d; const nc = d.cols?.length || 0, nr = d.heights?.length || 0; N = nc * nr;
    const old = cur.slice(); cur = []; tgt = []; colorT = [];
    for (let r = 0; r < nr; r++) for (let c = 0; c < nc; c++) {
      const i = r * nc + c, st = d.states[r][c];
      tgt[i] = d.heights[r][c] * 3.2 + 0.05;
      cur[i] = old[i] !== undefined ? old[i] : 0.02;
      colorT[i] = COLORS[st] || hsl(0.62 - 0.17 * c / Math.max(nc - 1, 1), 0.7, 0.35 + 0.35 * d.heights[r][c]);
    }
    $('#cubeNote').textContent = d.total_cols > nc ? `showing ${nc} of ${d.total_cols} columns × ${nr} sampled rows` : `${nc} columns × ${nr} sampled rows`;
  }
  function hsl(hh, s, l) { const a = s * Math.min(l, 1 - l), f = n => { const k = (n + hh * 12) % 12; return l - a * Math.max(-1, Math.min(k - 3, 9 - k, 1)); }; return [f(0), f(8), f(4)]; }
  function loop() {
    requestAnimationFrame(loop);
    if (document.hidden) return;
    const t = (performance.now() - t0) / 1000;
    if (mode === '3d') {
      if (!data || !data.cols) { pts.rotation.y = t * 0.02; renderer.render(scene, camera); return; }
      const nc = data.cols.length, nr = data.heights.length, dummy = new T.Object3D(), col = new T.Color();
      for (let i = 0; i < mesh.count; i++) {
        if (i >= N) { dummy.scale.set(0, 0, 0); dummy.updateMatrix(); mesh.setMatrixAt(i, dummy.matrix); continue; }
        cur[i] += (tgt[i] - cur[i]) * 0.09;
        const r = Math.floor(i / nc), c = i % nc, wave = 1 + 0.035 * Math.sin(t * 1.4 + c * 0.5 + r * 0.35);
        const hh = Math.max(0.04, cur[i] * wave);
        dummy.position.set((c - nc / 2) * 0.95, hh / 2, (r - nr / 2) * 0.95); dummy.scale.set(1, hh, 1); dummy.updateMatrix(); mesh.setMatrixAt(i, dummy.matrix);
        const ct = colorT[i]; col.setRGB(ct[0], ct[1], ct[2]); mesh.setColorAt(i, col);
      }
      mesh.instanceMatrix.needsUpdate = true; if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
      group.rotation.y = -0.45 + Math.sin(t * 0.25) * 0.25 + mouse.x * 0.25; group.rotation.x = mouse.y * 0.06;
      pts.rotation.y = t * 0.02;
      renderer.render(scene, camera);
    } else if (mode === '2d' && data && data.cols) {
      const [w, hh] = size(), nc = data.cols.length, nr = data.heights.length, cw = Math.min(26, (w * 0.55) / nc), ch = Math.min(8.5, (hh - 60) / nr), ox = w - nc * cw - 30, oy = 22;
      ctx2d.clearRect(0, 0, w, hh);
      for (let r = 0; r < nr; r++) for (let c = 0; c < nc; c++) {
        const i = r * nc + c; if (cur[i] === undefined) continue; cur[i] += (tgt[i] - cur[i]) * 0.12;
        const ct = colorT[i]; ctx2d.fillStyle = `rgba(${ct[0] * 255 | 0},${ct[1] * 255 | 0},${ct[2] * 255 | 0},${0.35 + 0.65 * Math.min(1, cur[i] / 3.2)})`;
        ctx2d.fillRect(ox + c * cw, oy + r * ch, cw - 2, ch - 1.5);
      }
    }
  }
  const ro = new ResizeObserver(() => { if (mode === '3d') resize3d(); else if (mode === '2d') resize2d(); });
  ro.observe(cvs.parentElement);
  async function refresh() { if (!S.st.loaded) return; try { update(await GET('/api/cube')); const L = data.legend; $('#heroStats').innerHTML = [['cells', fmtInt(data.cols.length * data.heights.length)], ['missing', fmtInt(L.missing)], ['outliers', fmtInt(L.outlier)], ['duplicates', fmtInt(L.duplicate)]].map(([k, v]) => `<div><b>${v}</b>${k} in sample</div>`).join(''); } catch (e) { console.warn(e); } }
  init();
  return { refresh };
})();

/* ============================== application state & refresh ============================== */
async function refreshState() {
  S.st = await GET('/api/state');
  renderTopbar();
}
function renderTopbar() {
  const s = S.st, L = s.loaded;
  $('#btnUndo').disabled = !L || !s.can_undo; $('#btnRedo').disabled = !L || !s.can_redo; $('#btnReset').disabled = !L || (!s.n_steps && !s.can_undo && !s.can_redo);
  $('#btnFilters').disabled = !L; $('#fCount').textContent = s.filters?.length ? `(${s.filters.length})` : '';
  const dc = $('#dsChip'), rc = $('#rowChip');
  dc.classList.toggle('hidden', !L); rc.classList.toggle('hidden', !L);
  if (L) {
    dc.innerHTML = `📄 <b>${esc(s.name)}</b>`;
    const f = s.filtered_rows !== s.rows;
    rc.className = 'chip' + (f ? ' warn' : ''); rc.innerHTML = `<b>${fmtInt(f ? s.filtered_rows : s.rows)}</b>${f ? ' / ' + fmtInt(s.rows) : ''} rows · <b>${s.cols}</b> cols${f ? ' · filtered' : ''}`;
    $('#heroSub').textContent = `Working on “${s.name}” — ${fmtInt(s.rows)} rows × ${s.cols} columns. Watch the 3-D cube change as you clean.`;
  } else $('#heroSub').textContent = 'Upload a CSV, Excel or JSON file – or start with a sample dataset full of realistic data-quality problems.';
}
/** Called after any change to data / filters. Marks every tab stale and re-renders the visible one. */
async function onDataChanged({ cube = true } = {}) {
  await refreshState();
  TABS.forEach(t => S.dirty.add(t)); S.dirty.add('filters');
  if (cube) Cube.refresh();
  if (!$('#filterBar').classList.contains('hidden')) renderFilterBar();
  await renderTab(S.tab);
}
async function mutate(path, body, okMsg) {
  try {
    const r = await POST(path, body);
    if (r.entry) toast('✔ ' + r.entry.summary, 'ok', 6000);
    else if (okMsg) toast(okMsg, 'ok');
    await onDataChanged(); return r;
  } catch (e) { fail(e); }
}
const runOp = (op, params) => mutate('/api/clean', { op, params });

function needData(box) {
  if (S.st.loaded) return false;
  box.innerHTML = `<div class="empty"><div class="big">📂</div><h2>No dataset loaded yet</h2><p>Go to the <b>Data</b> tab and upload a file or pick a sample dataset.</p><button class="btn primary" id="goData">Open Data tab</button></div>`;
  $('#goData', box).onclick = () => switchTab('data'); return true;
}

/* ============================== tabs ============================== */
async function switchTab(t) {
  S.tab = t;
  $$('.tab-btn').forEach(b => b.classList.toggle('active', b.dataset.tab === t));
  TABS.forEach(x => $('#tab-' + x).classList.toggle('hidden', x !== t));
  await renderTab(t);
  setTimeout(() => resizePlots($('#tab-' + t)), 60);
}
async function renderTab(t) {
  if (!S.dirty.has(t) && $('#tab-' + t).childElementCount) return;
  S.dirty.delete(t);
  try { await ({ data: renderData, clean: renderClean, eda: renderEDA, charts: renderCharts, export: renderExport })[t](); } catch (e) { fail(e); }
}
$$('.tab-btn').forEach(b => b.onclick = () => switchTab(b.dataset.tab));

/* ============================== header actions ============================== */
$('#btnUndo').onclick = () => mutate('/api/undo', {}, '↶ Undone');
$('#btnRedo').onclick = () => mutate('/api/redo', {}, '↷ Redone');
$('#btnReset').onclick = () => { if (confirm('Reset to the originally loaded data? All cleaning steps and the undo history will be discarded.')) mutate('/api/reset', {}, '⟲ Dataset reset to original'); };
$('#btnTheme').onclick = () => { document.documentElement.dataset.theme = isDark() ? 'light' : 'dark'; localStorage.setItem('theme', document.documentElement.dataset.theme); relayoutAll(); };
if (localStorage.getItem('theme')) document.documentElement.dataset.theme = localStorage.getItem('theme');
$('#btnFilters').onclick = () => { const fb = $('#filterBar'); fb.classList.toggle('hidden'); if (!fb.classList.contains('hidden')) renderFilterBar(); };
document.addEventListener('keydown', e => {
  if (['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement?.tagName)) return;
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z' && !e.shiftKey) { e.preventDefault(); if (!$('#btnUndo').disabled) $('#btnUndo').click(); }
  if ((e.ctrlKey || e.metaKey) && (e.key.toLowerCase() === 'y' || (e.key.toLowerCase() === 'z' && e.shiftKey))) { e.preventDefault(); if (!$('#btnRedo').disabled) $('#btnRedo').click(); }
});
addEventListener('resize', debounce(() => resizePlots(), 200));

/* ============================== global filters ============================== */
async function renderFilterBar() {
  const fb = $('#filterBar'); if (!S.st.loaded) return;
  const meta = await GET('/api/filters/meta'); const M = Object.fromEntries(meta.map(m => [m.column, m]));
  const filters = JSON.parse(JSON.stringify(S.st.filters || []));
  fb.innerHTML = `<div style="display:flex;align-items:center;gap:10px;margin-bottom:10px"><h3 style="margin:0">⚲ Global filters</h3><span class="muted small">Filters change what every chart, statistic and the data preview show – the cleaned dataset itself is untouched until you click “Make permanent”.</span>
    <button class="btn sm right" id="fClose">✕</button></div><div id="frows"></div>
    <div class="row" style="margin-top:6px"><button class="btn sm" id="fAdd">＋ Add filter</button><button class="btn sm primary" id="fApply">Apply</button><button class="btn sm" id="fClear">Clear all</button><button class="btn sm danger" id="fPerm">Make permanent (drop other rows)</button><span class="muted small" id="fInfo"></span></div>`;
  const rows = $('#frows', fb);
  const mk = f => {
    const row = h(`<div class="frow"><label class="f"><span>Column</span><select>${colOpts(cols())}</select></label><div class="fin"></div><button class="btn sm danger">✕</button></div>`);
    const sel = $('select', row), fin = $('.fin', row);
    sel.value = f.col && M[f.col] ? f.col : cols()[0];
    const build = () => {
      const m = M[sel.value], k = m.kind, cur = f.col === sel.value ? f : {}; fin.innerHTML = ''; row._get = null;
      if (k === 'numeric') { fin.innerHTML = `<div class="row"><label class="f"><span>Min ${m.min !== undefined ? `(data: ${fmt(m.min)})` : ''}</span><input type="number" step="any" value="${cur.min ?? ''}"></label><label class="f"><span>Max ${m.max !== undefined ? `(data: ${fmt(m.max)})` : ''}</span><input type="number" step="any" value="${cur.max ?? ''}"></label></div>`; row._get = () => { const [a, b] = $$('input', fin); return { type: 'range', col: sel.value, min: a.value, max: b.value }; }; }
      else if (k === 'datetime') { fin.innerHTML = `<div class="row"><label class="f"><span>From</span><input type="date" value="${cur.min ?? ''}" min="${m.min}" max="${m.max}"></label><label class="f"><span>To</span><input type="date" value="${cur.max ?? ''}" min="${m.min}" max="${m.max}"></label></div>`; row._get = () => { const [a, b] = $$('input', fin); return { type: 'range', col: sel.value, min: a.value, max: b.value }; }; }
      else if (k === 'categorical' || k === 'boolean') { const ms = MultiSelect((m.values || []).map(v => v.value), { placeholder: 'Any value', selected: cur.type === 'in' ? cur.values : [] }); fin.innerHTML = '<label class="f"><span>Keep only these values</span></label>'; $('label', fin).appendChild(ms); row._get = () => ({ type: 'in', col: sel.value, values: ms.get() }); }
      else { fin.innerHTML = `<label class="f"><span>Text contains</span><input type="text" value="${esc(cur.text ?? '')}"></label>`; row._get = () => ({ type: 'contains', col: sel.value, text: $('input', fin).value }); }
    };
    sel.onchange = () => { f = {}; build(); }; build();
    $('button', row).onclick = () => row.remove(); return row;
  };
  filters.forEach(f => rows.appendChild(mk(f)));
  $('#fAdd', fb).onclick = () => rows.appendChild(mk({}));
  $('#fClose', fb).onclick = () => fb.classList.add('hidden');
  const collect = () => $$('.frow', rows).map(r => r._get?.()).filter(f => f && ((f.type === 'range' && (f.min || f.max)) || (f.type === 'in' && f.values.length) || (f.type === 'contains' && f.text)));
  $('#fApply', fb).onclick = async () => { try { await POST('/api/filters', { filters: collect() }); toast('Filters applied', 'ok'); await onDataChanged({ cube: false }); } catch (e) { fail(e); } };
  $('#fClear', fb).onclick = async () => { try { await POST('/api/filters', { filters: [] }); await onDataChanged({ cube: false }); } catch (e) { fail(e); } };
  $('#fPerm', fb).onclick = () => { if (S.st.filters.length) runOp('apply_filters', {}); else toast('Apply at least one filter first.', 'err'); };
  $('#fInfo', fb).textContent = S.st.filters?.length ? `Showing ${fmtInt(S.st.filtered_rows)} of ${fmtInt(S.st.rows)} rows` : 'No active filters';
}

/* ============================== TAB 1: DATA ============================== */
let dataPage = { page: 1, size: 25, sort: null, asc: true, q: '' };
async function renderData() {
  const box = $('#tab-data');
  box.innerHTML = `<div id="loaderBox"></div><div id="overviewBox"></div>`;
  await renderLoader($('#loaderBox'));
  if (S.st.loaded) await renderOverview($('#overviewBox'));
}
async function renderLoader(box) {
  const samples = await GET('/api/samples');
  const loaded = S.st.loaded;
  box.innerHTML = `<details class="acc" ${loaded ? '' : 'open'} style="margin-bottom:14px"><summary>📥 ${loaded ? 'Load a different dataset' : 'Load data'}</summary><div class="body">
    <div class="split left" style="margin-top:12px"><div>
      <div class="drop" id="drop"><div class="big">⬆️</div><b>Drop a file here or click to browse</b><div class="muted small">CSV · TSV · Excel (.xlsx/.xls) · JSON (records, columns or JSON-Lines) · up to 100 MB</div>
        <input type="file" id="file" accept=".csv,.tsv,.txt,.xlsx,.xls,.xlsm,.json" hidden></div>
      ${S.st.sheets?.length > 1 ? `<label class="f" style="margin-top:12px"><span>Excel sheet</span><select id="sheetSel">${S.st.sheets.map(s => `<option ${s === S.st.sheet ? 'selected' : ''}>${esc(s)}</option>`).join('')}</select></label>` : ''}
    </div><div><h3 style="margin-bottom:10px">…or try a sample dataset with built-in problems</h3><div class="grid g3" id="samples"></div></div></div></div></details>`;
  const drop = $('#drop', box), file = $('#file', box);
  drop.onclick = () => file.click();
  drop.ondragover = e => { e.preventDefault(); drop.classList.add('over'); }; drop.ondragleave = () => drop.classList.remove('over');
  drop.ondrop = e => { e.preventDefault(); drop.classList.remove('over'); if (e.dataTransfer.files[0]) upload(e.dataTransfer.files[0]); };
  file.onchange = () => file.files[0] && upload(file.files[0]);
  $('#sheetSel', box)?.addEventListener('change', async e => { try { await POST('/api/sheet', { sheet: e.target.value }); await afterLoad(); } catch (err) { fail(err); } });
  const sg = $('#samples', box);
  samples.forEach(s => { const c = h(`<div class="card sample"><h3>${s.icon} ${esc(s.title.split(' - ')[0])}</h3><div class="small" style="margin-bottom:4px"><b>${esc(s.title.split(' - ')[1])}</b></div><div class="muted small">${esc(s.description)}</div><ul>${s.issues.map(i => `<li>${esc(i)}</li>`).join('')}</ul><button class="btn sm primary">Load sample</button></div>`);
    c.onclick = async () => { try { await POST('/api/sample/' + s.id); toast(`Loaded ${s.title}`, 'ok'); await afterLoad(); } catch (e) { fail(e); } }; sg.appendChild(c); });
}
async function upload(f) {
  const fd = new FormData(); fd.append('file', f);
  try { await POST('/api/upload', fd); toast(`Loaded ${f.name}`, 'ok'); await afterLoad(); } catch (e) { fail(e); }
}
async function afterLoad() { S.pins = []; S.builder = null; dataPage = { page: 1, size: 25, sort: null, asc: true, q: '' }; S.pend = {}; ['clean', 'eda', 'charts'].forEach(t => $('#tab-' + t).innerHTML = ''); await onDataChanged(); }

async function renderOverview(box) {
  const ov = await GET('/api/overview'); S.ov = ov;
  const q = ov.quality;
  updateIssueBadge(q);
  const kp = (l, v, cls = '') => `<div class="kpi ${cls}"><span>${l}</span><b>${v}</b></div>`;
  box.innerHTML = `
    <div class="section-title"><h2>🔎 Data overview</h2><span class="muted small">current (cleaned) dataset – ${fmtInt(ov.rows)} rows × ${ov.cols} columns</span></div>
    <div class="grid g4" style="grid-template-columns:repeat(auto-fit,minmax(150px,1fr))">
      ${kp('Rows', fmtInt(ov.rows))}${kp('Columns', ov.cols)}${kp('Memory', fmt(ov.memory_mb, 2) + ' MB')}
      ${kp('Missing cells', `${fmtInt(ov.missing_cells)} <small class="muted">(${fmt(ov.missing_pct, 2)}%)</small>`, ov.missing_cells ? 'warn' : 'good')}
      ${kp('Placeholder cells', fmtInt(ov.placeholder_cells), ov.placeholder_cells ? 'warn' : 'good')}${kp('Duplicate rows', fmtInt(ov.duplicate_rows), ov.duplicate_rows ? 'bad' : 'good')}
      ${kp('Numeric', ov.n_numeric)}${kp('Categorical', ov.n_categorical)}${kp('Datetime', ov.n_datetime)}${kp('Text / ID', ov.n_text)}
    </div>
    <div class="split" style="margin-top:16px"><div class="card"><h3>Columns &amp; data types</h3><div class="tbl-wrap" style="max-height:420px"><table class="t" id="colTbl"></table></div></div>
      <div class="card"><h3>Data-quality score</h3><div id="gauge" style="height:200px"></div><div id="dims"></div>
      <div class="muted small" style="margin-top:8px">${q.counts.high} high · ${q.counts.medium} medium · ${q.counts.low} low issues ${q.initial_score != null && q.initial_score !== q.score ? `· started at <b>${q.initial_score}</b>` : ''}</div>
      <button class="btn primary" style="margin-top:10px;width:100%" id="goClean">Fix issues →</button></div></div>
    <div class="section-title"><h2>🧾 Records</h2><span class="muted small" id="pageInfo"></span></div><div id="dataBox"></div>
    <div class="section-title"><h2>📐 Descriptive statistics</h2><span class="muted small">respects active filters</span></div><div id="descBox"></div>`;
  $('#colTbl', box).innerHTML = `<thead><tr><th>#</th><th>Column</th><th>Type</th><th>Kind</th><th>Missing</th><th style="min-width:110px">Missing %</th><th>Unique</th><th>Examples</th></tr></thead><tbody>` +
    ov.columns.map((c, i) => `<tr><td>${i + 1}</td><td><b>${esc(c.name)}</b></td><td class="mono">${esc(c.dtype)}</td><td><span class="badge-k k-${c.kind}">${c.kind}</span></td>
      <td class="num">${fmtInt(c.missing)}${c.placeholders ? ` <span class="chip warn" title="placeholder text such as N/A">+${c.placeholders} placeholder</span>` : ''}</td>
      <td><div class="bar"><i style="width:${Math.min(100, c.missing_pct)}%"></i></div><span class="small muted">${fmt(c.missing_pct, 1)}%</span></td><td class="num">${fmtInt(c.unique)}</td><td class="muted">${esc(c.samples.join(' · ').slice(0, 70))}</td></tr>`).join('') + '</tbody>';
  Plotly.react($('#gauge', box), q.gauge.data, themed(q.gauge.layout), PLOT_CFG);
  $('#dims', box).innerHTML = Object.entries(q.dimensions).map(([k, v]) => `<div class="dim"><span>${k}</span><div class="bar"><i style="width:${v}%;background:linear-gradient(90deg,var(--accent),var(--accent2))"></i></div><b>${v}%</b></div>`).join('');
  $('#goClean', box).onclick = () => switchTab('clean');
  await Promise.all([renderDataTable($('#dataBox', box)), renderDescribe($('#descBox', box))]);
}
function updateIssueBadge(q) { const b = $('#issueBadge'); const n = q.counts.high + q.counts.medium; b.textContent = n; b.classList.toggle('hidden', !n); }
async function renderDataTable(box) {
  const d = await GET('/api/data' + qs(dataPage));
  $('#pageInfo').textContent = `${fmtInt(d.total)} matching rows`;
  box.innerHTML = `<div class="row" style="margin-bottom:8px;align-items:center"><label class="f" style="margin:0;max-width:300px"><input type="text" id="srch" placeholder="🔍 Search in all columns…" value="${esc(dataPage.q)}"></label>
    <label class="f" style="margin:0;max-width:130px"><select id="psize">${[10, 25, 50, 100].map(n => `<option ${n === dataPage.size ? 'selected' : ''}>${n}</option>`).join('')}</select></label>
    <span class="right muted small">Page ${d.page} / ${d.pages}</span><button class="btn sm" id="pPrev" ${d.page <= 1 ? 'disabled' : ''}>◀</button><button class="btn sm" id="pNext" ${d.page >= d.pages ? 'disabled' : ''}>▶</button></div>
    <div class="tbl-wrap"><table class="t"><thead><tr><th>#</th>${d.columns.map(c => `<th class="sortable" data-c="${esc(c)}">${esc(c)} ${dataPage.sort === c ? (dataPage.asc ? '▲' : '▼') : ''}</th>`).join('')}</tr></thead>
    <tbody>${d.rows.map(r => `<tr><td class="muted">${r.__idx}</td>${d.columns.map(c => { const v = r[c]; return v === null || v === undefined ? '<td class="null">null</td>' : `<td class="${typeof v === 'number' ? 'num' : ''}">${esc(String(v).slice(0, 60))}</td>`; }).join('')}</tr>`).join('')}</tbody></table></div>`;
  const re = () => renderDataTable(box);
  $('#srch', box).onchange = e => { dataPage.q = e.target.value; dataPage.page = 1; re(); };
  $('#psize', box).onchange = e => { dataPage.size = +e.target.value; dataPage.page = 1; re(); };
  $('#pPrev', box).onclick = () => { dataPage.page--; re(); }; $('#pNext', box).onclick = () => { dataPage.page++; re(); };
  $$('th.sortable', box).forEach(th => th.onclick = () => { dataPage.asc = dataPage.sort === th.dataset.c ? !dataPage.asc : true; dataPage.sort = th.dataset.c; re(); });
}
async function renderDescribe(box) {
  const d = await GET('/api/describe');
  const tbl = (title, rows, head, cell) => rows.length ? `<h3 style="margin-top:14px">${title}</h3><div class="tbl-wrap" style="max-height:340px"><table class="t"><thead><tr>${head.map(x => `<th>${x}</th>`).join('')}</tr></thead><tbody>${rows.map(cell).join('')}</tbody></table></div>` : '';
  const n = x => `<td class="num">${fmt(x, 3)}</td>`;
  box.innerHTML = tbl('Numeric variables', d.numeric, ['Column', 'Count', 'Missing', 'Mean', 'Std', 'Min', 'Q1', 'Median', 'Q3', 'Max', 'Skew', 'Kurtosis', 'IQR outliers', 'Zeros'],
    r => `<tr><td><b>${esc(r.column)}</b></td>${n(r.count)}<td class="num">${r.missing}</td>${n(r.mean)}${n(r.std)}${n(r.min)}${n(r.q1)}${n(r.median)}${n(r.q3)}${n(r.max)}${n(r.skew)}${n(r.kurtosis)}<td class="num">${r.outliers_iqr}</td><td class="num">${r.zeros}</td></tr>`) +
    tbl('Categorical variables', d.categorical, ['Column', 'Count', 'Missing', 'Unique', 'Top value', 'Freq', 'Top %', 'Balance (0-1)', 'Top-5 values'],
      r => `<tr><td><b>${esc(r.column)}</b></td><td class="num">${r.count}</td><td class="num">${r.missing}</td><td class="num">${r.unique}</td><td>${esc(r.top)}</td><td class="num">${r.freq}</td>${n(r.top_pct)}${n(r.balance)}<td class="muted">${r.top_values.map(t => `${esc(t.value)} (${fmt(t.pct, 1)}%)`).join(' · ')}</td></tr>`) +
    tbl('Datetime variables', d.datetime, ['Column', 'Count', 'Missing', 'Earliest', 'Latest', 'Span (days)', 'Unique'], r => `<tr><td><b>${esc(r.column)}</b></td><td class="num">${r.count}</td><td class="num">${r.missing}</td><td>${esc(String(r.min).slice(0, 10))}</td><td>${esc(String(r.max).slice(0, 10))}</td><td class="num">${fmtInt(r.span_days)}</td><td class="num">${r.unique}</td></tr>`) +
    tbl('Text / identifier variables', d.text, ['Column', 'Count', 'Missing', 'Unique', 'Avg length', 'Max length', 'Example'], r => `<tr><td><b>${esc(r.column)}</b></td><td class="num">${r.count}</td><td class="num">${r.missing}</td><td class="num">${r.unique}</td>${n(r.avg_len)}<td class="num">${r.max_len}</td><td class="muted">${esc(r.example)}</td></tr>`);
}

/* ============================== TAB 2: QUALITY & CLEANING ============================== */
const OP_UI = [
  { id: 'missing', icon: '🕳️', title: 'Missing values & placeholders', forms: [
    { op: 'standardize_missing', title: 'Convert placeholder text → missing', desc: "Turns strings like 'N/A', '?', 'unknown' into real missing values so they can be imputed.", fields: [
      { k: 'columns', t: 'cols', label: 'Columns (blank = all text columns)', kinds: ['categorical', 'text', 'boolean'] },
      { k: 'tokens', t: 'tags', label: 'Placeholder tokens (comma separated)', def: 'N/A, NA, null, none, ?, -, --, unknown, missing, nan' }] },
    { op: 'drop_missing_rows', title: 'Drop rows with missing values', fields: [
      { k: 'columns', t: 'cols', label: 'Look only at columns (blank = all)' },
      { k: 'how', t: 'select', label: 'Drop a row when…', opts: [['any', 'any selected value is missing'], ['all', 'all selected values are missing'], ['threshold', 'more than X% of values are missing']] },
      { k: 'max_missing_pct', t: 'number', label: 'Max % missing allowed', def: 50, showIf: { how: ['threshold'] } }] },
    { op: 'drop_missing_cols', title: 'Drop columns that are mostly empty', fields: [{ k: 'threshold_pct', t: 'number', label: 'Drop columns with more than … % missing', def: 50 }] },
    { op: 'impute', title: 'Impute (fill) missing values', desc: 'Pick a strategy that matches the variable: median for skewed numbers, mode for categories, group-wise when groups differ.', fields: [
      { k: 'columns', t: 'cols', label: 'Columns to impute (blank = all numeric)' },
      { k: 'method', t: 'select', label: 'Method', opts: [['median', 'Median (robust)'], ['mean', 'Mean'], ['mode', 'Most frequent (mode)'], ['constant', 'Constant value'], ['ffill', 'Forward fill'], ['bfill', 'Backward fill'], ['interpolate', 'Linear interpolation'], ['group_median', 'Median within group'], ['group_mean', 'Mean within group'], ['group_mode', 'Mode within group'], ['knn', 'KNN (numeric, needs scikit-learn)']] },
      { k: 'value', t: 'text', label: 'Constant to fill with', showIf: { method: ['constant'] } },
      { k: 'group_by', t: 'col', label: 'Group by', kinds: ['categorical', 'boolean'], showIf: { method: ['group_median', 'group_mean', 'group_mode'] } },
      { k: 'k', t: 'number', label: 'Neighbours (k)', def: 5, showIf: { method: ['knn'] } },
      { k: 'add_indicator', t: 'check', label: 'Add a “was missing” flag column' }] }] },
  { id: 'dups', icon: '🧬', title: 'Duplicates', forms: [
    { op: 'drop_duplicates', title: 'Remove duplicate rows', fields: [
      { k: 'subset', t: 'cols', label: 'Consider only these columns (blank = entire row)' },
      { k: 'keep', t: 'select', label: 'Keep', opts: [['first', 'First occurrence'], ['last', 'Last occurrence'], ['none', 'None (drop every copy)']] }] }] },
  { id: 'outliers', icon: '📈', title: 'Outliers & invalid values', custom: 'outliers', forms: [
    { op: 'range_rule', title: 'Business-rule range (invalid values)', desc: 'e.g. age must be between 0 and 120 – values outside become missing (or are clipped / removed).', fields: [
      { k: 'column', t: 'col', label: 'Column' }, { k: 'min', t: 'number', label: 'Minimum allowed' }, { k: 'max', t: 'number', label: 'Maximum allowed' },
      { k: 'action', t: 'select', label: 'Action', opts: [['nan', 'Set to missing'], ['clip', 'Clip into range'], ['remove', 'Remove rows']] }] }] },
  { id: 'types', icon: '🔤', title: 'Data types, text & columns', forms: [
    { op: 'convert_type', title: 'Convert data type', fields: [
      { k: 'columns', t: 'cols', label: 'Columns' },
      { k: 'target', t: 'select', label: 'Convert to', opts: [['numeric', 'Numeric (strips $ , % etc.)'], ['integer', 'Integer'], ['datetime', 'Datetime'], ['boolean', 'Boolean (yes/no/true/false/1/0)'], ['category', 'Category'], ['string', 'Text']] },
      { k: 'format', t: 'text', label: 'Date format (optional, e.g. %d/%m/%Y)', showIf: { target: ['datetime'] } },
      { k: 'dayfirst', t: 'check', label: 'Day comes first (31/12/2024)', showIf: { target: ['datetime'] } }] },
    { op: 'text_clean', title: 'Clean text (whitespace, case, punctuation)', fields: [
      { k: 'columns', t: 'cols', label: 'Columns (blank = all text columns)', kinds: ['categorical', 'text', 'boolean'] },
      { k: 'strip', t: 'check', label: 'Trim leading / trailing spaces', def: true }, { k: 'collapse_spaces', t: 'check', label: 'Collapse repeated spaces', def: true },
      { k: 'remove_punct', t: 'check', label: 'Remove punctuation' },
      { k: 'case', t: 'select', label: 'Letter case', opts: [['none', 'Keep as is'], ['lower', 'lower case'], ['upper', 'UPPER CASE'], ['title', 'Title Case'], ['sentence', 'Sentence case']] }] },
    { op: 'rename', title: 'Standardise column names', fields: [{ k: 'snake_case', t: 'check', label: 'Convert all names to snake_case', def: true }] },
    { op: 'rename', title: 'Rename one column', build: v => ({ mapping: { [v.old]: v.new } }), fields: [{ k: 'old', t: 'col', label: 'Column' }, { k: 'new', t: 'text', label: 'New name' }] },
    { op: 'drop_columns', title: 'Drop columns', fields: [{ k: 'columns', t: 'cols', label: 'Columns to drop' }] }] },
  { id: 'cats', icon: '🏷️', title: 'Inconsistent categories', custom: 'categories', forms: [
    { op: 'group_rare', title: 'Group rare levels into “Other”', fields: [{ k: 'column', t: 'col', label: 'Column', kinds: ['categorical', 'boolean', 'text'] }, { k: 'min_pct', t: 'number', label: 'Levels below … % of rows', def: 1 }, { k: 'label', t: 'text', label: 'Label', def: 'Other' }] }] },
  { id: 'transform', icon: '🧮', title: 'Transformations & feature engineering', forms: [
    { op: 'transform', title: 'Transform / scale / encode', desc: 'Creates new columns by default so the original stays available.', fields: [
      { k: 'method', t: 'select', label: 'Transformation', opts: [['log1p', 'log(1 + x)'], ['log', 'Natural log'], ['sqrt', 'Square root'], ['square', 'Square'], ['zscore', 'Standardise (z-score)'], ['minmax', 'Min-max scale 0–1'], ['robust', 'Robust scale (median / IQR)'], ['boxcox', 'Box-Cox (positive data)'], ['yeojohnson', 'Yeo-Johnson'], ['bin_equal', 'Bins – equal width'], ['bin_quantile', 'Bins – quantiles'], ['one_hot', 'One-hot encode'], ['label_encode', 'Label encode'], ['date_parts', 'Extract date parts']] },
      { k: 'columns', t: 'cols', label: 'Columns' },
      { k: 'bins', t: 'number', label: 'Number of bins', def: 5, showIf: { method: ['bin_equal', 'bin_quantile'] } },
      { k: 'parts', t: 'tags', label: 'Date parts', def: 'year, month, dayofweek, quarter', showIf: { method: ['date_parts'] } },
      { k: 'drop_first', t: 'check', label: 'Drop first level (avoid collinearity)', showIf: { method: ['one_hot'] } },
      { k: 'drop_original', t: 'check', label: 'Drop the original column(s)', showIf: { method: ['one_hot'] } },
      { k: 'in_place', t: 'check', label: 'Overwrite the original column instead of creating a new one', showIf: { method: ['log1p', 'log', 'sqrt', 'square', 'zscore', 'minmax', 'robust', 'boxcox', 'yeojohnson', 'bin_equal', 'bin_quantile', 'label_encode'] } }] },
    { op: 'derive', title: 'Derive a new column from an expression', desc: 'Use column names and + − * / ( ). Wrap names containing spaces in backticks, e.g. `loan amount` / income.', fields: [{ k: 'name', t: 'text', label: 'New column name' }, { k: 'expression', t: 'text', label: 'Expression' }] }] }
];

function buildForm(cfg, parent, { onApply } = {}) {
  const form = h(`<div class="subform"><h4>${esc(cfg.title)}</h4>${cfg.desc ? `<div class="muted small" style="margin-bottom:8px">${esc(cfg.desc)}</div>` : ''}<div class="fields"></div><div class="row"><button class="btn primary sm apply">Apply</button></div></div>`);
  const fbox = $('.fields', form), widgets = {};
  const kindsOf = f => f.kinds ? cols(...f.kinds) : cols();
  cfg.fields.forEach(f => {
    const wrap = h(`<div data-k="${f.k}"></div>`);
    let w;
    if (f.t === 'cols') { w = MultiSelect(kindsOf(f), { placeholder: 'Select columns…' }); wrap.innerHTML = `<label class="f"><span>${esc(f.label)}</span></label>`; $('label', wrap).appendChild(w); wrap._get = () => w.get(); wrap._refresh = () => w.setOptions(kindsOf(f)); }
    else if (f.t === 'col') { wrap.innerHTML = `<label class="f"><span>${esc(f.label)}</span><select>${colOpts(kindsOf(f))}</select></label>`; w = $('select', wrap); wrap._get = () => w.value; wrap._refresh = () => { const v = w.value; w.innerHTML = colOpts(kindsOf(f)); keepSel(w, v); }; }
    else if (f.t === 'select') { wrap.innerHTML = `<label class="f"><span>${esc(f.label)}</span><select>${f.opts.map(([v, l]) => `<option value="${v}">${esc(l)}</option>`).join('')}</select></label>`; w = $('select', wrap); wrap._get = () => w.value; w.onchange = () => showIf(); }
    else if (f.t === 'number') { wrap.innerHTML = `<label class="f"><span>${esc(f.label)}</span><input type="number" step="any" value="${f.def ?? ''}"></label>`; w = $('input', wrap); wrap._get = () => w.value === '' ? undefined : +w.value; }
    else if (f.t === 'check') { wrap.innerHTML = `<label class="check"><input type="checkbox" ${f.def ? 'checked' : ''}> <span>${esc(f.label)}</span></label>`; w = $('input', wrap); wrap._get = () => w.checked; }
    else { wrap.innerHTML = `<label class="f"><span>${esc(f.label)}</span><input type="text" value="${esc(f.def ?? '')}"></label>`; w = $('input', wrap); wrap._get = () => f.t === 'tags' ? w.value.split(',').map(x => x.trim()).filter(Boolean) : w.value; }
    wrap._f = f; widgets[f.k] = wrap; fbox.appendChild(wrap);
  });
  const vals = () => Object.fromEntries(Object.entries(widgets).map(([k, w]) => [k, w._get()]));
  function showIf() { const v = vals(); Object.values(widgets).forEach(w => { const c = w._f.showIf; w.classList.toggle('hidden', !!c && !Object.entries(c).every(([k, a]) => a.includes(v[k]))); }); }
  showIf();
  form._refresh = () => { Object.values(widgets).forEach(w => w._refresh?.()); };
  form._vals = vals;
  $('.apply', form).onclick = async () => {
    let p = vals(); const v = p;
    Object.entries(widgets).forEach(([k, w]) => { if (w.classList.contains('hidden')) delete p[k]; });
    p = Object.fromEntries(Object.entries(p).filter(([, x]) => x !== undefined && x !== '' && !(Array.isArray(x) && !x.length)));
    if (cfg.build) p = cfg.build(v);
    if (onApply) return onApply(p);
    await runOp(cfg.op, p);
  };
  parent.appendChild(form); return form;
}

async function renderClean() {
  const box = $('#tab-clean'); if (needData(box)) return;
  const prevOpen = $$('details.acc[open]', box).map(d => d.dataset.id);
  box.innerHTML = `<div class="split left"><div><div class="section-title"><h2>🩺 Data-quality report</h2></div><div id="qHead"></div><div id="issues"></div></div>
    <div><div class="section-title"><h2>🧰 Cleaning toolbox</h2><span class="muted small">every step is logged, undoable and exported as Python</span></div><div id="toolbox"></div></div></div>
    <div class="section-title"><h2>📊 Live feedback</h2><span class="muted small">charts refresh after each cleaning step</span></div>
    <div class="grid g2" id="liveCharts"></div>
    <div class="section-title"><h2>🔁 Before vs after</h2></div><div id="cmpBox"></div>
    <div class="section-title"><h2>📜 Activity log</h2><span class="muted small">newest first</span></div><div id="logBox"></div>`;
  const [q] = await Promise.all([GET('/api/quality'), renderToolbox($('#toolbox', box), prevOpen)]);
  updateIssueBadge(q); S.quality = q;
  renderIssues($('#qHead', box), $('#issues', box), q);
  renderLog($('#logBox', box));
  const [mv] = await Promise.all([GET('/api/viz/missing')]);
  const lc = $('#liveCharts', box); mv.charts.forEach(c => chartCard(lc, c));
  renderCompare($('#cmpBox', box));
}
function renderIssues(head, list, q) {
  const q0 = S.st.initial_quality;
  head.innerHTML = `<div class="card"><div class="row" style="align-items:center"><div style="flex:0 0 120px"><div style="font-size:2.2rem;font-weight:800;line-height:1">${q.score}</div><div class="muted small">quality score${q0 != null && q0 !== q.score ? ` (was ${q0})` : ''}</div></div>
    <div>${Object.entries(q.dimensions).map(([k, v]) => `<div class="dim"><span>${k}</span><div class="bar"><i style="width:${v}%"></i></div><b>${v}%</b></div>`).join('')}</div></div>
    <div class="row" style="margin-top:10px"><button class="btn good" id="autoFix" ${q.counts.fixable ? '' : 'disabled'}>⚡ Apply all safe fixes (${q.counts.fixable})</button>
    <div class="sub-tabs" style="margin:0;flex:0 0 auto" id="sevF">${['all', 'high', 'medium', 'low'].map((s, i) => `<span class="pill ${i ? '' : 'active'}" data-s="${s}">${s} ${s === 'all' ? q.issues.length : q.counts[s]}</span>`).join('')}</div></div>
    <div class="muted small" style="margin-top:6px">“Safe” fixes are non-destructive normalisations (placeholders→missing, trimming, label merging of case variants, type conversion, exact-duplicate removal). Imputation and outlier handling are always your call.</div></div>`;
  const draw = sev => {
    list.innerHTML = '';
    const items = q.issues.filter(i => sev === 'all' || i.severity === sev);
    if (!items.length) list.innerHTML = '<div class="empty"><div class="big">🎉</div><b>No issues in this category.</b></div>';
    items.forEach(i => {
      const el = h(`<div class="issue ${i.severity}"><div style="flex:1"><div><span class="tag">${esc(i.category)}</span> <span class="t">${esc(i.title)}</span></div><div class="d">${esc(i.detail)}</div><div class="acts"></div></div></div>`);
      const acts = $('.acts', el);
      if (i.fix) { const b = h(`<button class="btn sm ${i.fix.safe ? 'good' : ''}">${i.fix.safe ? '✔' : '✎'} ${esc(i.fix.label)}</button>`); b.onclick = () => runOp(i.fix.op, i.fix.params); acts.appendChild(b); }
      if (i.clusters) { const b = h('<button class="btn sm">Review labels…</button>'); b.onclick = () => openCategoryEditor(i.column); acts.appendChild(b); }
      if (i.category === 'Outliers') { const b = h('<button class="btn sm">Inspect…</button>'); b.onclick = () => { openAcc('outliers'); const f = $('#outlierCols'); f?.set([i.column]); runOutlierPreview(); }; acts.appendChild(b); }
      list.appendChild(el);
    });
  };
  draw('all');
  $$('#sevF .pill', head).forEach(p => p.onclick = () => { $$('#sevF .pill', head).forEach(x => x.classList.remove('active')); p.classList.add('active'); draw(p.dataset.s); });
  $('#autoFix', head).onclick = async () => { try { const r = await POST('/api/autofix', {}); toast(`✔ Applied ${r.applied.length} fix(es)${r.failed.length ? `, ${r.failed.length} failed` : ''}`, 'ok'); await onDataChanged(); } catch (e) { fail(e); } };
}
function openAcc(id) { const d = $(`details.acc[data-id="${id}"]`); if (d) { d.open = true; d.scrollIntoView({ behavior: 'smooth', block: 'center' }); } }
async function renderToolbox(box, prevOpen) {
  box.innerHTML = '';
  OP_UI.forEach((g, gi) => {
    const d = h(`<details class="acc" data-id="${g.id}" ${prevOpen.includes(g.id) || (!prevOpen.length && gi === 0) ? 'open' : ''}><summary><span>${g.icon}</span> ${esc(g.title)}</summary><div class="body"></div></details>`);
    const body = $('.body', d);
    if (g.custom === 'outliers') buildOutlierPanel(body);
    if (g.custom === 'categories') buildCategoryPanel(body);
    g.forms.forEach(f => buildForm(f, body));
    box.appendChild(d);
  });
}
/* ---- outliers ---- */
function buildOutlierPanel(body) {
  const p = h(`<div class="subform"><h4>Detect &amp; treat statistical outliers</h4><div class="muted small" style="margin-bottom:8px">Preview first: the table shows how many values each rule would flag.</div>
    <label class="f"><span>Numeric columns (blank = all)</span><span id="ocWrap"></span></label>
    <div class="row"><label class="f"><span>Method</span><select id="oMethod"><option value="iqr">IQR fences (Tukey)</option><option value="zscore">Z-score</option><option value="modz">Modified Z-score (MAD)</option><option value="percentile">Percentile cut-offs</option></select></label>
    <label class="f" id="oThrW"><span id="oThrL">Multiplier k (1.5 typical)</span><input type="number" step="any" id="oThr" value="1.5"></label>
    <label class="f hidden" id="oLoW"><span>Lower pct</span><input type="number" id="oLo" value="1"></label><label class="f hidden" id="oHiW"><span>Upper pct</span><input type="number" id="oHi" value="99"></label></div>
    <div class="row"><label class="f"><span>Treatment</span><select id="oAct"><option value="cap">Cap / winsorise to bounds</option><option value="nan">Set to missing</option><option value="median">Replace with median</option><option value="remove">Remove rows</option></select></label>
    <button class="btn" id="oPrev">🔍 Preview</button><button class="btn primary" id="oApply">Apply</button></div><div id="oOut" style="margin-top:10px"></div></div>`);
  const ms = MultiSelect(cols('numeric'), { placeholder: 'All numeric columns' }); ms.id = 'outlierCols'; $('#ocWrap', p).replaceWith(ms); window.__oms = ms;
  const meth = $('#oMethod', p);
  meth.onchange = () => { const m = meth.value; $('#oThrW', p).classList.toggle('hidden', m === 'percentile'); $('#oLoW', p).classList.toggle('hidden', m !== 'percentile'); $('#oHiW', p).classList.toggle('hidden', m !== 'percentile'); $('#oThr', p).value = { iqr: 1.5, zscore: 3, modz: 3.5 }[m] ?? ''; $('#oThrL', p).textContent = { iqr: 'Multiplier k (1.5 typical, 3 = extreme)', zscore: 'Z threshold (3 typical)', modz: 'Modified-Z threshold (3.5 typical)' }[m] || ''; };
  const params = () => ({ columns: ms.get(), method: meth.value, threshold: $('#oThr', p).value, lower_pct: $('#oLo', p).value, upper_pct: $('#oHi', p).value });
  window.runOutlierPreview = async () => {
    try {
      const r = await POST('/api/outliers/preview', params()); const out = $('#oOut', p);
      out.innerHTML = r.rows.length ? `<div class="tbl-wrap" style="max-height:260px"><table class="t"><thead><tr><th>Column</th><th>Flagged</th><th>%</th><th>Lower bound</th><th>Upper bound</th><th>Min</th><th>Max</th></tr></thead><tbody>${r.rows.map(x => `<tr><td><b>${esc(x.column)}</b></td><td class="num">${x.count}</td><td class="num">${fmt(x.pct, 2)}</td><td class="num">${fmt(x.lower, 4)}</td><td class="num">${fmt(x.upper, 4)}</td><td class="num">${fmt(x.min, 4)}</td><td class="num">${fmt(x.max, 4)}</td></tr>`).join('')}</tbody></table></div>` : '<div class="muted">No numeric columns to analyse.</div>';
      const pc = document.createElement('div'); out.appendChild(pc); r.charts.forEach(c => chartCard(pc, c));
    } catch (e) { fail(e); }
  };
  $('#oPrev', p).onclick = window.runOutlierPreview;
  $('#oApply', p).onclick = () => runOp('outliers', { ...params(), action: $('#oAct', p).value });
  body.appendChild(p);
}
/* ---- categories ---- */
function buildCategoryPanel(body) {
  const p = h(`<div class="subform" id="catPanel"><h4>Standardise category labels</h4><div class="muted small" style="margin-bottom:8px">Pick a column: variants that differ by case, spaces or typos are suggested. Edit any “new label” and apply.</div>
    <div class="row"><label class="f"><span>Column</span><select id="catCol">${colOpts(cols('categorical', 'boolean', 'text'))}</select></label><button class="btn" id="catLoad">Load values</button></div><div id="catOut"></div></div>`);
  $('#catLoad', p).onclick = () => loadCategories($('#catCol', p).value);
  body.appendChild(p);
}
async function loadCategories(column) {
  const out = $('#catOut'); if (!out) return;
  try {
    const r = await GET('/api/categories' + qs({ column }));
    const changed = r.values.filter(v => v.suggested !== v.value).length;
    out.innerHTML = `<div class="muted small" style="margin:8px 0">${r.n_unique} distinct values · ${changed} suggested change(s) (case / spacing variants and rare typos). Edit freely.</div>
      <div class="tbl-wrap" style="max-height:340px"><table class="t"><thead><tr><th>Current label</th><th>Rows</th><th>New label</th></tr></thead><tbody>${r.values.map((v, i) => `<tr><td>${esc(JSON.stringify(v.value))}</td><td class="num">${v.count}</td><td><input type="text" data-o="${esc(v.value)}" value="${esc(v.suggested)}" style="${v.suggested !== v.value ? 'border-color:var(--good)' : ''}"></td></tr>`).join('')}</tbody></table></div>
      <div class="row" style="margin-top:8px"><button class="btn primary" id="catApply">Apply label changes</button></div>`;
    $('#catApply', out).onclick = () => { const mapping = {}; $$('input[data-o]', out).forEach(i => { if (i.value !== i.dataset.o) mapping[i.dataset.o] = i.value; }); runOp('map_values', { column, mapping }); };
  } catch (e) { fail(e); }
}
function openCategoryEditor(column) { openAcc('cats'); const sel = $('#catCol'); if (sel) { sel.value = column; loadCategories(column); } }
/* ---- compare & log ---- */
function renderCompare(box) {
  const orig = cols();
  box.innerHTML = `<div class="row" style="align-items:center"><label class="f" style="max-width:320px;margin:0"><span>Compare original vs cleaned for column</span><select id="cmpCol">${colOpts(orig)}</select></label><span class="muted small">Overlay of the raw upload and the current data (numbers stored as text are parsed for the original).</span></div><div id="cmpPlot" style="margin-top:10px"></div>`;
  const sel = $('#cmpCol', box);
  if (!S.pend.cmp || !orig.includes(S.pend.cmp)) { const iss = (S.quality?.issues || []).find(i => ['Data types', 'Inconsistent categories', 'Outliers', 'Invalid values'].includes(i.category) && orig.includes(i.column)); S.pend.cmp = iss ? iss.column : (cols('numeric')[0] || orig[0]); }
  keepSel(sel, S.pend.cmp);
  const go = async () => { S.pend.cmp = sel.value; const out = $('#cmpPlot', box); out.innerHTML = ''; try { const r = await GET('/api/viz/compare' + qs({ column: sel.value })); r.charts.forEach(c => chartCard(out, c)); } catch (e) { out.innerHTML = `<div class="muted">ⓘ ${esc(e.message)}</div>`; } };
  sel.onchange = go; if (sel.value) go();
}
function renderLog(box) {
  const log = [...(S.st.log || [])].reverse();
  if (!log.length) { box.innerHTML = '<div class="muted">No cleaning steps yet – apply a fix above. Each step appears here with the equivalent pandas code.</div>'; return; }
  box.innerHTML = log.map(e => `<div class="log-item"><div><b>#${e.n}</b> <span class="muted small">${e.time} · ${esc(e.op)} · ${fmtInt(e.rows_before)} → ${fmtInt(e.rows_after)} rows · ${e.cols_after} cols</span></div><div>${esc(e.summary)}</div><details><summary>pandas code</summary><pre>${esc(e.code)}</pre></details></div>`).join('');
}

/* ============================== TAB 3: EXPLORE (EDA) ============================== */
const SUBS = [['insights', '✨ Auto insights'], ['uni', '1 Univariate'], ['bi', '2 Bivariate'], ['corr', '3 Correlation (Pearson)'], ['ts', '4 Time series']];
let reqSeq = 0;
const edaMemo = { uni: {}, bi: {}, corr: {}, ts: {} };
async function renderEDA() {
  const box = $('#tab-eda'); if (needData(box)) return;
  box.innerHTML = `<div class="sub-tabs" id="subTabs">${SUBS.map(([k, l]) => `<span class="pill ${k === S.sub ? 'active' : ''}" data-s="${k}">${l}</span>`).join('')}</div>
    <div id="filterNote"></div><div id="subBody"></div>`;
  $$('#subTabs .pill', box).forEach(p => p.onclick = () => { S.sub = p.dataset.s; $$('#subTabs .pill', box).forEach(x => x.classList.toggle('active', x === p)); renderSub(); });
  if (S.st.filters?.length) $('#filterNote').innerHTML = `<div class="ins warn"><div class="ic">⚲</div><div><b class="ti">Filters active</b><div class="tx">Analyses below use ${fmtInt(S.st.filtered_rows)} of ${fmtInt(S.st.rows)} rows (${S.st.filters.map(f => esc(f.label)).join('; ')}).</div></div></div>`;
  await renderSub();
}
async function renderSub() {
  const b = $('#subBody'); b.innerHTML = '';
  try { await ({ insights: subInsights, uni: subUni, bi: subBi, corr: subCorr, ts: subTs })[S.sub](b); } catch (e) { fail(e); }
  setTimeout(() => resizePlots(b), 50);
}
function analysisLayout(parent) {
  const w = h('<div class="split"><div class="charts"></div><div class="side"></div></div>'); parent.appendChild(w); return [$('.charts', w), $('.side', w)];
}
async function subInsights(b) {
  const r = await GET('/api/eda/insights');
  b.innerHTML = `<div class="section-title"><h2>✨ What the data is telling us</h2><span class="muted small">auto-generated from the current cleaned (and filtered) data</span></div>`;
  const g = h('<div class="grid g2"></div>'); b.appendChild(g);
  const icon = { info: 'ℹ️', warn: '⚠️', good: '✅', tip: '💡' };
  r.insights.forEach(i => g.appendChild(h(`<div class="ins ${i.level}"><div class="ic">${icon[i.level]}</div><div><b class="ti">${esc(i.title)}</b><div class="tx">${md(i.text)}</div></div></div>`)));
  b.appendChild(h(`<div class="row" style="margin-top:14px"><button class="btn" data-g="uni">Univariate →</button><button class="btn" data-g="bi">Bivariate →</button><button class="btn" data-g="corr">Correlation →</button><button class="btn" data-g="ts">Time series →</button></div>`));
  $$('[data-g]', b).forEach(x => x.onclick = () => { S.sub = x.dataset.g; $$('#subTabs .pill').forEach(p => p.classList.toggle('active', p.dataset.s === S.sub)); renderSub(); });
}
async function subUni(b) {
  const all = cols(); const m = edaMemo.uni;
  b.innerHTML = `<div class="row card" style="margin-bottom:14px"><label class="f"><span>Variable</span><select id="uCol">${colOpts(all)}</select></label>
    <label class="f" id="uBinsW"><span>Histogram bins (blank = auto)</span><input type="number" id="uBins" min="2" max="300" value="${m.bins ?? ''}"></label>
    <label class="f" id="uTopW"><span>Top categories</span><input type="number" id="uTop" min="3" max="60" value="${m.top ?? 15}"></label></div><div id="uOut"></div>`;
  const sel = $('#uCol', b); if (!m.col || !all.includes(m.col)) m.col = nonId(cols('numeric'))[0] || all[0]; sel.value = m.col;
  const go = async () => {
    m.col = sel.value; m.bins = $('#uBins', b).value; m.top = $('#uTop', b).value; const k = kindOf(m.col);
    $('#uBinsW', b).classList.toggle('hidden', k !== 'numeric'); $('#uTopW', b).classList.toggle('hidden', k === 'numeric');
    const out = $('#uOut', b); out.innerHTML = '<span class="spinner"></span>'; const my = ++reqSeq;
    try { const r = await GET('/api/eda/univariate' + qs({ column: m.col, bins: m.bins, top_n: m.top })); if (my !== reqSeq) return; out.innerHTML = '';
      const [c, s] = analysisLayout(out); c.appendChild(statGrid(r.stats)); r.charts.forEach(x => chartCard(c, x)); renderInsights(s, r.insights); } catch (e) { if (my === reqSeq) out.innerHTML = `<div class="ins warn"><div class="ic">⚠️</div><div class="tx">${esc(e.message)}</div></div>`; }
  };
  $$('select,input', b).forEach(x => x.onchange = go); go();
}
async function subBi(b) {
  const all = cols(), m = edaMemo.bi, num = cols('numeric');
  b.innerHTML = `<div class="row card" style="margin-bottom:14px"><label class="f"><span>X variable</span><select id="bX">${colOpts(all.filter(c => kindOf(c) !== 'datetime'))}</select></label>
    <label class="f"><span>Y variable</span><select id="bY">${colOpts(all.filter(c => kindOf(c) !== 'datetime'))}</select></label>
    <label class="f"><span>Colour by (optional category)</span><select id="bC">${colOpts(cols('categorical', 'boolean'), '— none —')}</select></label>
    <label class="check" style="flex:0 0 auto"><input type="checkbox" id="bT" ${m.trend === false ? '' : 'checked'}> <span>Trend line</span></label></div><div class="muted small" style="margin:-6px 0 12px">The chart type adapts automatically: numeric×numeric → scatter + regression · category×numeric → box / violin + ANOVA · category×category → grouped bars + χ².</div><div id="bOut"></div>`;
  const X = $('#bX', b), Y = $('#bY', b), C = $('#bC', b);
  const nn = nonId(num); X.value = all.includes(m.x) ? m.x : (nn[0] || all[0]); Y.value = all.includes(m.y) ? m.y : (nn[1] || all[1] || all[0]); keepSel(C, m.c);
  const go = async () => {
    Object.assign(m, { x: X.value, y: Y.value, c: C.value, trend: $('#bT', b).checked });
    const out = $('#bOut', b); out.innerHTML = '<span class="spinner"></span>'; const my = ++reqSeq;
    try { const r = await GET('/api/eda/bivariate' + qs({ x: m.x, y: m.y, color: m.c, trend: m.trend })); if (my !== reqSeq) return; out.innerHTML = '';
      const [c, s] = analysisLayout(out);
      const st = { ...r.stats }; delete st.groups; c.appendChild(statGrid(st));
      r.charts.forEach(x => chartCard(c, x));
      if (r.stats.groups) c.appendChild(h(`<div class="card"><h3>Group summary</h3><div class="tbl-wrap" style="max-height:300px"><table class="t"><thead><tr><th>Group</th><th>n</th><th>Mean</th><th>Median</th><th>Std</th><th>Min</th><th>Max</th></tr></thead><tbody>${r.stats.groups.map(g => `<tr><td><b>${esc(Object.values(g)[0])}</b></td><td class="num">${g.count}</td><td class="num">${fmt(g.mean, 3)}</td><td class="num">${fmt(g.median, 3)}</td><td class="num">${fmt(g.std, 3)}</td><td class="num">${fmt(g.min, 3)}</td><td class="num">${fmt(g.max, 3)}</td></tr>`).join('')}</tbody></table></div></div>`));
      renderInsights(s, r.insights);
    } catch (e) { if (my === reqSeq) out.innerHTML = `<div class="ins warn"><div class="ic">⚠️</div><div class="tx">${esc(e.message)}</div></div>`; }
  };
  $$('select,input', b).forEach(x => x.onchange = go); go();
}
async function subCorr(b) {
  const m = edaMemo.corr;
  b.innerHTML = `<div class="row card" style="margin-bottom:14px"><label class="f"><span>Method</span><select id="cM"><option value="pearson">Pearson (linear)</option><option value="spearman">Spearman (rank)</option><option value="kendall">Kendall (rank)</option></select></label>
    <label class="f"><span>Highlight relationship with target (optional)</span><select id="cT">${colOpts(cols('numeric'), '— none —')}</select></label>
    <label class="f"><span>Multicollinearity threshold |r|</span><input type="number" id="cTh" min="0.3" max="0.99" step="0.05" value="${m.th ?? 0.7}"></label></div><div id="cOut"></div>`;
  $('#cM', b).value = m.m || 'pearson'; keepSel($('#cT', b), m.t);
  const go = async () => {
    Object.assign(m, { m: $('#cM', b).value, t: $('#cT', b).value, th: $('#cTh', b).value });
    const out = $('#cOut', b); out.innerHTML = '<span class="spinner"></span>'; const my = ++reqSeq;
    try { const r = await GET('/api/eda/correlation' + qs({ method: m.m, target: m.t, threshold: m.th })); if (my !== reqSeq) return; out.innerHTML = '';
      const [c, s] = analysisLayout(out); r.charts.forEach(x => chartCard(c, x));
      c.appendChild(h(`<div class="card"><h3>Strongest pairs (|r|)</h3><div class="tbl-wrap" style="max-height:340px"><table class="t"><thead><tr><th>Variable A</th><th>Variable B</th><th>r</th><th>p-value</th><th>n</th><th>Strength</th><th></th></tr></thead><tbody>${r.pairs.map((p, i) => `<tr><td>${esc(p.a)}</td><td>${esc(p.b)}</td><td class="num" style="color:${p.r > 0 ? 'var(--accent2)' : 'var(--bad)'}"><b>${fmt(p.r, 3)}</b></td><td class="num">${p.p < 0.001 ? '<0.001' : fmt(p.p, 3)}</td><td class="num">${fmtInt(p.n)}</td><td>${p.strength}</td><td><button class="btn sm" data-i="${i}">Explore →</button></td></tr>`).join('')}</tbody></table></div></div>`));
      $$('[data-i]', c).forEach(bt => bt.onclick = () => { const p = r.pairs[+bt.dataset.i]; Object.assign(edaMemo.bi, { x: p.a, y: p.b }); S.sub = 'bi'; $$('#subTabs .pill').forEach(x => x.classList.toggle('active', x.dataset.s === 'bi')); renderSub(); });
      renderInsights(s, r.insights);
    } catch (e) { if (my === reqSeq) out.innerHTML = `<div class="ins warn"><div class="ic">⚠️</div><div class="tx">${esc(e.message)}</div></div>`; }
  };
  $$('select,input', b).forEach(x => x.onchange = go); go();
}
async function subTs(b) {
  const dts = cols('datetime'), m = edaMemo.ts;
  if (!dts.length) {
    b.innerHTML = `<div class="empty"><div class="big">🕒</div><h2>No datetime column found</h2><p>Time-series analysis needs a column with a datetime type. ${(S.quality?.issues || []).filter(i => i.title.includes('looks like a date')).length ? 'The quality report found text columns that look like dates – convert them first.' : 'Convert a date column in <b>Cleaning → Data types</b>.'}</p><button class="btn primary" id="toClean">Go to cleaning</button></div>`;
    $('#toClean', b).onclick = () => switchTab('clean'); return;
  }
  b.innerHTML = `<div class="row card" style="margin-bottom:14px"><label class="f"><span>Date column</span><select id="tD">${colOpts(dts)}</select></label>
    <label class="f"><span>Measure</span><select id="tV">${colOpts(cols('numeric'), '# number of records')}</select></label>
    <label class="f"><span>Aggregation</span><select id="tA"><option>sum</option><option>mean</option><option>median</option><option>min</option><option>max</option><option>count</option></select></label>
    <label class="f"><span>Frequency</span><select id="tF"><option value="auto">Auto</option><option value="D">Daily</option><option value="W">Weekly</option><option value="M">Monthly</option><option value="Q">Quarterly</option><option value="Y">Yearly</option></select></label>
    <label class="f"><span>Split by (top 6)</span><select id="tG">${colOpts(cols('categorical', 'boolean'), '— none —')}</select></label>
    <label class="f"><span>Moving avg window</span><input type="number" id="tW" min="1" max="60" value="${m.w ?? 3}"></label></div><div id="tOut"></div>`;
  ['d', 'v', 'a', 'f', 'g'].forEach(k => { const el = $({ d: '#tD', v: '#tV', a: '#tA', f: '#tF', g: '#tG' }[k], b); if (m[k]) keepSel(el, m[k]); });
  if (!m.v && cols('numeric')[0]) $('#tV', b).value = nonId(cols('numeric'))[0] || '';
  const go = async () => {
    Object.assign(m, { d: $('#tD', b).value, v: $('#tV', b).value, a: $('#tA', b).value, f: $('#tF', b).value, g: $('#tG', b).value, w: $('#tW', b).value });
    const out = $('#tOut', b); out.innerHTML = '<span class="spinner"></span>'; const my = ++reqSeq;
    try { const r = await GET('/api/eda/timeseries' + qs({ date: m.d, value: m.v, agg: m.a, freq: m.f, group: m.g, window: m.w })); if (my !== reqSeq) return; out.innerHTML = '';
      const [c, s] = analysisLayout(out); const st = { ...r.stats }; ['start', 'end', 'peak_period', 'trough_period'].forEach(k => st[k] = String(st[k]).slice(0, 10)); c.appendChild(statGrid(st));
      r.charts.forEach(x => chartCard(c, x)); renderInsights(s, r.insights);
    } catch (e) { if (my === reqSeq) out.innerHTML = `<div class="ins warn"><div class="ic">⚠️</div><div class="tx">${esc(e.message)}</div></div>`; }
  };
  $$('select,input', b).forEach(x => x.onchange = go); go();
}

/* ============================== TAB 4: CHART BUILDER ============================== */
const CT = {
  histogram: { x: 1, y: 0, color: 1, facet: 1, agg: 1, nbins: 1, marginal: 1 }, box: { x: 1, y: 1, color: 1, facet: 1 }, violin: { x: 1, y: 1, color: 1, facet: 1 },
  scatter: { x: 1, y: 1, color: 1, size: 1, facet: 1, trend: 1, marginal: 1 }, bar: { x: 1, y: 1, color: 1, facet: 1, agg: 1, top: 1 }, line: { x: 1, y: 1, color: 1, facet: 1, agg: 1 },
  area: { x: 1, y: 1, color: 1, facet: 1, agg: 1 }, pie: { x: 1, y: 1, agg: 1, top: 1 }, density_heatmap: { x: 1, y: 1, z: 1, facet: 1, agg: 1, nbins: 1 }, ecdf: { x: 1, color: 1, facet: 1 },
  scatter_matrix: { dims: 1, color: 1 }, scatter3d: { x: 1, y: 1, z: 1, color: 1 }, corr_heatmap: {}, pivot_heatmap: { x: 1, y: 1, z: 1, agg: 1 }
};
const CT_NAMES = { histogram: 'Histogram', box: 'Box plot', violin: 'Violin plot', scatter: 'Scatter plot', bar: 'Bar chart', line: 'Line chart', area: 'Area chart', pie: 'Pie / donut', density_heatmap: 'Density heatmap', ecdf: 'ECDF', scatter_matrix: 'Pair plot (scatter matrix)', scatter3d: '3-D scatter', corr_heatmap: 'Correlation heatmap', pivot_heatmap: 'Pivot heatmap' };
async function renderCharts() {
  const box = $('#tab-charts'); if (needData(box)) return;
  const all = cols(), m = S.builder || (S.builder = { type: 'histogram' });
  box.innerHTML = `<div class="split left"><div class="card" id="bld"><h3>🎨 Build a chart</h3><div class="muted small" style="margin-bottom:10px">All charts are interactive Plotly figures and update automatically when you filter or clean the data.</div>
    <label class="f"><span>Chart type</span><select id="cType">${Object.entries(CT_NAMES).map(([k, v]) => `<option value="${k}">${v}</option>`).join('')}</select></label>
    <label class="f" data-f="x"><span>X</span><select id="cX">${colOpts(all, '—')}</select></label>
    <label class="f" data-f="y"><span>Y</span><select id="cY">${colOpts(all, '—')}</select></label>
    <label class="f" data-f="z"><span>Z / value</span><select id="cZ">${colOpts(all, '—')}</select></label>
    <label class="f" data-f="color"><span>Colour by</span><select id="cC">${colOpts(all, '—')}</select></label>
    <label class="f" data-f="size"><span>Size by</span><select id="cS">${colOpts(cols('numeric'), '—')}</select></label>
    <label class="f" data-f="facet"><span>Facet (small multiples)</span><select id="cF">${colOpts(cols('categorical', 'boolean'), '—')}</select></label>
    <label class="f" data-f="dims"><span>Dimensions (up to 8)</span><span id="dimWrap"></span></label>
    <label class="f" data-f="agg"><span>Aggregation</span><select id="cA"><option value="none">auto</option><option>count</option><option>sum</option><option>mean</option><option>median</option><option>min</option><option>max</option></select></label>
    <label class="f" data-f="marginal"><span>Marginal plot</span><select id="cMg"><option value="">none</option><option>box</option><option>violin</option><option>histogram</option><option>rug</option></select></label>
    <label class="f" data-f="nbins"><span>Bins</span><input type="number" id="cNb" min="2" max="300" placeholder="auto"></label>
    <label class="f" data-f="top"><span>Show top N categories</span><input type="number" id="cTop" min="3" max="100" value="20"></label>
    <label class="check" data-f="trend"><input type="checkbox" id="cTr"> <span>Add OLS trend line (needs statsmodels)</span></label>
    <label class="f"><span>Title (optional)</span><input type="text" id="cTitle"></label>
    <div class="row"><button class="btn primary" id="cGo">▶ Build</button><button class="btn" id="cPin">📌 Pin to gallery</button></div></div>
    <div><div id="cOut"><div class="empty"><div class="big">📊</div>Pick a chart type and columns.</div></div><div class="section-title"><h2>📌 Pinned gallery</h2><span class="muted small">pinned charts re-render whenever data or filters change</span></div><div id="pins"></div></div></div>`;
  const g = id => $(id, box); const dimMs = MultiSelect(cols('numeric'), { placeholder: 'Select numeric columns', selected: m.dims || [] }); $('#dimWrap', box).replaceWith(dimMs);
  const sels = { x: '#cX', y: '#cY', z: '#cZ', color: '#cC', size: '#cS', facet: '#cF', agg: '#cA', marginal: '#cMg' };
  g('#cType').value = m.type; Object.entries(sels).forEach(([k, id]) => keepSel(g(id), m[k]));
  const spec = () => ({ type: g('#cType').value, x: g('#cX').value, y: g('#cY').value, z: g('#cZ').value, color: g('#cC').value, size: g('#cS').value, facet: g('#cF').value, agg: g('#cA').value, marginal: g('#cMg').value, nbins: g('#cNb').value, top_n: g('#cTop').value, trendline: g('#cTr').checked, title: g('#cTitle').value, dimensions: dimMs.get() });
  const vis = () => { const t = CT[g('#cType').value] || {}; $$('[data-f]', box).forEach(el => el.classList.toggle('hidden', !t[el.dataset.f])); };
  const defaults = () => {
    const t = g('#cType').value, num = nonId(cols('numeric')), cat = cols('categorical', 'boolean'), dt = cols('datetime')[0];
    const D = { histogram: { x: num[0] }, ecdf: { x: num[0] }, box: { x: cat[0], y: num[0] }, violin: { x: cat[0], y: num[0] }, scatter: { x: num[0], y: num[1] || num[0] },
      bar: { x: cat[0], y: num[0], agg: 'mean' }, line: { x: dt || num[0], y: num[0], agg: 'sum' }, area: { x: dt || num[0], y: num[0], agg: 'sum' }, pie: { x: cat[0] },
      density_heatmap: { x: num[0], y: num[1] || num[0] }, scatter3d: { x: num[0], y: num[1], z: num[2] }, pivot_heatmap: { x: cat[0], y: cat[1] || cat[0], z: num[0], agg: 'mean' } }[t] || {};
    Object.values(sels).forEach(id => { g(id).value = id === '#cA' ? 'none' : ''; });
    Object.entries(D).forEach(([k, v]) => { if (v) g(sels[k]).value = v; });
    if (t === 'scatter_matrix') dimMs.set(num.slice(0, 5));
  };
  let seq = 0;
  const build = async () => {
    const sp = spec(); S.builder = { ...sp }; vis(); const my = ++seq; const out = g('#cOut'); out.innerHTML = '<span class="spinner"></span>';
    try { const r = await POST('/api/chart', sp); if (my !== seq) return; out.innerHTML = ''; chartCard(out, r); setTimeout(() => resizePlots(out), 60); }
    catch (e) { if (my === seq) out.innerHTML = `<div class="ins warn"><div class="ic">⚠️</div><div class="tx">${esc(e.message)}</div></div>`; }
  };
  g('#cType').onchange = () => { defaults(); vis(); build(); };
  $$('select,input', g('#bld')).forEach(el => { if (el.id !== 'cType') el.onchange = debounce(build, 200); }); dimMs.querySelector('button'); 
  g('#cGo').onclick = build;
  g('#cPin').onclick = () => { S.pins.push({ ...spec() }); drawPins(); toast('Pinned – it will stay up to date as you clean.', 'ok'); };
  async function drawPins() {
    const pb = g('#pins'); pb.innerHTML = S.pins.length ? '' : '<div class="muted">Nothing pinned yet.</div>';
    const grid = h('<div class="grid g2"></div>'); pb.appendChild(grid);
    for (const [i, p] of S.pins.entries()) { try { const r = await POST('/api/chart', p); const rm = '<button class="btn sm danger" data-rm title="Remove">✕</button>'; const card = chartCard(grid, r, rm); $('[data-rm]', card).onclick = () => { S.pins.splice(i, 1); drawPins(); }; } catch (e) { grid.appendChild(h(`<div class="ins warn"><div class="tx">Pinned chart #${i + 1}: ${esc(e.message)}</div></div>`)); } }
  }
  vis(); if (!m.x && !m.y && !m.dims) defaults(); build(); drawPins();
}

/* ============================== TAB 5: EXPORT ============================== */
async function renderExport() {
  const box = $('#tab-export'); if (needData(box)) return;
  const r = await GET('/api/export/summary');
  const row = (l, a, b, bad = true) => `<tr><td>${l}</td><td class="num">${typeof a === 'number' ? fmt(a, 2) : a}</td><td class="num">${typeof b === 'number' ? fmt(b, 2) : b}</td><td class="num ${(b < a) === bad ? 'compare-arrow' : ''}">${typeof a === 'number' && typeof b === 'number' ? (b - a >= 0 ? '+' : '') + fmt(b - a, 2) : ''}</td></tr>`;
  const dl = (k, ic, t, d) => `<a class="dl" href="/api/download/${k}"><span class="ic">${ic}</span><span><b>${t}</b><span class="muted small">${d}</span></span></a>`;
  box.innerHTML = `<div class="section-title"><h2>📦 Download your artefacts</h2></div>
    <div class="grid g3">${dl('csv', '🧾', 'Cleaned data (CSV)', 'UTF-8 with BOM – opens in Excel')}${dl('xlsx', '📗', 'Cleaned data (Excel)', 'data sheet + cleaning-log sheet')}${dl('json', '🧩', 'Cleaned data (JSON)', 'records orientation')}
    ${S.st.filters?.length ? dl('filtered_csv', '⚲', 'Filtered view (CSV)', `only the ${fmtInt(S.st.filtered_rows)} rows currently shown`) : ''}
    ${dl('log', '📜', 'Cleaning log (JSON)', 'every step with parameters & summaries')}${dl('script', '🐍', 'Python pipeline (.py)', 'reproduces your cleaning with pandas')}${dl('report', '📊', 'EDA report (HTML)', 'quality, insights & interactive Plotly charts')}
    ${dl('bundle', '🗜️', 'Everything (ZIP)', 'data + Excel + log + script + report')}</div>
    <div class="muted small" style="margin:10px 0 0">Individual charts can be saved from any chart card with <b>⬇ PNG</b> (high-resolution, light background) or <b>⬇ HTML</b> (standalone interactive file).</div>
    <div class="section-title"><h2>🔬 Before vs after</h2></div><div class="split"><div class="card"><div class="tbl-wrap"><table class="t"><thead><tr><th>Metric</th><th>Original</th><th>Cleaned</th><th>Δ</th></tr></thead><tbody>
      ${row('Rows', r.before.rows, r.after.rows, false)}${row('Columns', r.before.cols, r.after.cols, false)}${row('Missing cells', r.before.missing_cells, r.after.missing_cells)}${row('Missing %', r.before.missing_pct, r.after.missing_pct)}
      ${row('Placeholder cells', r.before.placeholder_cells, r.after.placeholder_cells)}${row('Duplicate rows', r.before.duplicate_rows, r.after.duplicate_rows)}${row('Quality score', r.quality_before, r.quality_after, false)}</tbody></table></div>
      <p class="muted small">${r.steps} cleaning step(s) applied.</p></div><div class="card"><h3>Current quality dimensions</h3>${Object.entries(r.dimensions).map(([k, v]) => `<div class="dim"><span>${k}</span><div class="bar"><i style="width:${v}%;background:linear-gradient(90deg,var(--accent),var(--accent2))"></i></div><b>${v}%</b></div>`).join('')}</div></div>
    <div class="section-title"><h2>📜 Activity log</h2></div><div id="xLog"></div>`;
  renderLog($('#xLog', box));
}

/* ============================== boot ============================== */
(async function boot() {
  try { await refreshState(); S.dirty = new Set(TABS); if (S.st.loaded) Cube.refresh(); await renderTab('data'); S.dirty.delete('data'); }
  catch (e) { fail(e); }
})();
