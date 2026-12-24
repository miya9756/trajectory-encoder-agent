/* Dependency-free, bounded display of decoded trajectory previews. */
export const LIMITS = Object.freeze({tracks: 1024, frames: 4096, samples: 262144, bytes: 8 * 1024 * 1024, header: 256 * 1024, renderSegments: 32768, edges: 16384});

function fail(message) { throw new Error(message); }
function integer(value, min, max, label) {
  if (!Number.isSafeInteger(value) || value < min || value > max) fail(`Invalid ${label}.`);
  return value;
}

export function parsePreview(buffer) {
  if (!(buffer instanceof ArrayBuffer) || buffer.byteLength < 12 || buffer.byteLength > LIMITS.bytes) fail('Preview exceeds the 8 MiB display limit or is truncated.');
  const bytes = new Uint8Array(buffer), view = new DataView(buffer);
  if (String.fromCharCode(...bytes.subarray(0, 8)) !== 'TVIEW001') fail('This is not a portable .tview preview.');
  const headerLength = integer(view.getUint32(8, true), 2, LIMITS.header, 'preview header length');
  if (12 + headerLength > buffer.byteLength) fail('Truncated preview header.');
  let meta;
  try { meta = JSON.parse(new TextDecoder('utf-8', {fatal: true}).decode(bytes.subarray(12, 12 + headerLength))); }
  catch (_) { fail('Invalid preview JSON header.'); }
  if (!meta || typeof meta !== 'object' || Array.isArray(meta) || !Array.isArray(meta.shape) || meta.shape.length !== 3) fail('Invalid preview shape.');
  const [n, frames, dimensions] = meta.shape;
  integer(n, 1, LIMITS.tracks, 'track count'); integer(frames, 1, LIMITS.frames, 'frame count'); integer(dimensions, 2, 3, 'dimension count');
  if (n * frames > LIMITS.samples) fail('Preview exceeds the 262,144-position display limit.');
  const sourceShape = meta.source_shape;
  if (!Array.isArray(sourceShape) || sourceShape.length !== 3) fail('Missing original field shape.');
  integer(sourceShape[0], n, Number.MAX_SAFE_INTEGER, 'source track count');
  if (sourceShape[1] !== frames || sourceShape[2] !== dimensions) fail('Preview and source dimensions disagree.');
  if (![1, 2].includes(meta.v) || !['float32', 'float64'].includes(meta.source_dtype)) fail('Unsupported preview version or source dtype.');
  // Version 2 may carry labels of the tracks and mesh edges among them.
  const hasLabels = meta.v === 2 && meta.labels === true;
  const edgeCount = meta.v === 2 ? integer(meta.edges ?? 0, 0, LIMITS.edges, 'edge count') : 0;
  const ids = meta.original_ids;
  const rowStart = integer(meta.packet_row_start, 0, Number.MAX_SAFE_INTEGER, 'packet row start');
  const rowStop = integer(meta.packet_row_stop, rowStart + n, Number.MAX_SAFE_INTEGER, 'packet row stop');
  if (rowStop - rowStart !== sourceShape[0]) fail('Packet rows and source shape disagree.');
  if (!Array.isArray(ids) || ids.length !== n || new Set(ids).size !== n || ids.some(id => !Number.isSafeInteger(id) || id < rowStart || id >= rowStop)) fail('Invalid original track identities.');
  const samples = n * frames;
  const expected = 12 + headerLength + frames * 8 + samples * dimensions * 4 + samples * 2 + n + (hasLabels ? n * 4 : 0) + edgeCount * 8;
  if (buffer.byteLength !== expected) fail('Preview payload length does not match its shape.');
  let cursor = 12 + headerLength;
  const times = new Float64Array(frames);
  for (let t = 0; t < frames; t++, cursor += 8) {
    times[t] = view.getFloat64(cursor, true);
    if (!Number.isFinite(times[t]) || (t && times[t] <= times[t - 1])) fail('Timestamps must be finite and strictly increasing.');
  }
  const positions = new Float32Array(samples * dimensions);
  for (let k = 0; k < positions.length; k++, cursor += 4) positions[k] = view.getFloat32(cursor, true);
  const valid = bytes.slice(cursor, cursor += samples);
  const sourceValid = bytes.slice(cursor, cursor += samples);
  const retained = bytes.slice(cursor, cursor += n);
  const labels = hasLabels ? new Int32Array(n) : null;
  if (labels) for (let i = 0; i < n; i++, cursor += 4) labels[i] = view.getInt32(cursor, true);
  const edges = new Uint32Array(edgeCount * 2);
  for (let k = 0; k < edges.length; k++, cursor += 4) {
    edges[k] = view.getUint32(cursor, true);
    if (edges[k] >= n || (k % 2 && edges[k] === edges[k - 1])) fail('Invalid mesh edge.');
  }
  for (let i = 0; i < n; i++) {
    if (retained[i] > 1) fail('Invalid retained-track mask.');
    for (let t = 0; t < frames; t++) {
      const k = i * frames + t;
      if (valid[k] > 1 || sourceValid[k] > 1 || (valid[k] && (!sourceValid[k] || !retained[i]))) fail('Preview visibility and retained identities disagree.');
      if (valid[k]) for (let d = 0; d < dimensions; d++) if (!Number.isFinite(positions[k * dimensions + d])) fail('Visible preview coordinates must be finite.');
    }
  }
  return {meta, n, frames, dimensions, times, positions, valid, sourceValid, retained, ids, labels, edges};
}

export function frameAtTime(times, time) {
  if (!times.length || !Number.isFinite(time)) return 0;
  let lo = 0, hi = times.length;
  while (lo < hi) { const mid = (lo + hi) >>> 1; if (times[mid] <= time) lo = mid + 1; else hi = mid; }
  return Math.max(0, Math.min(times.length - 1, lo - 1));
}

export function trackColor(id, alpha = 1) {
  // Identity determines color, regardless of preview sampling or packet order.
  const hue = ((Math.imul(id ^ (id >>> 16), 0x45d9f3b) >>> 0) * 0.61803398875) % 360;
  return `hsla(${hue.toFixed(1)},72%,69%,${alpha})`;
}

export function previewBounds(preview) {
  const {n, frames, dimensions, valid, positions} = preview;
  const min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity];
  let count = 0;
  for (let k = 0; k < n * frames; k++) if (valid[k]) {
    count++;
    for (let d = 0; d < 3; d++) {
      const value = d < dimensions ? positions[k * dimensions + d] : 0;
      min[d] = Math.min(min[d], value); max[d] = Math.max(max[d], value);
    }
  }
  if (!count) return {center: [0, 0, 0], radius: 1, empty: true};
  const center = min.map((v, d) => v / 2 + max[d] / 2);
  const extent = Math.max(...max.map((v, d) => v - min[d]));
  return {center, radius: Math.max(extent * .65, Number.EPSILON * Math.max(1, ...center.map(Math.abs)) * 16), empty: false};
}

export function projectedPoint(point, camera, width, height) {
  const dx = (point[0] - camera.center[0]) / camera.radius;
  const dy = (point[1] - camera.center[1]) / camera.radius;
  const dz = ((point[2] || 0) - camera.center[2]) / camera.radius;
  const cy = Math.cos(camera.yaw), sy = Math.sin(camera.yaw), cp = Math.cos(camera.pitch), sp = Math.sin(camera.pitch);
  const x = cy * dx + sy * dz, z = -sy * dx + cy * dz;
  const y = cp * dy - sp * z;
  const scale = Math.min(width, height) * .4 * camera.zoom;
  return [width / 2 + camera.pan[0] + x * scale, height / 2 + camera.pan[1] - y * scale, sp * dy + cp * z];
}

export function formatBytes(value) {
  if (!Number.isFinite(value)) return '—';
  const units = ['B', 'KiB', 'MiB', 'GiB', 'TiB']; let u = 0;
  while (value >= 1024 && u < units.length - 1) { value /= 1024; u++; }
  return `${value.toLocaleString(undefined, {maximumFractionDigits: u ? 2 : 0})} ${units[u]}`;
}

// A page that embeds the player names ?embed=1: the view and its playback bar
// only, playing once loaded unless the reader asks for reduced motion, the
// whole sequence in `seconds` (1 to 120, 12 by default) whatever its time unit.
export function embedOptions(search) {
  const query = new URLSearchParams(search);
  if (query.get('embed') !== '1') return null;
  const seconds = Number(query.get('seconds') ?? 12);
  return {seconds: Number.isFinite(seconds) && seconds >= 1 && seconds <= 120 ? seconds : 12};
}

export function embeddedPreviewBuffer(text) {
  if (typeof text !== 'string' || text.length > Math.ceil(LIMITS.bytes * 4 / 3) + 1024) fail('Embedded preview exceeds the display limit.');
  const encoded = text.replace(/\s/g, '');
  if (!/^[A-Za-z0-9+/]*={0,2}$/.test(encoded)) fail('Invalid embedded preview encoding.');
  let binary;
  try { binary = atob(encoded); } catch (_) { fail('Invalid embedded preview encoding.'); }
  if (binary.length > LIMITS.bytes) fail('Embedded preview exceeds the display limit.');
  return Uint8Array.from(binary, character => character.charCodeAt(0)).buffer;
}

function startPlayer() {
  const $ = id => document.getElementById(id);
  const els = Object.fromEntries(['archive','packet','packet-count','file','open-file','refresh','max-tracks','connection','scene','canvas-wrap','empty-state','busy','status','view-name','dimension-badge','stat-bytes','stat-tracks','stat-shape','stat-epsilon','stat-codec','stat-coverage','window-note','trail','trail-value','point-size','point-value','show-grid','loop','reset-camera','play','timeline','speed','time-current','frame-current','time-first','time-last','render-note','view-corner'].map(id => [id, $(id)]));
  const canvas = els.scene, ctx = canvas.getContext('2d', {alpha: false});
  const state = {archive: null, preview: null, frame: 0, clock: 0, playing: false, playRaf: 0, mode: 'both', offline: false, hosted: false, camera: null, request: null, requestId: 0, renderQueued: false, lastTick: 0, lastDraw: 0, pointer: null, width: 1, height: 1, colors: []};
  const number = x => Number.isFinite(x) ? x.toLocaleString(undefined, {maximumSignificantDigits: 7}) : '—';
  const status = (message, error = false) => { els.status.textContent = message; els.status.classList.toggle('error', error); };
  const setBusy = busy => { els.busy.hidden = !busy; };

  function scheduleDraw() {
    if (state.renderQueued) return;
    state.renderQueued = true;
    requestAnimationFrame(() => { state.renderQueued = false; draw(); });
  }

  function resize() {
    const rect = canvas.getBoundingClientRect();
    const ratio = Math.min(window.devicePixelRatio || 1, 2, 4096 / Math.max(1, rect.width), 2160 / Math.max(1, rect.height));
    state.width = rect.width; state.height = rect.height;
    canvas.width = Math.max(1, Math.round(rect.width * ratio)); canvas.height = Math.max(1, Math.round(rect.height * ratio));
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0); scheduleDraw();
  }

  function resetCamera() {
    const bounds = state.preview ? previewBounds(state.preview) : {center:[0,0,0],radius:1};
    state.camera = {center: bounds.center, radius: bounds.radius, yaw: state.preview?.dimensions === 3 ? -.55 : 0, pitch: state.preview?.dimensions === 3 ? .35 : 0, pan: [0,0], zoom: 1};
    scheduleDraw();
  }

  function project(x, y, z) { return projectedPoint([x,y,z], state.camera, state.width, state.height); }
  function pointAt(i, t) {
    const p = state.preview, k = (i * p.frames + t) * p.dimensions;
    return project(p.positions[k], p.positions[k + 1], p.dimensions === 3 ? p.positions[k + 2] : 0);
  }
  function line(a, b) { ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); }

  function drawGrid() {
    const c = state.camera.center, r = state.camera.radius;
    ctx.strokeStyle = '#61758a20'; ctx.lineWidth = 1; ctx.beginPath();
    for (let i = -5; i <= 5; i++) {
      const f = i / 5;
      if (state.preview?.dimensions === 3) {
        line(project(c[0] - r, c[1] - r * .75, c[2] + f*r), project(c[0] + r, c[1] - r * .75, c[2] + f*r));
        line(project(c[0] + f*r, c[1] - r * .75, c[2] - r), project(c[0] + f*r, c[1] - r * .75, c[2] + r));
      } else {
        line(project(c[0] - r, c[1] + f*r, 0), project(c[0] + r, c[1] + f*r, 0));
        line(project(c[0] + f*r, c[1] - r, 0), project(c[0] + f*r, c[1] + r, 0));
      }
    }
    ctx.stroke();
  }

  function draw() {
    const {width, height, preview: p} = state;
    ctx.fillStyle = '#0d1722'; ctx.fillRect(0, 0, width, height);
    if (!p || !state.camera) return;
    if (els['show-grid'].checked) drawGrid();
    const requestedTrail = Number(els.trail.value), trail = Math.min(requestedTrail, Math.max(0, Math.floor(LIMITS.renderSegments / p.n)));
    const first = Math.max(0, state.frame - trail), f = state.frame;
    if (state.mode !== 'points' && trail) {
      ctx.lineWidth = 1.1;
      for (let i = 0; i < p.n; i++) {
        ctx.beginPath(); ctx.strokeStyle = state.colors[i].trail;
        let connected = false;
        for (let t = first; t <= f; t++) {
          if (!p.valid[i * p.frames + t]) { connected = false; continue; }
          const q = pointAt(i, t);
          if (connected) ctx.lineTo(q[0], q[1]); else ctx.moveTo(q[0], q[1]);
          connected = true;
        }
        ctx.stroke();
      }
    }
    if (p.edges.length && state.mode !== 'paths') {
      // Mesh edges whose two ends are both in the preview and visible in this frame.
      ctx.lineWidth = .7; ctx.strokeStyle = 'rgba(190,206,222,.34)'; ctx.beginPath();
      for (let e = 0; e < p.edges.length; e += 2) {
        const a = p.edges[e], b = p.edges[e + 1];
        if (p.valid[a * p.frames + f] && p.valid[b * p.frames + f]) line(pointAt(a, f), pointAt(b, f));
      }
      ctx.stroke();
    }
    let visible = 0;
    for (let i = 0; i < p.n; i++) if (p.valid[i * p.frames + f]) {
      visible++;
      if (state.mode !== 'paths') {
        const q = pointAt(i, f); ctx.fillStyle = state.colors[i].point; ctx.beginPath(); ctx.arc(q[0], q[1], Number(els['point-size'].value), 0, Math.PI * 2); ctx.fill();
      }
    }
    els['render-note'].textContent = `${visible.toLocaleString()} visible / ${p.n.toLocaleString()} displayed tracks · ${trail} sample trails${trail < requestedTrail ? ' (render cap)' : ''}${p.edges.length ? ` · ${(p.edges.length / 2).toLocaleString()} mesh edges` : ''} · colors follow ${p.labels ? 'labels' : 'original IDs'}`;
  }

  function setFrame(frame, updateClock = true) {
    if (!state.preview) return;
    state.frame = Math.max(0, Math.min(state.preview.frames - 1, Math.round(frame)));
    if (updateClock) state.clock = state.preview.times[state.frame];
    els.timeline.value = state.frame;
    els['time-current'].textContent = `t = ${number(state.preview.times[state.frame])}`;
    els['frame-current'].textContent = `sample ${state.frame + 1} / ${state.preview.frames}`;
    scheduleDraw();
  }

  function setPlaying(value) {
    cancelAnimationFrame(state.playRaf);
    state.playing = Boolean(value && state.preview && state.preview.frames > 1);
    els.play.textContent = state.playing ? 'Ⅱ' : '▶'; els.play.setAttribute('aria-label', state.playing ? 'Pause' : 'Play');
    state.lastTick = 0;
    if (state.playing) state.playRaf = requestAnimationFrame(tick);
  }

  function tick(now) {
    if (!state.playing || !state.preview) return;
    if (state.lastTick) state.clock += Math.min((now - state.lastTick) / 1000, .2) * Number(els.speed.value);
    state.lastTick = now;
    const times = state.preview.times, end = times[times.length - 1];
    if (state.clock > end) {
      if (els.loop.checked) state.clock = times[0] + (state.clock - times[0]) % (end - times[0]);
      else { setFrame(times.length - 1); setPlaying(false); return; }
    }
    if (now - state.lastDraw >= 1000 / 30) {
      state.lastDraw = now; const f = frameAtTime(times, state.clock);
      if (f !== state.frame) setFrame(f, false);
    }
    state.playRaf = requestAnimationFrame(tick);
  }

  function archiveShape(a) { return a?.shape || a?.source_shape; }
  function updateInfo() {
    const p = state.preview, m = p?.meta || {}, a = state.archive || m.archive || {};
    const shape = archiveShape(a) || m.source_shape;
    els['view-name'].textContent = a.name || m.archive_name || 'Portable trajectory preview';
    els['dimension-badge'].textContent = p ? `${p.dimensions}D · ORIGINAL TIMES` : '2D / 3D';
    els['stat-bytes'].textContent = formatBytes(a.bytes ?? m.archive_bytes);
    els['stat-tracks'].textContent = shape ? `${shape[0].toLocaleString()} / ${p ? p.n.toLocaleString() : '—'}` : '—';
    els['stat-shape'].textContent = p ? `${p.frames.toLocaleString()} × ${p.dimensions}D` : '—';
    els['stat-epsilon'].textContent = number(m.epsilon ?? a.epsilon);
    els['stat-codec'].textContent = m.codec || m.method || a.codec || a.method || '—';
    if (p) {
      const sourceSamples = p.sourceValid.reduce((sum, v) => sum + v, 0), keptSamples = p.valid.reduce((sum, v) => sum + v, 0);
      const nonempty = p.retained.reduce((sum, _, i) => sum + (p.sourceValid.subarray(i * p.frames, (i + 1) * p.frames).some(Boolean) ? 1 : 0), 0);
      const keptTracks = p.retained.reduce((sum, v, i) => sum + (v && p.sourceValid.subarray(i * p.frames, (i + 1) * p.frames).some(Boolean) ? 1 : 0), 0);
      els['stat-coverage'].textContent = `${nonempty ? (100*keptTracks/nonempty).toFixed(1) : '100.0'}% tracks · ${sourceSamples ? (100*keptSamples/sourceSamples).toFixed(1) : '100.0'}% samples`;
      els['stat-coverage'].title = 'Coverage within the displayed window; original nonempty tracks and visible samples are counted separately.';
      const extra = m.extra_float32_max_error;
      const packetTracks = m.source_shape?.[0] ?? p.n;
      const limit = p.n < packetTracks ? ` Uniform sample: ${p.n} of ${packetTracks} packet tracks.` : '';
      els['window-note'].textContent = `Window: packet ${Number(m.packet_index ?? 0) + 1}${a.packet_count ? ` of ${a.packet_count}` : ''}.${limit} Original IDs retained; coverage above is for this window. ${m.source_dtype || 'Source'} → float32 display${Number.isFinite(extra) ? ` adds at most ${number(extra)} position error` : ''}. Codec accuracy is measured before this display conversion.`;
      els['view-corner'].textContent = p.dimensions === 3 ? 'Drag to orbit · Shift + drag to pan · Scroll to zoom' : 'Drag to pan · Scroll to zoom';
      document.querySelector('.axis-z').hidden = p.dimensions !== 3;
    }
  }

  function playEmbedded({seconds}) {
    const times = state.preview.times, span = times[times.length - 1] - times[0];
    if (!(span > 0)) return;
    const option = new Option(`${Number((span / seconds).toPrecision(2))}×`, String(span / seconds), true, true);
    els.speed.append(option); els.speed.value = option.value;
    if (!matchMedia('(prefers-reduced-motion: reduce)').matches) setPlaying(true);
  }
  function applyPreview(preview, offline = false) {
    setPlaying(false); state.preview = preview; state.offline = offline;
    state.colors = preview.ids.map((id, i) => { const key = preview.labels ? preview.labels[i] : id; return {point:trackColor(key),trail:trackColor(key,.5)}; });
    els['empty-state'].hidden = true; els.play.disabled = preview.frames < 2; els.timeline.disabled = false;
    els.timeline.max = preview.frames - 1; els['time-first'].textContent = number(preview.times[0]); els['time-last'].textContent = number(preview.times.at(-1));
    if (offline) { state.archive = preview.meta.archive || null; els.packet.value = Number(preview.meta.packet_index ?? 0) + 1; els.packet.disabled = true; els['packet-count'].textContent = '(preview)'; }
    updateInfo(); resetCamera(); setFrame(0);
    status(`Loaded ${preview.n.toLocaleString()} tracks and ${preview.frames.toLocaleString()} original timestamps. ${offline ? 'Portable preview: no server required.' : 'One packet is held in browser memory.'}`);
  }

  async function request(url, options = {}) {
    const response = await fetch(url, options);
    if (!response.ok) {
      let message = `${response.status} ${response.statusText}`;
      try { const body = await response.json(); message = body.error || body.message || message; } catch (_) {}
      fail(message);
    }
    return response;
  }
  async function previewBuffer(response) {
    if (Number(response.headers.get('content-length')) > LIMITS.bytes) fail('Server preview exceeds the browser display limit.');
    const reader = response.body.getReader(), parts = []; let total = 0;
    try {
      while (true) {
        const {done,value} = await reader.read(); if (done) break;
        total += value.byteLength;
        if (total > LIMITS.bytes) { await reader.cancel(); fail('Server preview exceeds the browser display limit.'); }
        parts.push(value);
      }
    } finally { reader.releaseLock(); }
    const buffer = new Uint8Array(total); let at = 0;
    for (const part of parts) { buffer.set(part,at); at += part.byteLength; }
    return buffer.buffer;
  }
  function beginLoad() {
    state.request?.abort(); state.request = new AbortController(); state.requestId++;
    setPlaying(false); setBusy(true); return {id:state.requestId,signal:state.request.signal};
  }
  function completeLoad(id) { if (id === state.requestId) setBusy(false); }
  function loadError(error, id) { if (id === state.requestId && error.name !== 'AbortError') status(error.message, true); }

  async function loadPacket() {
    if (!state.archive?.id) return;
    const {id,signal} = beginLoad();
    try {
      const packetIndex = integer(Number(els.packet.value), 1, state.archive.packet_count, 'packet number') - 1;
      const response = await request(`/api/archives/${encodeURIComponent(state.archive.id)}/packets/${packetIndex}?max_tracks=${els['max-tracks'].value}`, {signal});
      const preview = parsePreview(await previewBuffer(response));
      if (id === state.requestId) applyPreview(preview);
    } catch (error) { loadError(error,id); } finally { completeLoad(id); }
  }

  async function loadArchive(archiveId) {
    const {id,signal} = beginLoad();
    try {
      const data = await (await request(`/api/archives/${encodeURIComponent(archiveId)}`, {signal})).json();
      if (id !== state.requestId) return;
      state.archive = data.archive || data;
      const packets = data.packets || state.archive.packets || [];
      const count = integer(state.archive.packet_count ?? packets.length, 1, 1000000, 'packet count');
      els.packet.value = 1; els.packet.max = count; els.packet.disabled = false;
      els['packet-count'].textContent = `/ ${count.toLocaleString()}`;
      await loadPacket();
    } catch (error) { loadError(error,id); } finally { completeLoad(id); }
  }

  async function refreshArchives(selectId = null, autoLoad = true) {
    const revision = state.requestId;
    try {
      const data = await (await request('/api/archives')).json();
      if (!Array.isArray(data.archives) || data.archives.length > 10000) fail('Invalid archive list.');
      const previous = selectId || els.archive.value; els.archive.innerHTML = ''; els.archive.add(new Option(data.archives.length ? 'Choose an archive…' : 'No .trc archives found', ''));
      for (const archive of data.archives) els.archive.add(new Option(`${archive.name} · ${formatBytes(archive.bytes)}`, archive.id));
      els.connection.textContent = `Local decoder connected. One packet per request. Uploads ≤256 MiB; portable previews ≤8 MiB.${data.truncated ? ` Showing ${data.archives.length} directory entries; use Open file for other archives, or choose a narrower server directory.` : ' Larger archives open from its directory.'}`;
      if (data.archives.some(a => a.id === previous)) els.archive.value = previous;
      else if (data.archives.length === 1) els.archive.value = data.archives[0].id;
      if (autoLoad && revision === state.requestId && els.archive.value) await loadArchive(els.archive.value);
    } catch (_) {
      els.archive.innerHTML = '';
      if (state.hosted) {
        // A page opened with ?preview= and no decoder behind it: a preview hosted as a static file.
        els.archive.add(new Option('Hosted preview', ''));
        els.connection.textContent = 'Hosted preview: an archive decoded by the Python decoder and exported for display. Native .trc archives open in the player on your own machine (trajectory player serve). Your own .tview previews ≤8 MiB open here.';
        document.getElementById('mode-label').textContent = 'HOSTED PREVIEW';
      } else {
        els.archive.add(new Option('Offline · open a .tview preview', ''));
        els.connection.textContent = 'Offline: open a .tview preview ≤8 MiB. Native .trc requires python -m trajectory_agent.player serve --archive-dir PATH. Upload limit: 256 MiB.';
      }
    }
  }

  els['open-file'].addEventListener('click', () => els.file.click());
  els.file.addEventListener('change', async () => {
    const file = els.file.files[0]; if (!file) return;
    const {id,signal} = beginLoad();
    try {
      if (file.name.toLowerCase().endsWith('.tview')) {
        if (file.size > LIMITS.bytes) fail('Portable previews must fit the 8 MiB display limit.');
        const preview = parsePreview(await file.arrayBuffer());
        if (id === state.requestId) { applyPreview(preview,true); els.archive.value = ''; }
      } else if (file.name.toLowerCase().endsWith('.trc')) {
        if (file.size > 256 * 1024 * 1024) fail('For archives larger than 256 MiB, place the file in the server archive directory instead of uploading it.');
        const data = await (await request(`/api/open?name=${encodeURIComponent(file.name)}`, {method:'POST',body:file,headers:{'Content-Type':'application/octet-stream'},signal})).json();
        if (id === state.requestId) await refreshArchives(data.archive?.id || data.id);
      } else fail('Choose a native .trc archive or portable .tview preview.');
    } catch (error) { loadError(error,id); } finally { completeLoad(id); els.file.value = ''; }
  });
  els.archive.addEventListener('change', () => { if (els.archive.value) loadArchive(els.archive.value); });
  els.packet.addEventListener('change', loadPacket); els['max-tracks'].addEventListener('change', () => { if (!state.offline) loadPacket(); });
  els.refresh.addEventListener('click', () => refreshArchives());
  els.play.addEventListener('click', () => { if (!state.playing && state.preview && state.frame === state.preview.frames - 1) setFrame(0); setPlaying(!state.playing); });
  els.timeline.addEventListener('input', () => { setPlaying(false); setFrame(Number(els.timeline.value)); });
  els.trail.addEventListener('input', () => { els['trail-value'].textContent = `${els.trail.value} samples`; scheduleDraw(); });
  els['point-size'].addEventListener('input', () => { els['point-value'].textContent = `${Number(els['point-size'].value).toFixed(1)} px`; scheduleDraw(); });
  els['show-grid'].addEventListener('change', scheduleDraw); els['reset-camera'].addEventListener('click', resetCamera);
  for (const button of document.querySelectorAll('[data-mode]')) button.addEventListener('click', () => {
    state.mode = button.dataset.mode;
    for (const b of document.querySelectorAll('[data-mode]')) { b.classList.toggle('active', b === button); b.setAttribute('aria-pressed', String(b === button)); }
    scheduleDraw();
  });
  canvas.addEventListener('wheel', event => { event.preventDefault(); if (state.camera) { state.camera.zoom = Math.min(100, Math.max(.02,state.camera.zoom * Math.exp(-Math.max(-100,Math.min(100,event.deltaY)) * .0015))); scheduleDraw(); } }, {passive:false});
  canvas.addEventListener('pointerdown', event => { if (!state.preview) return; canvas.setPointerCapture(event.pointerId); state.pointer = {id:event.pointerId,x:event.clientX,y:event.clientY,pan:event.shiftKey || event.button === 1 || state.preview.dimensions === 2}; });
  canvas.addEventListener('pointermove', event => {
    const p = state.pointer; if (!p || p.id !== event.pointerId) return;
    const dx = event.clientX-p.x, dy = event.clientY-p.y; p.x = event.clientX; p.y = event.clientY;
    if (p.pan || event.shiftKey) { state.camera.pan[0] += dx; state.camera.pan[1] += dy; }
    else { state.camera.yaw += dx*.008; state.camera.pitch = Math.max(-Math.PI/2+.01,Math.min(Math.PI/2-.01,state.camera.pitch+dy*.008)); }
    scheduleDraw();
  });
  for (const name of ['pointerup','pointercancel','lostpointercapture']) canvas.addEventListener(name, () => { state.pointer = null; });
  canvas.addEventListener('dblclick',resetCamera);
  canvas.addEventListener('keydown', event => {
    if (event.code === 'Space') { event.preventDefault(); setPlaying(!state.playing); }
    if (event.code === 'ArrowRight' || event.code === 'ArrowLeft') { event.preventDefault(); setPlaying(false); setFrame(state.frame + (event.code === 'ArrowRight' ? 1 : -1)); }
    if (event.code === 'KeyR') resetCamera();
  });
  document.addEventListener('visibilitychange', () => { if (document.hidden) setPlaying(false); });
  new ResizeObserver(resize).observe(els['canvas-wrap']);
  resetCamera(); resize();
  const previewUrl = new URLSearchParams(location.search).get('preview');
  state.hosted = Boolean(previewUrl);
  const embed = embedOptions(location.search);
  if (embed) document.body.classList.add('embed');
  const embedded = document.getElementById('trajectory-demo');
  let embeddedLoaded = false;
  if (embedded && !previewUrl) {
    try {
      applyPreview(parsePreview(embeddedPreviewBuffer(embedded.textContent)),true);
      status('Synthetic demo · portable preview. Open your own .tview file, or use the local server for native .trc archives.');
      embeddedLoaded = true;
    } catch (error) { status(error.message,true); }
  }
  if (previewUrl) {
    const url = new URL(previewUrl,location.href);
    if (url.origin !== location.origin) status('Only same-origin portable preview URLs are accepted.',true);
    else {
      const {id,signal} = beginLoad();
      request(url.href,{signal}).then(previewBuffer).then(b => { if (id === state.requestId) { applyPreview(parsePreview(b),true); if (embed) playEmbedded(embed); } }).catch(e => loadError(e,id)).finally(() => completeLoad(id));
    }
  }
  // An embedded view has no archive list to fill and no local decoder to look for.
  if (!embed) refreshArchives(null, !previewUrl && !embeddedLoaded);
}

if (typeof document !== 'undefined') startPlayer();
