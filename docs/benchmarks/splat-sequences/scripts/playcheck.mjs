// Plays each URL in headless Chrome (hardware WebGL2) and prints teaViewer.stats() after 10 s of steady playback.
// Usage: node playcheck.mjs PORT URL...
const [port, ...urls] = process.argv.slice(2);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let targets;
for (let i = 0; i < 50; i++) { try { targets = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json(); break; } catch { await sleep(200); } }
const page = targets.find((t) => t.type === 'page');
const ws = new WebSocket(page.webSocketDebuggerUrl);
await new Promise((r) => ws.addEventListener('open', r, { once: true }));
let id = 0; const pending = new Map();
ws.addEventListener('message', (e) => { const m = JSON.parse(e.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); } });
const send = (method, params = {}) => new Promise((r) => { const i = ++id; pending.set(i, r); ws.send(JSON.stringify({ id: i, method, params })); });
const evaluate = async (expr) => { const m = await send('Runtime.evaluate', { expression: expr, awaitPromise: true, returnByValue: true }); if (m.result?.exceptionDetails) throw new Error(JSON.stringify(m.result.exceptionDetails).slice(0, 400)); return m.result.result.value; };
await send('Emulation.setDeviceMetricsOverride', { width: 1200, height: 900, deviceScaleFactor: 1, mobile: false });
for (const url of urls) {
  await send('Page.navigate', { url });
  await sleep(1500);
  const out = await evaluate(`(async () => {
    const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
    const ready = () => { try { return window.teaViewer && teaViewer.stats().prerolled; } catch { return false; } };
    for (let i = 0; i < 1200 && !ready(); i++) await sleep(100);
    if (!window.teaViewer) return { error: 'no viewer' };
    await sleep(2000); teaViewer.player.resetStats(); await sleep(10000);
    const s = teaViewer.stats();
    const share = s.blocks.map((b) => b.share);
    return { name: new URLSearchParams(location.search).get('name'), rows: s.rows, moving: s.moving, prerollMs: s.prerollMs, shownFps: s.shownFps, tickMsP50: s.tickMsP50, tickMsP95: s.tickMsP95,
      evalMsP50: s.evalMsP50, evalMsP95: s.evalMsP95, sortMsP50: s.sortMsP50, sortMsP95: s.sortMsP95, stalls: s.stalls, lateFrames: s.lateFrames, blockShareMax: Math.max(...share), blockShareMin: Math.min(...share), error: s.error };
  })()`);
  console.log(JSON.stringify(out));
}
ws.close();
