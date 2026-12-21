import { mkdir, writeFile } from 'node:fs/promises';
import { dirname } from 'node:path';

export const PREVIEW_URL = process.env.QA_PREVIEW_URL ?? 'http://127.0.0.1:4173';
export const CDP_URL = process.env.QA_CDP_URL ?? 'http://127.0.0.1:9255';

/** Local, loopback-only browser runner for our own preview. No Playwright dependency. */
export async function launchPage(endpoint = PREVIEW_URL, target = CDP_URL) {
  const pages = await (await fetch(`${target}/json/list`)).json();
  const page = await (await fetch(`${target}/json/new?about:blank`, { method: 'PUT' })).json();
  const ws = new WebSocket(page.webSocketDebuggerUrl);
  await new Promise((resolve, reject) => { ws.addEventListener('open', resolve, { once: true }); ws.addEventListener('error', reject, { once: true }); });
  let id = 0;
  const calls = new Map(), errors = [], downloads = [];
  ws.addEventListener('message', e => {
    const d = JSON.parse(e.data);
    if (d.id) { const p = calls.get(d.id); calls.delete(d.id); if (d.error) p?.reject(new Error(d.error.message)); else p?.resolve(d.result); }
    else if (d.method === 'Runtime.exceptionThrown') errors.push(d.params.exceptionDetails.exception?.description ?? d.params.exceptionDetails.text);
    else if (d.method === 'Runtime.consoleAPICalled' && d.params.type === 'error') errors.push(d.params.args.map(a => a.value ?? a.description).join(' '));
    else if (d.method === 'Browser.downloadWillBegin') downloads.push({ id: d.params.guid, name: d.params.suggestedFilename });
    else if (d.method === 'Browser.downloadProgress' && d.params.state === 'completed') { const q = downloads.find(o => o.id === d.params.guid); if (q) q.done = true; }
  });
  const send = (method, params = {}) => new Promise((resolve, reject) => { const n = ++id; calls.set(n, { resolve, reject }); ws.send(JSON.stringify({ id: n, method, params })); });
  await send('Runtime.enable');
  await send('Page.enable');
  await send('DOM.enable');
  await send('Log.enable');
  await send('Network.enable');
  await send('Network.setCacheDisabled', { cacheDisabled: true });
  const pause = ms => new Promise(r => setTimeout(r, ms));
  const js = async expression => { const r = await send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true, userGesture: true }); if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description ?? r.exceptionDetails.text); return r.result.value; };
  const wait = async (expression, limit = 2200) => { const t = Date.now(); while (Date.now() - t < limit) { if (await js(expression)) return; await pause(25); } throw new Error(`Timed out: ${expression}`); };
  await send('Page.navigate', { url: endpoint });
  let loaded = false;
  for (let i = 0; i < 200; i++) {
    const r = await send('Runtime.evaluate', { expression: 'JSON.stringify({href:location.href,ready:document.readyState,mount:!!document.querySelector(".air-stage"),fps:document.getElementById("telem-fps")?.textContent})', returnByValue: true });
    try { const pageState = JSON.parse(r.result.value); if (pageState.href.startsWith(endpoint) && pageState.ready === 'complete' && pageState.mount) { loaded = true; break; } } catch {}
    await pause(55);
  }
  if (!loaded) { console.log('Runtime issues:', errors); throw new Error('Preview did not finish mounting: ' + JSON.stringify(await js('({href:location.href,ready:document.readyState})'))); }
  const point = async (x, y, durationMs = 0, from = null) => {
    if (from) await send('Input.dispatchMouseEvent', { type: 'mouseMoved', x: from[0], y: from[1] });
    await send('Input.dispatchMouseEvent', { type: 'mouseMoved', x, y, button: durationMs ? 'left' : 'none', buttons: durationMs ? 1 : 0, pointerType: 'mouse' });
    if (durationMs) { await pause(durationMs); await send('Input.dispatchMouseEvent', { type: 'mouseReleased', x, y, button: 'left', buttons: 0, clickCount: 1 }); } else await pause(40);
  };
  const click = async (x, y) => { await send('Input.dispatchMouseEvent', { type: 'mousePressed', x, y, button: 'left', buttons: 1, clickCount: 1 }); await pause(20); await send('Input.dispatchMouseEvent', { type: 'mouseReleased', x, y, button: 'left', buttons: 0, clickCount: 1 }); };
  const key = async (key, code, down = true, modifiers = 0, text) => send('Input.dispatchKeyEvent', { type: down ? (text ? 'keyDown' : 'rawKeyDown') : 'keyUp', key, code, modifiers, ...(text ? { text } : {}) });
  const viewport = async (w, h, mobile = false) => { await send('Emulation.setDeviceMetricsOverride', { width: w, height: h, deviceScaleFactor: 1, mobile }); await pause(250); };
  const screenshot = async (out, full = false) => { const r = await send('Page.captureScreenshot', { format: 'png', captureBeyondViewport: false, ...(full ? { clip: await js('({x:0,y:0,width:innerWidth,height:innerHeight,scale:1})') } : {}) }); await mkdir(dirname(out), { recursive: true }); await writeFile(out, Buffer.from(r.data, 'base64')); };
  const close = () => ws.close();
  return { endpoint, send, js, wait, pause, point, click, errors, downloads, viewport, screenshot, close };
}
