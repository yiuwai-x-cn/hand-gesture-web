import { CDP_URL, PREVIEW_URL } from './cdp.mjs';
const [target = CDP_URL] = process.argv.slice(2);
const ps = (await (await fetch(`${target}/json/list`)).json()).filter(p => p.type === 'page');
for (const p of ps) console.log('tab', p.id, p.url, p.title);
const p = ps.find(p => p.url.startsWith(PREVIEW_URL)) ?? ps[0];
const w = new WebSocket(p.webSocketDebuggerUrl);
await new Promise(r => w.addEventListener('open', r));
let id = 0; const cb = new Map();
w.addEventListener('message', e => { const m = JSON.parse(e.data); if (m.id) { cb.get(m.id)?.(m); cb.delete(m.id); } else if (m.method === 'Runtime.exceptionThrown') console.log('ERR', m.params.exceptionDetails.text); });
const go = (method, params = {}) => new Promise(r => { const i = ++id; cb.set(i, r); w.send(JSON.stringify({ id: i, method, params })); });
await go('Runtime.enable');
for (const exp of [
  'JSON.stringify({where:location.href,ready:document.readyState,stage:document.querySelectorAll(".air-stage").length,label:document.querySelector(".gesture-label")?.textContent,script:document.querySelector("script[type=module]")?.src,children:document.getElementById("app")?.children.length})',
  'JSON.stringify({cards:[...document.querySelectorAll(".air-card")].map(e=>[e.dataset.card,e.getBoundingClientRect().toJSON()]),objective:document.querySelector(".air-objective")?.textContent})',
  'JSON.stringify([...document.querySelectorAll(".air-card")].map(e=>[e.dataset.card,e.style.cssText,e.getBoundingClientRect().width,e.getBoundingClientRect().height,getComputedStyle(e).position,getComputedStyle(e).display,getComputedStyle(e).zIndex]))',
  'JSON.stringify({stage:document.querySelector(".air-stage").getBoundingClientRect().toJSON(), parent:document.querySelector(".air-stage").parentElement.id, trans:getComputedStyle(document.querySelector(".air-stage")).transform})',
]) {
  const r = await go('Runtime.evaluate', { expression: exp, returnByValue: true });
  console.log(r.result?.result?.value ?? JSON.stringify(r));
}
w.close();
