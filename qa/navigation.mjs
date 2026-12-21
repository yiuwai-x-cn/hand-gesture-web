import { launchPage, PREVIEW_URL } from './cdp.mjs';

/** Smoke-check the built bundle: no runtime errors, stage mounted, core HUD present. */
const b = await launchPage();
await b.pause(800);

const state = await b.js(`JSON.stringify({
  url: location.href,
  title: document.title,
  stage: document.querySelector('#experiment-stage')?.childElementCount ?? 0,
  tabs: document.querySelectorAll('#module-tabs .module-tab').length,
  gesture: document.querySelector('#gesture-label')?.textContent,
  status: document.querySelector('#status-label')?.textContent,
  script: document.querySelector('script[type=module]')?.src
})`);

console.log('preview', PREVIEW_URL);
console.log('state', state);
console.log('errors', b.errors);
b.close();
