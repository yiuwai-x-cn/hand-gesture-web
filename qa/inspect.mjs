import { launchPage } from './cdp.mjs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
const b = await launchPage();
await b.pause(700);
console.log(await b.js(`JSON.stringify({
  viewport:[innerWidth,innerHeight], title:document.title,
  text:document.querySelector('.air-objective')?.textContent, toast:document.getElementById('hud-toast-text')?.textContent,
  boxes:[...document.querySelectorAll('.air-card')].map(e=>[e.dataset.card,e.getBoundingClientRect().toJSON()])
})`));
await b.screenshot(join(tmpdir(), 'kinetic-qa', 'stage-initial.png'));
console.log(b.errors);
b.close();
