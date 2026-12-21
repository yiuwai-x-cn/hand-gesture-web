import { readFile, writeFile } from 'node:fs/promises';
// Keep the entire fallback shell out of the live DOM until needed, so a browser can mount it cleanly.
const p = 'index.html';
let source = await readFile(p, 'utf8');
if (!source.includes('<template id="ui-template">')) {
  const begin = source.indexOf('<div id="app"');
  const end = source.indexOf('<script type="module"', begin);
  const body = source.slice(begin, end).trimEnd();
  source = source.slice(0, begin) + '<template id="ui-template">\n' + body + '\n</template>\n' + source.slice(end);
  await writeFile(p, source, 'utf8');
}
