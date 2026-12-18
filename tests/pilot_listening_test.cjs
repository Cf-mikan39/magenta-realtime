/* Synthetic DOM-only interaction test, no browser/network/model dependencies. */
'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
class Element {
  constructor(tag) { this.tagName = tag; this.children = []; this.value = ''; this.textContent = ''; }
  append(...nodes) { this.children.push(...nodes); }
  replaceChildren(...nodes) { this.children = nodes; }
  setAttribute(k, v) { this[k] = v; }
  click() { if (this.onclick) this.onclick(); }
}
const data = {package_id: 'test-package', images: [1, 2].map(n => ({image_id: 'I0' + n,
  image: 'assets/image' + n + '.png', clips: [1, 2].map(c => ({blind_clip_id: 'I0' + n + '-C' + c, audio: 'assets/audio' + n + c + '.wav'}))}))};
const ids = Object.fromEntries(['data', 'images', 'evaluator', 'json', 'csv', 'import', 'status', 'reset'].map(k => [k, new Element(k)]));
ids.data.textContent = JSON.stringify(data);
const storage = new Map(), downloads = [];
let blob;
const context = {document: {getElementById: k => ids[k], createElement: tag => {
  const e = new Element(tag); if (tag === 'a') e.click = () => downloads.push({blob, name: e.download}); return e;
}}, localStorage: {getItem: k => storage.get(k), setItem: (k, v) => storage.set(k, v)},
  window: {confirm: () => true}, Blob, URL: {createObjectURL: b => { blob = b; return 'blob:test'; }, revokeObjectURL: () => {}},
  setTimeout: f => f(), console};
vm.runInNewContext(fs.readFileSync(path.join(__dirname, '../examples/pilot_listening/app.js'), 'utf8'), context);
function all(node) { return [node, ...node.children.flatMap(all)]; }
const audio = all(ids.images).filter(n => n.tagName === 'audio'); assert.equal(audio.length, 4);
assert.ok(audio.every(a => a.preload === 'none' && a.controls));
ids.json.click(); assert.match(ids.status.textContent, /評価者ID/); assert.equal(downloads.length, 0);
ids.evaluator.oninput({target: {value: 'tester'}});
const selects = all(ids.images).filter(n => n.tagName === 'select');
selects[0].value = '5'; selects[0].onchange();
selects[8].value = 'tie'; selects[8].onchange();
const comment = all(ids.images).find(n => n.tagName === 'textarea');
comment.value = 'line1,"quote"\nline2'; comment.oninput();
ids.json.click(); ids.csv.click();
(async () => {
  const exported = JSON.parse(await downloads[0].blob.text());
  assert.equal(exported.schema, 'music_pilot_scores_v1'); assert.equal(exported.evaluator_id, 'tester');
  assert.equal(exported.rows.length, 4); assert.equal(exported.rows[0].image_music_fit, 5);
  assert.equal(exported.rows[0].overall, null); assert.equal(exported.rows[0].comment, comment.value);
  assert.equal(exported.rows[0].preferred, 'tie'); assert.equal(exported.rows[1].preferred, 'tie');
  const csv = await downloads[1].blob.text(); assert.ok(csv.includes('"line1,""quote""\nline2"'));
  assert.ok(!csv.includes('undefined'));
  ids.reset.click(); assert.equal(ids.evaluator.value, '');
  assert.ok(all(ids.images).filter(n => n.tagName === 'select').every(n => n.value === ''));
  await ids.import.onchange({target: {files: [{text: async () => JSON.stringify(exported)}]}});
  assert.equal(ids.evaluator.value, 'tester');
  const bad = {...exported, package_id: 'wrong'};
  await ids.import.onchange({target: {files: [{text: async () => JSON.stringify(bad)}]}});
  assert.match(ids.status.textContent, /読込できません/);
  assert.equal(ids.evaluator.value, 'tester');
  console.log('Pilot listening UI: render, partial ratings, preferences, JSON/CSV, reset and import passed.');
})().catch(error => { console.error(error); process.exitCode = 1; });
