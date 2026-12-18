/** Reuse the camera/auto/tags tests on the production variant, then test Direct. */
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const camera = new URL('../examples/linux_web/media-source.js', import.meta.url).href;
const encode = (source) => `data:text/javascript;base64,${Buffer.from(source).toString('base64')}`;
const moduleSource = readFileSync(new URL('../examples/linux_web_projection/visual-input.js', import.meta.url), 'utf8')
  .replace("'/static/media-source.js?v=12'", JSON.stringify(camera));
const moduleUrl = encode(moduleSource);
const original = readFileSync(new URL('./visual_input_test.mjs', import.meta.url), 'utf8')
  .replace("'../examples/linux_web/media-source.js'", JSON.stringify(camera))
  .replace("'../examples/linux_web/visual-input.js'", JSON.stringify(moduleUrl))
  .replaceAll('VLM群', '画像群');
await import(encode(original));

const { VisualInput } = await import(moduleUrl);
for (const [key, value] of Object.entries({mode:'still',model:'D2',ratio:'0:1',timing:'auto'})) {
  document.querySelector(`#visual-${key}`).value = value;
}
const messages = [];
const direct = new VisualInput(m => messages.push(m));
direct.file = new Blob(['image'], {type:'image/png'});
direct.connected('direct-session');
await direct.start();
const generation = direct.generation;
direct.handle({type:'visual_state',generation});
let uploads = 0;
globalThis.fetch = async () => { uploads++; return {ok:true}; };
direct.streamStarted();
await new Promise(resolve => setImmediate(resolve));
assert.equal(uploads, 1);
direct.handle({type:'visual_applied',generation,sequence:direct.sequence,tags:[],
  restore_key:'opaque-server-key',elapsed_ms:10});
assert(direct.elements.tags.textContent.includes('Embedding 適用済み'));
assert(direct.elements.share.textContent.includes('画像群 100.0%'));
assert(!direct.elements.share.textContent.includes('各タグ'));
assert.equal(direct.elements['allow-extra-tags'].disabled, true);
assert.deepEqual(direct.startPayload().visual_tags, {restore_key:'opaque-server-key'});
direct.disconnected();
direct.connected('next-session');
direct.handle({type:'visual_state',generation});
direct.streamStarted();
await new Promise(resolve => setImmediate(resolve));
assert.equal(uploads, 1, 'Direct static restart must reuse the server vector');
direct.handle({type:'visual_restore_missing',generation});
await new Promise(resolve => setImmediate(resolve));
assert.equal(uploads, 2, 'Lost server cache must trigger a fresh file upload');
direct.disable();
assert(direct.elements.status.textContent.includes('スタイル条件を使用しません'));
console.log('Projection restore, fallback and ratio: ok');
