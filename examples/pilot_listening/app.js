/* Local-only rating tool: no network requests, dependencies or analytics. */
'use strict';
(() => {
  const data = JSON.parse(document.getElementById('data').textContent);
  const metrics = {image_music_fit: '画像との適合性', musical_naturalness: '音楽としての自然さ',
    style_clarity: 'スタイルの明確さ', overall: '総合評価'};
  const storageKey = 'music-pilot-' + data.package_id;
  let state = {package_id: data.package_id, evaluator_id: '', ratings: {}};
  const status = document.getElementById('status');
  function persist() {
    try { localStorage.setItem(storageKey, JSON.stringify(state)); status.textContent = 'このブラウザに一時保存しました。JSON/CSVでも保存してください。'; }
    catch (_) { status.textContent = 'ブラウザの一時保存が使えません。JSON/CSVで保存してください。'; }
  }
  function rows() {
    return data.images.flatMap(image => image.clips.map(clip => ({
      evaluator_id: state.evaluator_id.trim(), image_id: image.image_id,
      blind_clip_id: clip.blind_clip_id,
      ...Object.fromEntries(Object.keys(metrics).map(k => [k, state.ratings[clip.blind_clip_id]?.[k] ?? null])),
      preferred: state.ratings[image.image_id]?.preferred ?? '',
      comment: state.ratings[clip.blind_clip_id]?.comment ?? ''
    })));
  }
  function validateImport(value) {
    if (value.package_id !== data.package_id || typeof value.evaluator_id !== 'string' || !Array.isArray(value.rows)) throw Error('異なる評価セット、または不正な形式です。');
    const next = {package_id: data.package_id, evaluator_id: value.evaluator_id, ratings: {}};
    const seen = new Set();
    for (const row of value.rows) {
      const image = data.images.find(i => i.image_id === row.image_id);
      if (!image || !image.clips.some(c => c.blind_clip_id === row.blind_clip_id) || seen.has(row.blind_clip_id)) throw Error('不正または重複したIDです。');
      if (row.evaluator_id !== value.evaluator_id) throw Error('評価者IDが一致しません。');
      seen.add(row.blind_clip_id);
      for (const k of Object.keys(metrics)) if (row[k] !== null && row[k] !== undefined && (!Number.isInteger(row[k]) || row[k] < 1 || row[k] > 5)) throw Error('スコアは1〜5です。');
      const preferred = row.preferred || '';
      if (!['', 'tie', 'none', ...image.clips.map(c => c.blind_clip_id)].includes(preferred)) throw Error('比較選択が不正です。');
      if (next.ratings[image.image_id] && next.ratings[image.image_id].preferred !== preferred) throw Error('比較選択が一致しません。');
      if (row.comment !== undefined && typeof row.comment !== 'string') throw Error('コメントが不正です。');
      next.ratings[row.blind_clip_id] = {...row};
      next.ratings[image.image_id] = {preferred};
    }
    return next;
  }
  function render() {
    const main = document.getElementById('images'); main.replaceChildren();
    document.getElementById('evaluator').value = state.evaluator_id;
    for (const image of data.images) {
      const section = document.createElement('section'); const heading = document.createElement('h2');
      heading.textContent = image.image_id; section.append(heading);
      const img = document.createElement('img'); img.src = image.image; img.alt = image.image_id; section.append(img);
      const grid = document.createElement('div'); grid.className = 'clips'; section.append(grid);
      for (const clip of image.clips) {
        const article = document.createElement('article'); grid.append(article);
        const h = document.createElement('h3'); h.textContent = clip.blind_clip_id; article.append(h);
        const audio = document.createElement('audio'); audio.controls = true; audio.preload = 'none'; audio.src = clip.audio; article.append(audio);
        for (const [key, text] of Object.entries(metrics)) {
          const label = document.createElement('label'); label.textContent = text + ' ';
          const select = document.createElement('select'); select.setAttribute('aria-label', clip.blind_clip_id + ' ' + text);
          for (const n of ['', 1, 2, 3, 4, 5]) { const option = document.createElement('option'); option.value = String(n); option.textContent = n === '' ? '未評価' : String(n); select.append(option); }
          select.value = String(state.ratings[clip.blind_clip_id]?.[key] ?? '');
          select.onchange = () => { (state.ratings[clip.blind_clip_id] ??= {})[key] = select.value ? Number(select.value) : null; persist(); };
          label.append(select); article.append(label);
        }
        const label = document.createElement('label'); label.textContent = 'コメント（任意）';
        const comment = document.createElement('textarea'); comment.value = state.ratings[clip.blind_clip_id]?.comment ?? '';
        comment.oninput = () => { (state.ratings[clip.blind_clip_id] ??= {}).comment = comment.value; persist(); };
        label.append(comment); article.append(label);
      }
      const label = document.createElement('label'); label.textContent = 'この画像に最も適切な音楽 ';
      const select = document.createElement('select');
      const options = [['', '未選択'], ...image.clips.map(c => [c.blind_clip_id, c.blind_clip_id]), ['tie', '差が分からない'], ['none', '適切なものがない']];
      for (const [v, t] of options) { const o = document.createElement('option'); o.value = v; o.textContent = t; select.append(o); }
      select.value = state.ratings[image.image_id]?.preferred ?? '';
      select.onchange = () => { state.ratings[image.image_id] = {preferred: select.value}; persist(); };
      label.append(select); section.append(label); main.append(section);
    }
  }
  function download(ext) {
    if (!state.evaluator_id.trim()) { status.textContent = '評価者IDを入力してください。'; return; }
    const r = rows(); let content;
    if (ext === 'json') content = JSON.stringify({schema: 'music_pilot_scores_v1', package_id: data.package_id,
      evaluator_id: state.evaluator_id.trim(), exported_at: new Date().toISOString(), rows: r}, null, 2);
    else {
      const keys = ['package_id', 'evaluator_id', 'image_id', 'blind_clip_id', ...Object.keys(metrics), 'preferred', 'comment'];
      const quote = v => '"' + String(v ?? '').replaceAll('"', '""') + '"';
      // Standard CSV; quote all fields. Do not open untrusted comments as spreadsheet formulas.
      content = [keys.join(','), ...r.map(row => keys.map(k => quote(k === 'package_id' ? data.package_id : row[k])).join(','))].join('\r\n');
    }
    const blob = new Blob([content], {type: ext === 'json' ? 'application/json' : 'text/csv;charset=utf-8'});
    const link = document.createElement('a'); link.href = URL.createObjectURL(blob); link.download = 'ratings-' + Date.now() + '.' + ext;
    link.click(); setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  }
  try { const saved = localStorage.getItem(storageKey); if (saved) { const s = JSON.parse(saved); if (s.package_id === data.package_id) state = s; } } catch (_) { /* Export/import remains available under file://. */ }
  document.getElementById('evaluator').oninput = event => { state.evaluator_id = event.target.value; persist(); };
  document.getElementById('json').onclick = () => download('json');
  document.getElementById('csv').onclick = () => download('csv');
  document.getElementById('reset').onclick = () => {
    if (!window.confirm('入力を消して新しい評価を開始します。必要な結果は先にJSON/CSVで保存してください。')) return;
    state = {package_id: data.package_id, evaluator_id: '', ratings: {}}; persist(); render();
  };
  document.getElementById('import').onchange = async event => {
    try { state = validateImport(JSON.parse(await event.target.files[0].text())); persist(); render(); }
    catch (error) { status.textContent = '読込できませんでした: ' + error.message; }
  };
  render();
})();
