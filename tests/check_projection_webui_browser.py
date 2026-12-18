"""Chromium test of the complete served UI with mock audio/socket/models."""
import asyncio
import base64
import json
import mimetypes
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from magenta_rt.webui.assets import resources, WEB
from magenta_rt.webui.config import load

INIT = r"""
window.mockSockets = []; window.mockContexts = []; window.mockUploads = 0;
window.AudioContext = class {
  constructor() { this.sampleRate = 48000; this.state = 'running'; this.destination = {};
    this.audioWorklet = {addModule: () => new Promise(r => setTimeout(r, 80))};
    window.mockContexts.push(this); }
  async close() { await new Promise(r => setTimeout(r, 20)); this.state = 'closed'; }
  async resume() {}
};
window.AudioWorkletNode = class {
  constructor() { this.port = {postMessage() {}, onmessage: null}; }
  connect() {} disconnect() {}
};
window.WebSocket = class {
  static CONNECTING = 0; static OPEN = 1; static CLOSED = 3;
  constructor() {
    this.readyState = 0; window.mockSockets.push(this);
    setTimeout(() => { if (this.readyState !== 0) return;
      this.readyState = 1; this.onopen?.();
      this.emit({type:'hello',protocol_version:6,model:'mock',visual_session:'mock-session',
        sample_rate:48000,pcm_format:'float32le'});
    }, 5);
  }
  emit(value) { this.onmessage?.({data:JSON.stringify(value)}); }
  send(raw) {
    const m = JSON.parse(raw);
    if (m.type === 'stop') { this.close(); return; }
    if (m.type === 'start') {
      this.config = m.visual;
      this.emit({type:'visual_state',...m.visual});
      if (m.visual_tags?.restore_key) this.emit({type:'visual_applied',...m.visual,
        tags:[],restore_key:m.visual_tags.restore_key,elapsed_ms:0});
      this.emit({type:'stream_started',browser_buffer_frames:3,browser_max_buffer_frames:6,
        prompt_revision:0,recording:{active:false},performance_mode:'jam'});
    } else if (m.type === 'visual_config') {
      this.config = m; this.emit({...m,type:'visual_state'});
    }
  }
  close() { this.readyState = 3; setTimeout(() => this.onclose?.(), 5); }
};
"""


async def check():
    from playwright.async_api import async_playwright
    os.environ['PLAYWRIGHT_BROWSERS_PATH'] = str(ROOT.parent / 'models/h4_browser')
    assets = resources(load())
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(headless=True, args=['--no-sandbox'])
        context = await browser.new_context()
        await context.add_init_script(INIT)
        errors = []
        page = await context.new_page()
        page.on('pageerror', lambda error: errors.append(str(error)))

        async def route(request):
            from urllib.parse import urlsplit
            path = urlsplit(request.request.url).path
            if path in assets:
                body, media = assets[path]
                await request.fulfill(body=body, content_type=media)
            elif path.startswith('/static/'):
                file = (WEB / path[len('/static/'):]).resolve()
                if WEB not in file.parents or not file.is_file():
                    await request.abort()
                else:
                    await request.fulfill(body=file.read_bytes(), content_type=mimetypes.guess_type(file)[0] or 'text/plain')
            elif path.startswith('/api/visual/frame/'):
                await request.fulfill(status=202, body='{"accepted":true}', content_type='application/json')
                from urllib.parse import parse_qs
                args = parse_qs(urlsplit(request.request.url).query)
                await page.evaluate('''({generation,sequence}) => {
                  window.mockUploads++;
                  const ws=window.mockSockets.at(-1);
                  ws.emit({type:'visual_applied',generation,sequence,tags:[],restore_key:'cached-direct',elapsed_ms:12});
                }''', {'generation':int(args['generation'][0]),'sequence':int(args['sequence'][0])})
            else:
                await request.abort()

        await context.route('**/*', route)
        await page.goto('http://localhost:8123/')
        await page.wait_for_function("document.querySelector('#start').onclick !== undefined && document.querySelector('#prompt-list').children.length > 0")
        selfile = {'name':'sample.png','mimeType':'image/png','buffer':base64.b64decode(
            'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAusB9Wl6r4AAAAAASUVORK5CYII=')}
        await page.select_option('#visual-model', 'D1')
        await page.set_input_files('#visual-file', selfile)
        await page.click('#visual-run')
        await page.click('#start')
        await page.wait_for_function("document.querySelector('#visual-tags').textContent.includes('Embedding 適用済み')")
        assert await page.locator('#visual-allow-extra-tags').is_disabled()
        assert await page.evaluate('window.mockUploads') == 1
        await page.click('#stop')
        await page.wait_for_function("!document.querySelector('#start').disabled")
        await page.click('#start')
        await page.wait_for_function('window.mockSockets.length === 2 && window.mockSockets[1].readyState === 1')
        assert await page.evaluate('window.mockUploads') == 1, 'Static restart inferred again'
        # An old socket cannot tear down the new player or overwrite its UI.
        await page.evaluate('window.mockSockets[0].onclose(); window.mockSockets[0].onerror();')
        assert await page.locator('#start').is_disabled()
        await page.click('#stop')
        await page.wait_for_function("!document.querySelector('#start').disabled")
        # Stop before AudioWorklet setup completes, then restart.
        await page.evaluate("document.querySelector('#start').click(); document.querySelector('#stop').click();")
        await page.wait_for_function("!document.querySelector('#start').disabled")
        await page.click('#start')
        await page.wait_for_function('window.mockSockets.length === 3 && window.mockSockets[2].readyState === 1')
        await page.click('#stop')
        await page.wait_for_function("!document.querySelector('#start').disabled")
        assert not errors, errors
        assert await page.evaluate("window.mockContexts.every(c => c.state === 'closed')")
        result = {'chromium': browser.version, 'complete_ui_loaded': True,
                  'projection_static_restore': True, 'retired_socket_ignored': True,
                  'stop_during_player_setup': True, 'audio_contexts_closed': True,
                  'page_errors': errors, 'models_and_audio': 'mock', 'api_requests': 0}
        await browser.close()
        return result


if __name__ == '__main__':
    print(json.dumps(asyncio.run(check()), ensure_ascii=False))
