"""Small checked overlays of the frozen UI; retain its full control surface."""
from pathlib import Path
from .config import ROOT

WEB = ROOT / 'examples/linux_web'


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError('WebUI base changed; review overlay: ' + old[:70])
    return text.replace(old, new)


def index(config):
    from html import escape
    text = (WEB / 'index.html').read_text()
    marker = '              <option value="gemini">Gemini API · Flash-Lite</option>'
    options = '\n'.join(f'              <option value="{key}">{key} · {escape(value["label"])}</option>'
                        for key, value in config['methods'].items())
    text = replace_once(text, marker, marker + '\n' + options)
    text = text.replace('VLMモデル', '画像条件モデル').replace('通常テキスト : VLM', '通常テキスト : 画像条件')
    text = text.replace('0 : 1（VLMのみ）', '0 : 1（画像条件のみ）')
    text = text.replace('VLM群は各タグに均等配分します。',
                        'VLMは各タグに均等配分、Directは画像Embeddingを合成します。')
    text = text.replace('通常群 100% / VLM群 0%', '通常群 100% / 画像群 0%')
    text = text.replace('aria-label="VLMの音楽タグ"', 'aria-label="画像条件の結果"')
    text = text.replace('選択した画像・スナップショットを推論先へ送信します。',
                        'Directはローカルで画像Embeddingを生成します。Soloのテキスト修飾はDirectには適用しません。画像・スナップショットを推論先へ送信します。')
    # Changing the entry URL also invalidates old browser module caches.
    import re
    text, count = re.subn(r'(src=")(/static/|\./)?app\.js[^" ]*(")',
                          r'\1/static/app.js?v=projection1\3', text)
    if count != 1:
        raise ValueError('Expected one browser entry module')
    return text


def app_js():
    text = (WEB / 'app.js').read_text()
    text = replace_once(text, "'./visual-input.js?v=15'", "'./visual-input.js?v=projection1'")
    text = replace_once(text, '  playerNode.port.onmessage = ({ data }) => {', '''  const ownedContext = audioContext;
  const ownedNode = playerNode;
  playerNode.port.onmessage = ({ data }) => {
    if (stopping || audioContext !== ownedContext || playerNode !== ownedNode
        || ownedContext.state === 'closed') return;''')
    a = text.index('async function destroyAudioPlayer() {')
    b = text.index('\nfunction handleControlMessage', a)
    text = text[:a] + '''async function destroyAudioPlayer() {
  const node = playerNode;
  const context = audioContext;
  playerNode = null;
  audioContext = null;
  if (node) {
    node.port.onmessage = null;
    node.port.postMessage({ type: 'reset' });
    node.disconnect();
  }
  if (context && context.state !== 'closed') await context.close();
}
''' + text[b:]
    text = replace_once(text, 'async function start() {', '''let playerLifecycle = 0;
let playerStarting = false;
async function start() {
  if (playerStarting || socket !== null) return;
  playerStarting = true;
  const lifecycle = ++playerLifecycle;
  stopping = false;''')
    text = replace_once(text, '''    setStatus(error.message, 'error');
    return;
  }
  setControls(true);
  setStatus('AudioWorkletを準備しています。', 'working');''', '''    playerStarting = false;
    setStatus(error.message, 'error');
    return;
  }
  setControls(true);
  setStatus('AudioWorkletを準備しています。', 'working');''')
    text = replace_once(text, '''function isRunning() {
  return socket !== null && socket.readyState <= WebSocket.OPEN;
}''', '''function isRunning() {
  return playerStarting || stopping || (socket !== null && socket.readyState <= WebSocket.OPEN);
}''')
    text = replace_once(text, '    await createAudioPlayer();', '''    await createAudioPlayer();
    if (lifecycle !== playerLifecycle || stopping) {
      await destroyAudioPlayer();
      return;
    }''')
    text = replace_once(text, "    socket.binaryType = 'arraybuffer';", "    playerStarting = false;\n    const ownedSocket = socket;\n    socket.binaryType = 'arraybuffer';")
    text = replace_once(text, "    socket.onopen = () => setStatus('サーバーに接続しました。', 'working');", "    socket.onopen = () => { if (socket === ownedSocket && !stopping) setStatus('サーバーに接続しました。', 'working'); };")
    text = replace_once(text, "    socket.onerror = () => setStatus('WebSocket通信に失敗しました。', 'error');", "    socket.onerror = () => { if (socket === ownedSocket && !stopping) setStatus('WebSocket通信に失敗しました。', 'error'); };")
    text = replace_once(text, '    socket.onmessage = ({ data }) => {', '''    socket.onmessage = ({ data }) => {
      if (socket !== ownedSocket || lifecycle !== playerLifecycle) return;''')
    text = replace_once(text, '    socket.onclose = async () => {', '''    socket.onclose = async () => {
      if (socket !== ownedSocket || lifecycle !== playerLifecycle) return;''')
    # During asynchronous close, Start remains disabled. Guard delayed teardown.
    text = replace_once(text, '  } catch (error) {\n    await destroyAudioPlayer();', '''  } catch (error) {
    if (lifecycle !== playerLifecycle) return;
    playerStarting = false;
    await destroyAudioPlayer();''')
    text = replace_once(text, 'function stop() {\n  stopping = true;',
                        "async function stop() {\n  stopping = true;\n  setStatus('停止処理中です。画像推論の終了と接続の解放を待っています。', 'working');")
    text = replace_once(text, '''  } else {
    socket = null;
    destroyAudioPlayer();
    setControls(false);''', '''  } else {
    playerLifecycle += 1;
    const closingSocket = socket;
    socket = null;
    if (closingSocket) closingSocket.close();
    // Wait for a pending AudioWorklet setup to settle before enabling Start.
    await playerSetup;
    await destroyAudioPlayer();
    playerStarting = false;
    setControls(false);''')
    text = replace_once(text, 'async function createAudioPlayer() {', '''let playerSetup = Promise.resolve();
async function setupAudioPlayer() {''')
    text = replace_once(text, 'async function destroyAudioPlayer() {', '''function createAudioPlayer() {
  playerSetup = setupAudioPlayer();
  return playerSetup;
}

async function destroyAudioPlayer() {''')
    text = text.replace('    await playerSetup;','    await playerSetup.catch(() => {});')
    return text


def resources(config):
    return {
        '/': (index(config), 'text/html'),
        '/static/app.js': (app_js(), 'text/javascript'),
        '/static/visual-input.js': ((ROOT / 'examples/linux_web_projection/visual-input.js').read_text(), 'text/javascript'),
    }
