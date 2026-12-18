#!/usr/bin/env python3
"""Create a separate, explicitly labelled listening page from a completed Run.

Copies saved images/WAVs without transforming samples. No model inference.
The original blind page, key, reports and sealed Run files remain unchanged.
"""
import argparse
from datetime import datetime, timezone
from html import escape
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from projection.direct_text_data import digest, save
from scripts.museva_direct_text_phase2_pilot import verify_complete_run


LABELS = {
    "oracle": ("Text Oracle", "正解music_tags → Text Encoder → Mapper"),
    "mean_text": ("Mean Text", "画像を使わないTrain教師Textの平均"),
    "clip": ("CLIP Projection", "CLIP ViT-B/32 → 学習済みProjection → Mapper"),
    "imagebind": ("ImageBind Projection", "ImageBind Huge → 学習済みProjection → Mapper"),
    "clip_prototype": ("CLIP Prototype", "CLIPでTrain画像を検索 → 対応する実Text → Mapper"),
    "imagebind_prototype": ("ImageBind Prototype", "ImageBindでTrain画像を検索 → 対応する実Text → Mapper"),
}

STYLE = """
:root{color-scheme:light;--line:#dce2e9;--ink:#1b2939;--muted:#536578}
*{box-sizing:border-box}body{margin:0;background:#f3f6fa;color:var(--ink);font:16px/1.6 system-ui,sans-serif}
header{padding:26px max(20px,calc((100% - 1420px)/2));background:#182d46;color:white}
h1{font-size:1.65rem;margin:0 0 8px}header p{margin:8px 0;color:#dbe6f2}
nav{position:sticky;top:0;z-index:2;background:#fffffff2;border-bottom:1px solid var(--line);padding:10px 20px;display:flex;gap:9px;align-items:center;flex-wrap:wrap}
nav a{color:#245b8f;text-decoration:none;padding:3px 9px;border:1px solid var(--line);border-radius:5px}
button{font:inherit;padding:5px 12px;border:1px solid #9eb1c5;border-radius:5px;background:white;color:#203c59;cursor:pointer}
main{max-width:1460px;margin:auto;padding:0 20px 30px}section{margin:28px 0 45px;scroll-margin-top:100px}
.visual{display:flex;gap:24px;align-items:center;margin:0 0 20px;flex-wrap:wrap}
.visual img{max-width:100%;width:480px;max-height:300px;object-fit:contain;border-radius:8px;background:#e7edf4}
h2{margin:0 0 6px;font-size:1.4rem}.meta{color:var(--muted);margin:4px 0}.id{font-size:12px;overflow-wrap:anywhere}
.cards{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:15px}
article{background:white;border:1px solid var(--line);border-top:4px solid #6b829b;border-radius:8px;padding:18px;min-width:0}
article[data-method=oracle]{border-top-color:#a0667c}article[data-method=mean_text]{border-top-color:#86909c}
article[data-method=clip],article[data-method=imagebind]{border-top-color:#4777ad}
article[data-method=clip_prototype],article[data-method=imagebind_prototype]{border-top-color:#39877c}
h3{font-size:1.12rem;margin:0 0 5px}.route{font-size:13px;color:var(--muted);min-height:44px;margin:5px 0}
audio{display:block;width:100%;margin:12px 0}.info{font-size:13px;color:var(--muted)}
details{margin-top:16px;background:#e9eff6;padding:10px 15px;border-radius:6px}summary{cursor:pointer}
#status{margin:0;color:#974015;font-size:14px}footer{color:var(--muted);text-align:center;padding:20px}
@media(max-width:1000px){.cards{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media(max-width:650px){.cards{grid-template-columns:1fr}.visual img{width:100%}nav{position:static}}
"""

JAVASCRIPT = """
'use strict';
const players = [...document.querySelectorAll('audio')];
for (const player of players) {
  player.addEventListener('play', () => {
    for (const other of players) if (other !== player) other.pause();
  });
  player.addEventListener('error', () => {
    document.getElementById('status').textContent = '音声を取得できません。HTTPサーバーとポート転送が動作しているか確認してください。';
  });
}
document.getElementById('stop').addEventListener('click', () => {
  for (const player of players) { player.pause(); if (player.readyState > 0) player.currentTime = 0; }
});
for (const button of document.querySelectorAll('[data-restart]')) {
  button.addEventListener('click', async () => {
    const player = document.getElementById(button.dataset.restart);
    try { player.currentTime = 0; await player.play(); }
    catch (_) { document.getElementById('status').textContent = '音声プレーヤーの再生ボタンを押してください。'; }
  });
}
"""


def create(run_dir, output):
    plan, manifests, key = verify_complete_run(run_dir)
    if output.exists():
        raise FileExistsError(f"Output exists; choose a new --output: {output}")
    for name in ("listening", "audio", "selected_images", "embeddings", "rvq", "config", "evaluation", "logs"):
        protected = run_dir / name
        if output == protected or protected in output.parents:
            raise ValueError("Named output must be separate from the original Run artifacts")
    if not set(plan["methods"]).issubset(LABELS):
        raise ValueError("Unknown method")
    output.mkdir(parents=True, exist_ok=False)
    (output / "images").mkdir(); (output / "audio").mkdir()
    source_rows = {r["id"]: r for r in plan["selected"]}
    clips = {(m["image_id"], m["method"]): m for m in manifests}
    blind_ids = {(c["source_image_id"], c["method"]): cid for cid, c in key["clips"].items()}
    page = ['<!doctype html><html lang="ja"><meta charset="utf-8">',
            '<meta name="viewport" content="width=device-width,initial-scale=1">',
            '<title>方式名付き 音楽試聴比較</title><style>' + STYLE + '</style>',
            '<header><h1>方式名付き 音楽試聴比較</h1>',
            '<p>同じ画像の6方式を並べています。方式を切り替えると他の音声は一時停止します。</p>',
            f'<p>{len(source_rows)}画像・{len(manifests)}音声・各{plan["seconds"]:g}秒 ／ MRT2 Small・生成Seed 0</p>',
            '<p>元の生成音声をそのまま再生します。評価スコアの入力は不要です。</p></header>',
            '<nav aria-label="画像への移動"><button id="stop">すべて停止</button>']
    page.extend(f'<a href="#{escape(i)}">{escape(i)}</a>' for i in key["images"])
    page.extend(['</nav><main><p id="status" role="status"></p>'])
    assets = {}
    def copy(source, relative, expected):
        target = output / relative
        with source.open("rb") as src, target.open("xb") as dst:
            shutil.copyfileobj(src, dst)
        if digest(target) != expected:
            raise ValueError(f"Copy SHA mismatch: {relative}")
        assets[relative] = expected
    for image_id, original_id in key["images"].items():
        row = source_rows[original_id]
        image_relative = f"images/{image_id}.png"
        copy(run_dir / "selected_images" / (original_id + ".png"), image_relative, row["image_sha256"])
        page.extend([f'<section id="{escape(image_id)}"><div class="visual">',
            f'<img src="{escape(image_relative)}" alt="{escape(image_id)}" loading="lazy">',
            f'<div><h2>{escape(image_id)}</h2>',
            f'<p class="meta">{escape(str(row["genre"]))} ／ {escape(str(row["emotion"]))}</p>',
            f'<p class="meta">Arousal: {escape(str(row["arousal"]))}</p>',
            '<p class="meta">画像番号は元の匿名試聴ページと共通です。</p></div></div><div class="cards">'])
        for method, (label, route) in LABELS.items():
            if method not in plan["methods"]:
                continue
            m = clips[(original_id, method)]
            relative = f"audio/{image_id}_{method}.wav"
            copy(run_dir / m["wav"], relative, m["files"][m["wav"]])
            player_id = f"{image_id}_{method}"
            epoch = f' ／ Best Epoch {plan["checkpoints"][method]["epoch"]}' if method in ("clip", "imagebind") else ''
            page.extend([f'<article data-method="{escape(method)}"><h3>{escape(label)}</h3>',
                f'<p class="route">{escape(route)}</p>',
                f'<div class="info">元の番号: {escape(blind_ids[(original_id, method)])}{escape(epoch)}</div>',
                f'<audio id="{escape(player_id)}" controls preload="none" src="{escape(relative)}"></audio>',
                f'<button data-restart="{escape(player_id)}" aria-label="{escape(image_id + " " + label)}を先頭から再生">先頭から再生</button></article>'])
        page.extend(['</div><details><summary>参照する正解タグ・画像ID</summary>',
            f'<p>{escape(row["music_tags"])}</p><p class="id">{escape(original_id)}</p></details></section>'])
    page.extend(['</main><footer>方式を確認するための試聴ページ</footer>', '<script>' + JAVASCRIPT + '</script></html>'])
    with (output / "index.html").open("x", encoding="utf-8") as f:
        f.write('\n'.join(page) + '\n')
    save(output / "manifest.json", {"source_run": str(run_dir), "source_signature": plan["signature"],
         "source_package_id": key["package_id"], "created": datetime.now(timezone.utc).isoformat(),
         "view": "named; no ratings", "sample_processing": "none; byte-exact independent copies",
         "image_count": len(source_rows), "audio_count": len(manifests), "method_labels": LABELS,
         "assets": assets, "index_sha256": digest(output / "index.html"), "model_inference": False})
    return output / "index.html"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default="outputs/generation/museva_direct_text_phase2_01")
    parser.add_argument("--output", help="New directory; default: RUN/listening_named")
    args = parser.parse_args()
    run_dir = (ROOT / args.run_dir).resolve()
    output = (ROOT / args.output).resolve() if args.output else run_dir / "listening_named"
    print("Created:", create(run_dir, output))


if __name__ == "__main__":
    main()
