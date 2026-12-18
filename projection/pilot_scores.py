"""Strict score import, paired descriptive analysis and offline reports."""
from collections import Counter
import csv
from itertools import combinations
import json
from pathlib import Path
import statistics

import numpy as np

from .direct_text_data import read, save, digest, table

METRICS = ("image_music_fit", "musical_naturalness", "style_clarity", "overall")
NUMERICAL = ("text_cosine", "mapper_cosine", "rvq6_match", "rvq12_match")


def load_scores(paths, key):
    rows, seen, preferences = [], set(), {}
    for path in paths:
        path = Path(path)
        if path.suffix.lower() == ".json":
            data = read(path)
            if data.get("package_id") != key["package_id"] or data.get("schema") != "music_pilot_scores_v1":
                raise ValueError("Score schema/package mismatch")
            source = data["rows"]
            if any(r.get("evaluator_id") != data["evaluator_id"] for r in source):
                raise ValueError("Score evaluator header/rows mismatch")
        elif path.suffix.lower() == ".csv":
            with path.open(encoding="utf-8-sig", newline="") as f:
                source = list(csv.DictReader(f))
            if any(r.get("package_id") != key["package_id"] for r in source):
                raise ValueError("CSV package mismatch")
        else:
            raise ValueError("Expected exported JSON/CSV scores")
        for raw in source:
            r = dict(raw)
            evaluator, clip = r.get("evaluator_id"), r.get("blind_clip_id")
            if not isinstance(evaluator, str) or not evaluator.strip() or evaluator != evaluator.strip() or len(evaluator) > 80:
                raise ValueError("Nonempty evaluator ID (max80) required")
            if clip not in key["clips"] or r.get("image_id") != key["clips"][clip]["image_id"]:
                raise ValueError("Unknown/mismatched blind image/clip")
            if (evaluator, clip) in seen:
                raise ValueError("Duplicate evaluator/clip: import one latest export per evaluator")
            seen.add((evaluator, clip))
            for metric in METRICS:
                v = r.get(metric)
                if v is None or v == "":
                    r[metric] = None
                else:
                    if isinstance(v, bool) or isinstance(v, float) or str(v) not in ("1", "2", "3", "4", "5"):
                        raise ValueError("Rating must be integer1..5 or blank")
                    r[metric] = int(v)
            comment = r.get("comment", "")
            if not isinstance(comment, str):
                raise ValueError("Comment must be text")
            pref = r.get("preferred") or ""
            choices = {c for c, item in key["clips"].items() if item["image_id"] == r["image_id"]}
            if pref not in choices | {"", "tie", "none"}:
                raise ValueError("Preferred choice must belong to same image")
            pair = (evaluator, r["image_id"])
            if pref:
                if pair in preferences and preferences[pair] != pref:
                    raise ValueError("Conflicting preferred choices for evaluator/image")
                preferences[pair] = pref
            r.update(method=key["clips"][clip]["method"],
                     source_image_id=key["clips"][clip]["source_image_id"], source=str(path.resolve()))
            rows.append(r)
    return rows, preferences


def describe(values):
    values = list(values)
    return {"count": len(values), "mean": statistics.mean(values) if values else None,
            "median": statistics.median(values) if values else None}


def correlation(x, y):
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def summarize(rows, preferences, key, manifests, methods):
    active = {r["evaluator_id"] for r in rows if any(r[k] is not None for k in METRICS)}
    active.update(e for e, _ in preferences)
    image_rows, method_rows, paired, paired_summary = [], [], [], []
    images = list(key["images"])
    for image in images:
        for method in methods:
            relevant = [r for r in rows if r["image_id"] == image and r["method"] == method]
            image_rows.append({"image_id": image, "source_image_id": key["images"][image], "method": method,
                               **{k: describe(r[k] for r in relevant if r[k] is not None) for k in METRICS}})
    for method in methods:
        scores = {}
        for k in METRICS:
            pooled = [r[k] for r in rows if r["method"] == method and r[k] is not None]
            per_image = [r[k]["mean"] for r in image_rows if r["method"] == method and r[k]["mean"] is not None]
            scores[k] = {**describe(per_image), "unit": "image means (equal image weight)", "pooled_ratings": describe(pooled)}
        method_rows.append({"method": method, **scores})
    lookup = {(r["evaluator_id"], r["image_id"], r["method"]): r for r in rows}
    all_evaluators = {r["evaluator_id"] for r in rows}
    for a, b in combinations(methods, 2):
        for k in METRICS:
            diffs = []
            rating_pairs = 0
            for image in images:
                local = []
                for evaluator in sorted(all_evaluators):
                    ra, rb = lookup.get((evaluator, image, a)), lookup.get((evaluator, image, b))
                    if ra and rb and ra[k] is not None and rb[k] is not None:
                        d = ra[k] - rb[k]; local.append(d); rating_pairs += 1
                        paired.append({"evaluator_id": evaluator, "image_id": image, "method_a": a, "method_b": b,
                                       "metric": k, "difference_a_minus_b": d})
                if local:
                    diffs.append(statistics.mean(local))
            paired_summary.append({"method_a": a, "method_b": b, "metric": k,
                                   "rating_pairs": rating_pairs, "image_mean_differences": describe(diffs)})
    preferred = Counter()
    for value in preferences.values():
        preferred[key["clips"][value]["method"] if value in key["clips"] else value] += 1
    numeric = {(m["image_id"], m["method"]): m for m in manifests}
    correlations = []
    for scope in ["all_methods", *methods]:
        for k in METRICS:
            for n in NUMERICAL:
                eligible = [r for r in image_rows if (scope == "all_methods" or r["method"] == scope) and r[k]["mean"] is not None]
                x = [numeric[(r["source_image_id"], r["method"])][n] for r in eligible]
                y = [r[k]["mean"] for r in eligible]
                correlations.append({"scope": scope, "numeric_metric": n, "listening_metric": k,
                                     "image_method_pairs": len(x), "pearson": correlation(x, y)})
    possible = len(active) * len(key["clips"]) * len(METRICS)
    observed = sum(r[k] is not None for r in rows for k in METRICS)
    return {"listening_status": "実施済み（一部未評価を含む可能性）" if active else "未実施",
            "evaluator_count": len(active), "evaluators": sorted(active),
            "observed_rating_cells": observed, "possible_rating_cells_for_active_evaluators": possible,
            "missing_rating_cells": possible - observed,
            "complete_rated_clips": sum(all(r[k] is not None for k in METRICS) for r in rows),
            "image_method_scores": image_rows, "method_scores": method_rows,
            "preferred_counts": {k: preferred[k] for k in [*methods, "tie", "none"]},
            "preferred_evaluator_image_pairs": len(preferences),
            "paired_differences": paired, "paired_summary": paired_summary,
            "correlations": correlations,
            "limitations": "Pilot Val10; macro=image means, paired=same evaluator/image only; missing excluded, never zero-filled. Correlations descriptive, repeated images/methods not independent; no causal or significance claims."}


def number(v):
    return "未評価" if v is None else f"{v:.3f}"


def markdown_table(headers, rows):
    def cell(x):
        return str(x).replace("|", "\\|").replace("\n", " ")
    return ["| " + " | ".join(map(cell, headers)) + " |", "| " + " | ".join(["---"] * len(headers)) + " |",
            *("| " + " | ".join(map(cell, row)) + " |" for row in rows)]


def report(path, root, plan, manifests, scores=None):
    lines = ["# MUSE-VA Direct-Text Phase 2 Pilot", "", f"Run: `{root}`。Mode: **{plan['mode']}**。", "",
             "## 1. 実験目的", "", "画像→Raw Text→Mapper→Unit→RVQ→MRT2の6方式を同条件で生成し、人間がブラインド比較する開発用Pilotです。", "",
             "## 2. モデル・生成条件", "", f"設定: `{json.dumps(plan['config']['generation'], ensure_ascii=False)}`。",
             f"生成Seed0、パラメータ初期化Seed42、Mapper Seed0。{plan['frames']} frames / {plan['seconds']:g}秒 / 48kHz stereo FLOAT WAV。",
             "モデル/ソース/キャッシュ全SHAは `config/plan.json`、各クリップの適用条件は `audio/*/*.json`。初期化/JIT時間は実行ログの model_initialization.json。",
             *[f"{name}: Best epoch{cp['epoch']}, SHA `{cp['sha256']}`。" for name, cp in plan["checkpoints"].items()],
             "同一条件でも環境を跨ぐビット一致は保証しません。音量補正・無音除去・ウォームアップ音声の切捨ては行いません。", "",
             "## 3. 評価画像の選択", "", "Val625から固定Seedのグループ代表→低/高/中arousal→genre/emotion/楽器/visual_tagsの新規被覆を選択。モデル成績は選択確定後に付記。",
             "画像の見た目の多様性はvisual_tagsによる代理であり、目視で選び直していません。", ""]
    lines += markdown_table(["ID", "genre", "emotion", "arousal", "理由"],
                            [[r["id"], r["genre"], r["emotion"], r["arousal"], r["selection_reason"]] for r in plan["selected"]])
    lines += ["", "## 4. 6方式の構成", "", "Oracle=full music_tagsを一文としてエンコードしたPhase1 RawText、Mean=Train5004行平均、CLIP/ImageBind=各Bestの保存済み予測、Prototype=Train画像特徴最近傍の実RawText。",
              "再検証済みPhase1配列を利用し、画像Encoder/MLP/TextEncoderを再推論していません。生成時Mapper API Seed0 normalize=TrueとRVQは再計算し、Phase1と照合します。", "",
              "## 5. MRT2条件付けの整合性", "", "既存MagentaRT2Jax.generateを使用。各クリップstate=Noneから初期化を1回実行。RVQ12の後半6段を既存関数で-1にし、その後offset7でマスク6になります。",
              "正/負CFGブロックと実際の全streaming step入力を観測し照合。ノート128/ドラム1は全て-1、追加スタイルなし。リアルタイムUI/生成実装は変更していません。", "",
              "## 6. 生成ファイル", ""]
    lines += markdown_table(["画像", "方式", "WAV", "秒", "生成処理秒"],
                            [[m["image_id"], m["method"], m["wav"], m["audio"]["seconds"], number(m["generation_seconds"])] for m in manifests])
    lines += ["", "## 7. 数値診断", "", "ピーク/RMSは信号診断です。意味適合性や知覚品質を表しません。異常時の条件変更・自動再生成はありません。", ""]
    lines += markdown_table(["方式", "本数", "Text cos", "Mapper cos", "RVQ6", "RVQ12", "無音", "過大値"],
        [[method, len(ms), *[number(statistics.mean(m[k] for m in ms)) for k in NUMERICAL],
          sum(m["audio"]["silent"] for m in ms), sum(m["audio"]["clipping_or_overrange"] for m in ms)]
         for method in plan["methods"] if (ms := [m for m in manifests if m["method"] == method])])
    lines += ["", "## 8. ブラインド聴取評価", ""]
    if scores is None or scores["evaluator_count"] == 0:
        lines += ["**未実施**。画像と匿名音声を `listening/index.html` で提示し、JSON/CSVを保存してから集計してください。"]
    else:
        lines += [f"評価者 **{scores['evaluator_count']}人**。入力済み{scores['observed_rating_cells']}項目、未入力{scores['missing_rating_cells']}項目。",
                  "方式平均/中央値は画像ごとの評価者平均を画像で等重み集計。欠測は除外し、方式間差は同じ画像・同じ評価者の入力が揃った組だけです。", ""]
        lines += markdown_table(["方式", *METRICS], [[r["method"], *[f"{number(r[k]['mean'])} / {number(r[k]['median'])} (画像n={r[k]['count']})" for k in METRICS]] for r in scores["method_scores"]])
        lines += ["", "画像ごとの方式比較（平均）:", ""]
        lines += markdown_table(["画像", "方式", *METRICS], [[r["image_id"], r["method"], *[number(r[k]["mean"]) for k in METRICS]] for r in scores["image_method_scores"]])
        lines += ["", f"Preferred（評価者×画像）: `{scores['preferred_counts']}`。", ""]
    for title, text in (
        ("9. CLIP / ImageBind比較", "同一画像・評価者の差はpaired_summaryを参照。Phase1のオンライン時間はCLIP約38.7ms / ImageBind約59.8ms。本実験は保存RawTextを使うためEncoder速度を再測定していません。"),
        ("10. Projection / Prototype比較", "paired_summaryにCLIP/IBそれぞれのProjection対Prototypeの差を保存。聴取未入力なら知覚的優劣は未確認。"),
        ("11. Oracle / Meanとの差", "同一画像・評価者で揃ったスコアのみの差を集計。Oracleは理論的品質上限ではなく、Meanは画像なしの対照です。"),
        ("12. Embedding指標と知覚結果", "Text/Mapper Cosine・RVQ6/12一致と画像×方式の平均スコアのPearson相関を保存。定数・3件未満は未定義。相関は記述的で独立サンプルを仮定した検定は行いません。"),
        ("13. 限界", "Valの開発用10画像・単一生成Seed・合成データ。Testや独立最終評価の代替ではありません。単独評価者の場合は個人のPilotです。数値だけで画像適合性を推定しません。"),
        ("14. 問いと次の実験", f"Q1: {len(manifests)}/{plan['clip_count']} WAVが出力検証を完了。保存音声は有限値、各クリップの独立初期化と適用条件を検証済みです。無音/過大振幅は第7節を参照し、これを知覚品質の成功とはみなしません。Q2/Q3/Q4: 聴取スコア入力後にMeanとの差・低RVQ一致例・Prototypeとの差を対応比較してください。Q5: 知覚と速度の交換条件はPhase1時間との記述比較に限定。Q6: T2を優先するかはこのPilotだけでは断定せず、聴取コメントと条件誤差を確認して独立した教師比較を設計してください。")):
        lines += ["", "## " + title, "", text]
    if scores and scores["evaluator_count"]:
        lines += ["", "対応比較（a−b、評価者内差を画像ごとに平均してから集計）:", ""]
        lines += markdown_table(["a", "b", "項目", "差平均", "差中央値", "画像数", "評価者内ペア数"],
            [[r["method_a"], r["method_b"], r["metric"], number(r["image_mean_differences"]["mean"]),
              number(r["image_mean_differences"]["median"]), r["image_mean_differences"]["count"], r["rating_pairs"]] for r in scores["paired_summary"]])
        diagnostics = {(m["image_id"], m["method"]): m for m in manifests}
        lines += ["", "低RVQ一致の例（先頭6段一致率≤1/6、未入力は除外。因果的な成功判定ではありません）:", ""]
        lines += markdown_table(["画像", "方式", "RVQ6一致", "画像適合平均", "人数"], [
            [r["image_id"], r["method"], number(diagnostics[(r["source_image_id"], r["method"])]["rvq6_match"]),
             number(r["image_music_fit"]["mean"]), r["image_music_fit"]["count"]]
            for r in scores["image_method_scores"] if r["image_music_fit"]["mean"] is not None
            and diagnostics[(r["source_image_id"], r["method"])]["rvq6_match"] <= 1/6])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def export_analysis(output, scores, score_paths, key):
    output.mkdir(parents=True, exist_ok=False)
    save(output / "scores_summary.json", scores)
    save(output / "score_sources.json", {"package_id": key["package_id"], "files": {str(Path(p).resolve()): digest(p) for p in score_paths}})
    table(output / "paired_differences.csv", scores["paired_differences"])
    table(output / "correlations.csv", scores["correlations"])
    flat = []
    for r in scores["image_method_scores"]:
        flat.append({"image_id": r["image_id"], "method": r["method"],
                     **{k + "_mean": r[k]["mean"] for k in METRICS},
                     **{k + "_count": r[k]["count"] for k in METRICS}})
    table(output / "image_method_scores.csv", flat)
