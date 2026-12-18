"""Completed-artifact-only Phase 1 comparison tables/plots/report; no models."""

from pathlib import Path
import numpy as np

from projection.direct_text_data import read, save, table


def collect(root):
  root = Path(root)
  t = read(root / "evaluation/text/text_metrics.json")
  m = read(root / "evaluation/mapper/mapper_metrics.json")
  if t["dataset_fingerprint"] != m["dataset_fingerprint"] or t["output_space"] != "musiccoca_text_raw":
    raise ValueError("Inconsistent/incorrect evaluation spaces")
  training = {n: read(root / n / "summary.json") for n in ("clip", "imagebind")}
  if any(v["status"] != "complete" for v in training.values()):
    raise ValueError("Incomplete training is not reportable as complete")
  return t, m, training, read(root / "evaluation/latency.json"), read(root / "dataset_audit/audit.json")


def plots(root):
  import matplotlib
  matplotlib.use("Agg")
  import matplotlib.pyplot as plt
  root = Path(root)
  out = root / "comparison"; out.mkdir(exist_ok=False)
  t, m, _, latency, _ = collect(root)
  fig, axes = plt.subplots(1, 2, figsize=(11, 4))
  for ax, name in zip(axes, ("clip", "imagebind")):
    h = read(root / name / "history.json")
    for split in ("train", "val"):
      ax.plot([r["epoch"] for r in h], [r[split + "_loss"] for r in h], label=split)
    ax.set(title=name, xlabel="Epoch", ylabel="Weighted Raw Text loss"); ax.legend()
  fig.tight_layout(); fig.savefig(out / "loss.png", dpi=160); plt.close(fig)
  names = ["mean_text", "clip", "imagebind", "clip_prototype", "imagebind_prototype"]
  fig, axes = plt.subplots(1, 2, figsize=(12, 4))
  for ax, key in zip(axes, ("mse", "cosine")):
    ax.bar(names, [t["splits"]["val"][n]["embedding"][key] for n in names])
    ax.set(title="Validation " + key); ax.tick_params(axis="x", rotation=25)
  fig.tight_layout(); fig.savefig(out / "text_metrics.png", dpi=160); plt.close(fig)
  names = ["mean_text", "clip", "imagebind", "clip_shuffled", "imagebind_shuffled"]
  fig, ax = plt.subplots(figsize=(9, 4))
  ax.bar(names, [m["conditions"][n]["rvq"]["position_match_first6"] for n in names])
  ax.set(ylabel="RVQ first-6 positional agreement", title="Validation: fixed Mapper seed0 / Unit input to RVQ")
  ax.tick_params(axis="x", rotation=20)
  fig.tight_layout(); fig.savefig(out / "rvq6.png", dpi=160); plt.close(fig)
  fig, ax = plt.subplots(figsize=(6, 4))
  ax.bar(list(latency["models"]), [r["warm"]["image_to_rvq"]["median_seconds"] * 1000 for r in latency["models"].values()])
  ax.set(ylabel="ms", title="Warm image-to-RVQ incl. IPC (batch=1)")
  fig.tight_layout(); fig.savefig(out / "latency.png", dpi=160); plt.close(fig)


def report(root, destination):
  root, destination = Path(root), Path(destination)
  t, m, training, latency, audit = collect(root)
  cfg = read(root / "run_config.json")
  out = root / "comparison"
  if not (out / "loss.png").is_file():
    raise ValueError("Plots not completed")
  comparisons = []
  for split, methods in t["splits"].items():
    for name, metrics in methods.items():
      r = metrics["retrieval"]
      comparisons.append({"split": split, "method": name, **metrics["embedding"],
          "gallery_size": r["gallery_size"], "r1": r["recall"]["1"], "r5": r["recall"]["5"], "r10": r["recall"]["10"],
          "random_r1": r["random_expected_recall"]["1"], "random_r5": r["random_expected_recall"]["5"]})
  table(out / "text_comparison.csv", comparisons)
  mapped = []
  for name, v in m["conditions"].items():
    rvq = v["rvq"]
    mapped.append({"method": name, "cosine": v["embedding"]["cosine"], "l2": v["embedding"]["l2_distance"],
                   "variance": v["embedding"]["predicted_variance"], "raw_norm_mean": v["raw_norm_mean"],
                   "unit_norm_mean": v["unit_norm_mean"],
                   **{k: rvq[k] for k in ("position_match_first6", "position_match_all12", "sequence_exact_first6", "sequence_exact_all12", "unique_sequences_first6", "unique_sequences_all12", "mean_entropy_first6")}})
  table(out / "mapper_comparison.csv", mapped)
  save(out / "comparison.json", {"text": comparisons, "mapper": mapped, "training": training, "latency": latency})
  val = t["splits"]["val"]
  lines = ["# MUSE-VA Direct-Text Phase 1 結果（AGENTS17）", "",
           "本レポートは実行済み成果物から生成しています。音楽生成・聴取・Test評価は未実施です。", "",
           f"出力: `{root}`。実行環境・モデルSHA・作業ツリー状態は `environment.json` を参照。", "",
           "## 1. 目的と構成", "",
           "画像→凍結CLIP/ImageBind→MLP→MusicCoCa Raw Text768→既存Mapper Seed0→Unit→RVQ。学習はMLPだけで、Mapperへの逆伝播はありません。", "",
           "## 2. データと教師テキスト分析", "",
           "| Split | 画像行数 | 注釈グループ | Tags平均token | Tags切詰め | Caption切詰め |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
  for split, a in audit["splits"].items():
    lines.append(f"| {split} | {a['count']} | {a['groups']} | {a['text']['music_tags']['body_tokens']['mean']:.2f} | {a['text']['music_tags']['truncated_count']} | {a['text']['music_caption']['truncated_count']} |")
  lines += ["", "TeacherはT1/music_tags/full、外側空白除去だけです。本文上限127token＋SOS。T2は共通規則による静的分析だけで、T3も学習していません。", "",
            "## 3. 学習条件", ""]
  for name in ("clip", "imagebind"):
    c = read(root / f"resolved_{name}.json")
    lines += [f"- {name}: Projection=`{c['projection']}`、Loss=`{c['loss']}`、Training=`{c['training']}`。"]
  lines += ["", "Schedulerなし。Raw教師・出力正規化なし。各モデル自身のValidation LossでBest選択。", "",
            "## 4. 学習結果", "", "| モデル | Best Epoch | 最終Epoch | Best Val Loss |", "| --- | ---: | ---: | ---: |"]
  for name, s in training.items():
    lines.append(f"| {name} | {s['best_epoch']} | {s['last_epoch']} | {s['best_val_loss']:.6f} |")
  lines += ["", "## 5〜7. Mean Text・再現精度・ノルムと分散", "",
            "中心化は共通のTrain教師平均。MeanのCentered Cosineが未定義の場合は0とみなさず除外します。", "",
            "| Split | 方式 | MSE | Cosine | Centered Cosine | ノルム予測/教師 | 分散比 |", "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
  def fmt(v):
    return "未定義" if v is None else f"{v:.6f}"
  for row in comparisons:
    lines.append(f"| {row['split']} | {row['method']} | {fmt(row['mse'])} | {fmt(row['cosine'])} | {fmt(row['centered_cosine'])} | {row['predicted_norm_mean']:.3f}/{row['teacher_norm_mean']:.3f} | {fmt(row['variance_ratio'])} |")
  lines += ["", "## 8. Retrieval", "",
            "GalleryはSplit内の有効token列で重複排除した教師候補。全方式が同じGalleryを使用し、画像または注釈グループに既知の複数正例を許容します。画像内容ごとに1クエリ。", "",
            "| Split | 方式 | Gallery | R@1 | R@5 | R@10 | Random R@1/R@5 |", "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
  for row in comparisons:
    lines.append(f"| {row['split']} | {row['method']} | {row['gallery_size']} | {row['r1']:.6f} | {row['r5']:.6f} | {row['r10']:.6f} | {row['random_r1']:.6f}/{row['random_r5']:.6f} |")
  lines += ["", "PrototypeはTrain画像特徴の最近傍から実Textを選択。クエリ正解は使わず、Train自身・同じ注釈グループ・同じ画像を除外。", "",
            "## 9〜11. Mapper後・RVQ・対照", "",
            "すべてSeed0。主RVQ入力はMapper Unitです。Rawはノルム診断用で、RawをRVQ主条件へ混ぜていません。Shuffledはグループと画像が同じ組を避ける固定置換です。", "",
            "| 方式 | Oracle Cosine | Unit分散 | Rawノルム | RVQ6位置一致 | RVQ12位置一致 | RVQ6完全一致 | 列種類6/12 |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
  for row in mapped:
    lines.append(f"| {row['method']} | {row['cosine']:.6f} | {row['variance']:.6g} | {row['raw_norm_mean']:.3f} | {row['position_match_first6']:.6f} | {row['position_match_all12']:.6f} | {row['sequence_exact_first6']:.6f} | {row['unique_sequences_first6']}/{row['unique_sequences_all12']} |")
  lines += ["", "全段のEntropy／token種類数／ヒストグラムはmapper_metrics.json、TextとMapper誤差の関係はtext_mapper_relationship.csvを参照。Token一致は条件再現の診断で、音楽品質ではありません。", "",
            "## 12. 推論時間", "",
            "特徴抽出キャッシュのbatch timingとは別に、同じ1画像をbatch1で毎回decode・encodeして計測しています。Warmは設定回数、Coldは新規インスタンスの初回。", "",
            "| 方式 | 処理 | Warm中央値ms | Warm p95 ms |", "| --- | --- | ---: | ---: |"]
  for name, v in latency["models"].items():
    for component, times in v["warm"].items():
      lines.append(f"| {name} | {component} | {times['median_seconds']*1000:.3f} | {times['p95_seconds']*1000:.3f} |")
  lines += ["", "全体時間は画像Encoder/MLPと永続LiteRTプロセス間のJSON IPCを含む実測値です。初期化時間と初回時間はlatency.jsonに別記。Phase0は事前Text入力のCPU測定であり、画像やIPCを含まず、直接同一条件の速度比較とはしません。MRT2稼働中の競合は未確認です。", "",
            "## 13. Direct-Audioとの共通点・相違点", "",
            "MLP構造・初期Loss・学習条件は旧Baselineに合わせました。教師はRaw AudioではなくRaw Textで、データセットと学習対象も異なります。旧Art2Musとの数値差を純粋な方式優劣とは扱いません。", "",
            "## 14. 次の実験とQ1〜Q7", ""]
  for name in ("clip", "imagebind"):
    e, mean = val[name]["embedding"], val["mean_text"]["embedding"]
    lines += [f"**Q1/Q2・{name}:** Validation MSE={e['mse']:.6f}（Mean={mean['mse']:.6f}）、Cosine={e['cosine']:.6f}、分散比={fmt(e['variance_ratio'])}、ノルム={e['predicted_norm_mean']:.3f}/{e['teacher_norm_mean']:.3f}。平均への集中はこれらの量を併せて判断し、MSEだけで成功としません。", ""]
  lines += ["**Q3:** Text再現とMapper/RVQ再現は別指標です。上記比較と誤差関係CSVを参照し、Text Cosineの高さだけでRVQの保持を断定しません。", "",
            "**Q4:** Mean・Shuffled・Prototypeとの同一Gallery/同一画像上の差を確認してください。単一Seedの結果で統計的有意差や知覚的意味適合は未確認です。", "",
            "**Q5:** BPM・調性・楽器は画像から一意に決まらない可能性がありますが、今回T1だけなので難しさの原因とは断定できません。", "",
            "**Q6:** 次は共通規則で具体性を下げるT2との対照を第一候補にします。T3はCaptionの切詰めと保持内容を確認した上で別比較にします。未学習のT2/T3の優劣は未確認です。", "",
            "**Q7:** Mean/Shuffledを上回る条件反応がある方式は、小規模な音楽生成・聴取評価の候補です。RVQ一致だけでは品質の根拠として十分ではなく、進行の自動承認や音楽生成は行っていません。", "",
            "図表・比較CSV/JSONは出力先comparison/、学習履歴・Best・W&B状態は各モデルのディレクトリを参照してください。", ""]
  destination.parent.mkdir(parents=True, exist_ok=True)
  with destination.open("x", encoding="utf-8") as file:
    file.write("\n".join(lines))
