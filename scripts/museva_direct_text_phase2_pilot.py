#!/usr/bin/env python3
"""Phase 2 Pilot. Default is read-only dry-run; real inference requires opt-in."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
import traceback
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from projection.direct_text_data import read, save, digest, table
from projection.pilot_inputs import preflight, absolute
from projection.pilot_runtime import (prepare_run, verify_sources, real_models, generate_clips,
                                      verify_manifest, now)
from projection.pilot_listening import package
from projection.pilot_scores import load_scores, summarize, report, export_analysis


def completed_clips(root, plan):
    result = []
    for row in plan["selected"]:
        for method in plan["methods"]:
            f = root / "audio" / method / f"{row['id']}_{method}_seed0.json"
            if f.exists():
                m = verify_manifest(root, read(f), plan["signature"])
                if m["image_id"] != row["id"] or m["method"] != method:
                    raise ValueError("Manifest identity mismatch")
                result.append(m)
            elif (f.with_suffix(".wav").exists() or
                  list((root / "embeddings").glob(f"{row['id']}_{method}_seed0__*.npy")) or
                  list((root / "rvq").glob(f"{row['id']}_{method}_seed0__*.npy"))):
                raise ValueError("Unsealed partial clip exists; choose a new Run directory before inference")
    return result


def verify_complete_run(root):
    plan, summary = read(root / "config/plan.json"), read(root / "summary.json")
    if summary["status"] != "complete" or summary["signature"] != plan["signature"]:
        raise ValueError("Completed Run required before score aggregation")
    manifests = completed_clips(root, plan)
    if len(manifests) != plan["clip_count"]:
        raise ValueError("Missing completed clips")
    for relative, sha in summary["files"].items():
        path = (root / relative).resolve()
        if root.resolve() not in path.parents or digest(path) != sha:
            raise ValueError("Run artifact checksum mismatch")
    if digest(summary["report"]) != summary["report_sha256"]:
        raise ValueError("Original generation report checksum mismatch")
    key = package(root, plan, manifests)  # Verifies existing public package.
    if key["package_id"] != summary["package_id"]:
        raise ValueError("Listening package identity differs from completed Run")
    return plan, manifests, key


def execute(root, report_path, plan, raw, refs, choices):
    if report_path.exists() and not (root / "summary.json").exists():
        raise ValueError("Report already exists; choose new --output and --report, never overwrite")
    prepare_run(root, plan)
    if (root / "summary.json").exists():
        verify_complete_run(root)
        print("Verified existing completed Run; no model inference:", root)
        return
    attempt = root / "logs" / ("execution_" + uuid.uuid4().hex[:12])
    attempt.mkdir()
    save(attempt / "started.json", {"time": now(), "signature": plan["signature"]})
    try:
        verify_sources(plan)
        manifests = completed_clips(root, plan)
        if len(manifests) != plan["clip_count"]:
            music, mrt, reserved, initialization = real_models(plan)
            save(attempt / "model_initialization.json", initialization)
            manifests = generate_clips(root, plan, raw, refs, choices, music, mrt, reserved)
            del mrt, music
        verify_sources(plan)
        key = package(root, plan, manifests)
        verify_sources(plan)
        diagnostics = root / "evaluation/diagnostics.json"
        numerical = root / "evaluation/diagnostics.csv"
        if not diagnostics.exists():
            save(diagnostics, manifests)
        elif read(diagnostics) != manifests:
            raise ValueError("Existing diagnostics differ")
        if not numerical.exists():
            table(numerical, [{k: m[k] for k in ("image_id", "method", "text_norm", "text_cosine", "mapper_unit_norm",
                    "mapper_cosine", "rvq6_match", "rvq12_match", "generation_seconds")} | m["audio"] for m in manifests])
        report(report_path, root, plan, manifests)
        files = {str(f.relative_to(root)): digest(f) for name in ("config", "selected_images", "embeddings", "rvq", "audio", "listening")
                 for f in (root / name).rglob("*") if f.is_file()}
        files.update({str(f.relative_to(root)): digest(f) for f in (root / "evaluation").iterdir() if f.is_file()})
        save(root / "summary.json", {"status": "complete", "signature": plan["signature"], "mode": plan["mode"],
            "finished": now(), "clip_count": len(manifests), "listening_status": "未実施", "package_id": key["package_id"],
            "report": str(report_path), "report_sha256": digest(report_path), "files": files,
            "silent_wavs": sum(m["audio"]["silent"] for m in manifests),
            "overrange_wavs": sum(m["audio"]["clipping_or_overrange"] for m in manifests)})
        save(attempt / "complete.json", {"time": now(), "status": "complete"})
        print("Complete:", root, "\nListening:", root / "listening/index.html", "\nReport:", report_path)
    except BaseException as exc:
        save(attempt / "failed.json", {"time": now(), "status": "failed", "error": str(exc), "traceback": traceback.format_exc()})
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--dry-run", action="store_true")
    modes.add_argument("--smoke-run", action="store_true")
    modes.add_argument("--run", action="store_true")
    modes.add_argument("--aggregate", action="store_true", help="Only deblind/aggregate exported ratings; no model loading")
    parser.add_argument("--config", default="projection/configs/direct_text/museva_phase2_pilot.json")
    parser.add_argument("--output", help="New output root, or completed Run root for --aggregate")
    parser.add_argument("--report", help="New Markdown report path (never overwritten)")
    parser.add_argument("--audit-output", help="Dry-run only: write static plan to a NEW directory")
    parser.add_argument("--scores", nargs="+", help="JSON/CSV exports, one latest file per evaluator")
    args = parser.parse_args(argv)
    config = read(absolute(args.config))
    mode = "smoke" if args.smoke_run else "main"
    root = absolute(args.output or config["smoke_output" if mode == "smoke" else "output"])
    phase1 = absolute(config["phase1"])
    # Never write under pretrained/cached data or either source dataset.
    protected = [phase1, absolute(config["musiccoca"]), ROOT.parent / "models", ROOT.parent.parent / "dataset"]
    for p in protected:
        if root == p or p in root.parents or root in p.parents:
            parser.error("Output overlaps a protected input directory")
    def check_report(path):
        if any(path == p or p in path.parents for p in [*protected, root / "listening"]):
            parser.error("Reports must stay outside protected inputs and blind listening tree")
    if args.aggregate:
        if not args.scores:
            parser.error("--aggregate requires --scores JSON/CSV ...")
        plan, manifests, key = verify_complete_run(root)
        rows, preferences = load_scores(args.scores, key)
        scores = summarize(rows, preferences, key, manifests, plan["methods"])
        tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:6]
        output = root / "evaluation" / ("scores_" + tag)
        report_path = absolute(args.report) if args.report else output / "report.md"
        check_report(report_path)
        if report_path.exists():
            parser.error("Report exists; use a new path")
        export_analysis(output, scores, args.scores, key)
        table(output / "deblinded_ratings.csv", rows)
        report(report_path, root, plan, manifests, scores)
        print(json.dumps({"output": str(output), "report": str(report_path), "evaluators": scores["evaluator_count"],
                          "listening_status": scores["listening_status"]}, ensure_ascii=False, indent=2))
        return 0
    if args.scores:
        parser.error("--scores is only for --aggregate")
    if args.audit_output and (args.run or args.smoke_run):
        parser.error("--audit-output is dry-run only")
    report_path = absolute(args.report or (str(root / "report.md") if args.output else config["smoke_report" if mode == "smoke" else "report"]))
    check_report(report_path)
    print("Static preflight: no model construction/inference. Validating SHA and saved contracts...", flush=True)
    plan, raw, refs, choices = preflight(config, mode)
    existing_parent = root.parent
    while not existing_parent.exists():
        existing_parent = existing_parent.parent
    disk = shutil.disk_usage(existing_parent)
    estimated_bytes = plan["frames"] * 1920 * 2 * 4 * plan["clip_count"] * 3 + 128 * 1024**2
    collision = "new"
    if root.exists():
        if not (root / "config/plan.json").exists() or read(root / "config/plan.json")["signature"] != plan["signature"]:
            raise ValueError("Output collision: choose --output NEW_DIRECTORY")
        collision = "exact signature; completed clip checksums verified before reuse"
        completed_clips(root, plan)
    if report_path.exists() and not (root / "summary.json").exists():
        raise ValueError("Report collision: choose new --report path")
    if disk.free < estimated_bytes and not (root / "summary.json").exists():
        raise ValueError("Insufficient free disk for original WAVs, attempt records and blind copies")
    print(json.dumps({"mode": mode, "dry_run": not (args.run or args.smoke_run), "output": str(root),
        "collision": collision, "signature": plan["signature"], "frames": plan["frames"], "seconds": plan["seconds"],
        "generation_seed": 0, "mapper_seed": 0, "methods": plan["methods"], "clips": plan["clip_count"],
        "validated_source_files": len(plan["sources"]), "selected_images": [
            {k: r[k] for k in ("id", "genre", "emotion", "arousal")} for r in plan["selected"]],
        "gpu_inventory": plan["environment"]["gpu"],
        "estimated_output_bytes": estimated_bytes, "free_disk_bytes": disk.free}, ensure_ascii=False, indent=2), flush=True)
    if not (args.run or args.smoke_run):
        if args.audit_output:
            audit = absolute(args.audit_output)
            if audit == root or root in audit.parents or any(audit == p or p in audit.parents for p in protected):
                parser.error("Audit output must be separate from experiment/protected inputs")
            audit.mkdir(parents=True, exist_ok=False)
            save(audit / "plan.json", plan)
            save(audit / "dry_run.json", {"status": "passed", "model_inference": False, "time": now()})
        return 0
    execute(root, report_path, plan, raw, refs, choices)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print("FAILED:", error, file=sys.stderr)
        raise
