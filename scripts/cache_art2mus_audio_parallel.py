"""Partition unique Audio intervals, call existing cache_audio, merge unchanged arrays.

Each subprocess has its own default single-thread TFLite interpreters. All input
labels and pair IDs are preserved. The final manifest uses the full fixed CSV.
"""

import argparse
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from projection.cache import Cache, prepare_pairs, finish_cache
from projection.common import fingerprint, write_json, sha256
from projection.dataset import write_pairs
from scripts import art2mus_projection_experiment as runner


def partition(pairs, hashes, workers):
  unique = OrderedDict()
  for pair in pairs:
    key = fingerprint([hashes[pair.audio_path], pair.start_seconds, pair.duration_seconds])
    unique.setdefault(key, []).append(pair)
  shards = [[] for _ in range(min(workers, len(unique))) ]
  for index, group in enumerate(unique.values()):
    shards[index % len(shards)].extend(group)
  return shards


def merge(csv_path, shards, output_dir):
  pairs, _ = prepare_pairs(csv_path)
  entries, refs, contract = {}, {}, None
  # Validate every source manifest and array before publishing a merged cache.
  caches = [Cache(directory, "audio") for directory in shards]
  for cache in caches:
    if contract is None:
      contract = cache.manifest["contract"]
    if contract != cache.manifest["contract"]:
      raise ValueError("Audio shards use different model/preprocessing contracts")
    if set(entries) & set(cache.manifest["entries"]) or set(refs) & set(cache.manifest["refs"]):
      raise ValueError("Duplicate interval or pair across shards")
    for key, entry in cache.manifest["entries"].items():
      cache.array(entry["windows"], entry["sha256"]["windows"], entry["windows_shape"])
      cache.array(entry["mean"], entry["sha256"]["mean"], (768,))
      entries[key] = entry
    refs.update(cache.manifest["refs"])
  if set(refs) != {p.pair_id for p in pairs}:
    raise ValueError("Merged Audio shards do not cover the fixed CSV")
  from projection.common import new_directory
  root = new_directory(output_dir)
  (root / "features").mkdir()
  for cache in caches:
    for entry in cache.manifest["entries"].values():
      for kind in ("windows", "mean"):
        relative = entry[kind]
        shutil.copy2(cache.root / relative, root / relative)
        if sha256(root / relative) != entry["sha256"][kind]:
          raise ValueError("Audio array changed during merge")
  return finish_cache(root, "audio", pairs, contract, entries, refs)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--csv", required=True, type=Path)
  parser.add_argument("--output-dir", required=True, type=Path)
  parser.add_argument("--work-dir", required=True, type=Path)
  parser.add_argument("--workers", type=int, default=16)
  args = parser.parse_args()
  if args.workers < 1 or args.workers > 16:
    parser.error("workers must be 1..16")
  started = time.perf_counter()
  pairs, hashes = prepare_pairs(args.csv)
  groups = partition(pairs, hashes, args.workers)
  args.work_dir.mkdir(parents=True, exist_ok=True)
  work = args.work_dir.resolve()
  shard_dirs = []
  jobs = []
  for index, group in enumerate(groups):
    csv = work / f"shard_{index:02d}.csv"
    if not csv.exists():
      write_pairs(csv, group)
    else:
      from projection.dataset import read_pairs
      if read_pairs(csv) != group:
        raise ValueError("Existing shard has different pairs")
    directory = work / f"cache_{index:02d}"
    shard_dirs.append(directory)
    jobs.append((index, csv, directory))
  def extract(job):
    index, csv, directory = job
    runner.step(work, f"audio_{index:02d}", runner.MRT,
        [str(REPO / "scripts/art2mus_projection_experiment.py"), "worker-cache", "--kind", "audio",
         "--csv", csv, "--output-dir", directory, "--device", "cpu"])
  with ThreadPoolExecutor(max_workers=args.workers) as pool:
    list(pool.map(extract, jobs))
  result = merge(args.csv, shard_dirs, args.output_dir)
  write_json(args.output_dir / "extraction_profile.json", {"parallel_workers": args.workers,
      "total_worker_seconds": time.perf_counter() - started, "shards": [str(p) for p in shard_dirs],
      "unique_features": len(result["entries"]),
      "windows": sum(e["windows_shape"][0] for e in result["entries"].values()),
      "numerics": "existing MusicCoCa/cache_audio in independent processes; no model/thread/precision changes"})


if __name__ == "__main__":
  main()
