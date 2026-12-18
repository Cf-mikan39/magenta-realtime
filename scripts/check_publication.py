#!/usr/bin/env python3
"""Read-only publication audit. Reports locations, never matched secret values."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
TEXT_LIMIT = 8 * 1024 * 1024
PATTERNS = {
    'google_api_key': rb'AIza[0-9A-Za-z_-]{35}',
    'github_token': rb'(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{50,})',
    'private_key': rb'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----',
    'aws_access_key': rb'(?:AKIA|ASIA)[A-Z0-9]{16}',
    'slack_token': rb'xox[baprs]-[0-9A-Za-z-]{20,}',
}


def git(*args):
    return subprocess.check_output(['git', '-C', str(ROOT), *args])


def scan(data, path):
    """Known formats only; neither return nor log a matched credential."""
    if len(data) > TEXT_LIMIT or b'\0' in data:
        return []
    return [{'path': path, 'line': data.count(b'\n', 0, m.start()) + 1,
             'kind': kind, 'severity': 'error'}
            for kind, pattern in PATTERNS.items() for m in re.finditer(pattern, data)]


def private_path(path):
    p = Path(path)
    parts = p.parts
    return (bool(parts and parts[0] in ('outputs', 'models', 'checkpoints', 'dataset', 'datasets'))
            or path.startswith('docs/internal/')
            or p.name == '.env' or p.name.startswith('.env.') and p.name != '.env.example'
            or p.name.startswith('cookies') and p.suffix == '.txt'
            or bool(re.fullmatch(r'AGENTS\d*\.md', p.name)))


def history():
    entries = git('rev-list', '--objects', '--all').decode().splitlines()
    proc = subprocess.Popen(['git', '-C', str(ROOT), 'cat-file', '--batch'],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    issues, docs = [], set()
    count = 0
    try:
        for line in entries:
            oid, _, name = line.partition(' ')
            proc.stdin.write((oid + '\n').encode())
            proc.stdin.flush()
            header = proc.stdout.readline().decode().split()
            if len(header) != 3:
                raise RuntimeError('Git object stream unavailable')
            _, kind, raw_size = header
            size = int(raw_size)
            if size <= TEXT_LIMIT:
                data = proc.stdout.read(size)
            else:
                remaining = size
                while remaining:
                    block = proc.stdout.read(min(remaining, 1024 * 1024))
                    if not block:
                        raise RuntimeError('Truncated Git object stream')
                    remaining -= len(block)
                data = b''
            if proc.stdout.read(1) != b'\n':
                raise RuntimeError('Git object framing differs')
            if kind != 'blob':
                continue
            count += 1
            issues += scan(data, 'history:' + name)
            if name in ('docs/audio_embedding_baseline.md', 'docs/image_audio_projection.md',
                        'docs/projection_real_model_validation.md'):
                docs.add(name)
            if size > 100 * 1024 * 1024:
                issues.append({'path': 'history:' + name, 'kind': 'file_over_100_MiB', 'severity': 'error'})
    finally:
        proc.stdin.close()
        proc.stdout.close()
        proc.wait()
    issues += scan(git('log', '--all', '--format=%B'), 'history:commit_messages')
    return {'blobs_checked': count, 'issues': issues, 'research_document_paths_still_in_history': sorted(docs)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--history', action='store_true', help='Also inspect all locally reachable history; no fetch')
    args = parser.parse_args()
    files = sorted(set(git('ls-files', '--cached', '--others', '--exclude-standard', '-z').decode().split('\0')) - {''})
    result = {'scope': 'Tracked plus untracked nonignored files in this Git root',
              'candidate_paths': len(files), 'issues': [], 'environment_path_warnings': [],
              'large_files': [], 'history': None,
              'limitations': 'Known credential formats only; binary/media, arbitrary passwords and third-party rights need separate review. Ignoring a file does not remove old commits.'}
    for name in files:
        path = ROOT / name
        if private_path(name):
            result['issues'].append({'path': name, 'kind': 'private_file_in_public_candidates', 'severity': 'error'})
        if not path.is_file():
            continue  # A registered submodule is a directory, not vendored files.
        if path.is_symlink() and not path.resolve().is_relative_to(ROOT):
            result['issues'].append({'path': name, 'kind': 'symlink_outside_repository', 'severity': 'error'})
            continue
        size = path.stat().st_size
        if size > 10 * 1024 * 1024:
            result['large_files'].append({'path': name, 'bytes': size})
        if size > 100 * 1024 * 1024:
            result['issues'].append({'path': name, 'kind': 'file_over_100_MiB', 'severity': 'error'})
        if size > TEXT_LIMIT:
            continue
        data = path.read_bytes()
        result['issues'] += scan(data, name)
        if b'\0' not in data and re.search(rb'/(?:disk/fs1|home/usrs)/', data):
            result['environment_path_warnings'].append(name)
    if args.history:
        result['history'] = history()
    errors = result['issues'] + (result['history']['issues'] if result['history'] else [])
    result['status'] = 'review_required' if errors else 'no_known_secret_or_excluded_artifact_detected'
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return bool(errors)


if __name__ == '__main__':
    sys.exit(main())
