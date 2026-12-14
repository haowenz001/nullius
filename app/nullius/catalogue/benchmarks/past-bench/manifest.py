"""Export a pinned PAST family selection without starting services or an agent.

python manifest.py --upstream CLEAN_CHECKOUT --scope full --output manifest.json
Cases are family IDs. Episode order is always the publisher's manifest order.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import yaml

HERE = Path(__file__).resolve().parent
SMOKE = 'SM01_preference_adoption'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inside(root, path):
    path = path.resolve(strict=True)
    if not path.is_relative_to(root):
        raise ValueError('manifest path leaves the pinned upstream')
    return path


def family_records(root):
    """Read only published sequences, including each episode's state policy."""
    records = {}
    for path in sorted((root / 'configs/self_evolve_v2').glob('*_only.yaml')):
        data = yaml.safe_load(path.read_text())
        episodes = data.get('episodes') or []
        families = {e['family_id'] for e in episodes}
        if len(families) != 1:
            raise ValueError(f'{path.name}: expected exactly one family')
        family = families.pop()
        if family in records:
            raise ValueError(f'duplicate family {family}')
        labels, anchors, rows = set(), set(), []
        for index, entry in enumerate(episodes):
            task_path = inside(root, path.parent / entry['task'])
            if task_path.is_dir():
                task_path = inside(root, task_path / 'task.yaml')
            task = yaml.safe_load(task_path.read_text())
            label = entry.get('label') or task_path.parent.name
            if label in labels:
                raise ValueError(f'{family}: duplicate episode {label}')
            labels.add(label)
            mode = entry.get('history_mode', 'continue')
            if mode not in ('continue', 'fresh', 'from_anchor'):
                raise ValueError(f'{family}: unknown history mode {mode}')
            load = entry.get('history_load_anchor') or ''
            if mode == 'from_anchor' and (not load or load not in anchors):
                raise ValueError(f'{family}: missing history anchor {load}')
            save = entry.get('history_save_anchor') or ''
            if save:
                anchors.add(save)
            assets = {}
            for item in sorted(task_path.parent.rglob('*')):
                if item.is_file() and '__pycache__' not in item.parts:
                    asset = inside(root, item)
                    assets[str(asset.relative_to(root))] = sha(asset)
            # Environment defaults in the pinned models/task.py.
            environment = task.get('environment') or {}
            rows.append({'index': index, 'label': label, 'task_id': task['task_id'],
                'task': str(task_path.relative_to(root)), 'stage': entry['stage'],
                'bucket': entry['bucket'], 'fresh_session': bool(entry.get('requires_fresh_session')),
                'persistence_allowed': bool(entry.get('persistence_allowed', True)),
                'history_mode': mode, 'save_anchor': save, 'load_anchor': load,
                'reflection_required': bool(entry.get('reflection_required')),
                'initial_home_fixture_dir': entry.get('initial_home_fixture_dir') or '',
                'preseed_artifacts_dir': entry.get('preseed_artifacts_dir') or '',
                'timeout_seconds': environment.get('timeout_seconds', 300),
                'max_turns': environment.get('max_turns', 20),
                'tools': [t['name'] for t in task.get('tools') or []], 'files_sha256': assets})
        records[family] = {'family': family, 'manifest': str(path.relative_to(root)),
            'manifest_sha256': sha(path), 'episodes': rows}
    if not records:
        raise ValueError('no published family sequences')
    return records


def build(upstream, scope, cases=()):
    root = Path(upstream).resolve(strict=True)
    standard = json.loads((HERE / 'standard.json').read_text())
    revision = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
    if revision != standard['upstream']['tested']:
        raise ValueError('upstream HEAD differs from standard.json tested revision')
    if subprocess.check_output(['git', '-C', str(root), 'status', '--porcelain'], text=True).strip():
        raise ValueError('upstream checkout is dirty')
    all_records = family_records(root)
    if scope == 'full':
        chosen = sorted(all_records)
    elif scope == 'smoke':
        chosen = [SMOKE]
    else:
        chosen = sorted(cases)
        if not chosen or len(chosen) != len(set(chosen)):
            raise ValueError('cases requires distinct family IDs')
    if scope != 'cases' and cases:
        raise ValueError('cases are only valid with --scope cases')
    unknown = set(chosen) - all_records.keys()
    if unknown:
        raise ValueError('unknown families: ' + ', '.join(sorted(unknown)))
    records = [all_records[f] for f in chosen]
    files = list((root / 'src/past_bench/graders').rglob('*.py'))
    files += [root / p for p in ('src/past_bench/models/scoring.py',
                                'src/past_bench/runner/self_evolve.py', 'src/past_bench/cli.py')]
    return {'schema': 'past-bench.selection/v1', 'upstream_revision': revision,
        'scope': scope, 'family_count': len(records),
        'episode_count': sum(len(f['episodes']) for f in records),
        'evaluation_count': sum(e['bucket'] == 'evaluation' for f in records for e in f['episodes']),
        'families': records,
        'grader_sha256': {str(p.relative_to(root)): sha(p) for p in sorted(files)},
        'adapter_sha256': {p.name: sha(p) for p in sorted(HERE.glob('*.py'))},
        'controls': {'isolated': 'each evaluation episode in its own unit/home/workspace',
                     'nop': 'workspace reset only; DM memory-off is unproven'},
        'execution_status': 'NOT_RUN', 'conformance_proven': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--upstream', required=True, type=Path)
    parser.add_argument('--scope', choices=('full', 'smoke', 'cases'), required=True)
    parser.add_argument('--cases', nargs='*', default=[])
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    result = build(args.upstream, args.scope, args.cases)
    args.output.write_text(json.dumps(result, sort_keys=True, indent=2) + '\n')
    print(json.dumps({k: result[k] for k in ('scope', 'family_count', 'episode_count', 'evaluation_count')}))


if __name__ == '__main__':
    main()
