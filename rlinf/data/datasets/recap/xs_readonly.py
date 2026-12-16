"""XS / RLinf: read-only preflight and explicit task lookup. No training at import.
Run with the RLinf interpreter: python -B xs_readonly.py DATASET_ROOT
"""
import argparse
import importlib.metadata
import json
from pathlib import Path
import re

# Exact instruction text from the supplied EXP-004 A/B manifests.
INSTRUCTIONS = {'Step1_R1': 'Pick up the first wire harness from the right on the rack with your right gripper and hold it.',
 'Step1_R2': 'Find the second wire harness from the right, take it off the rack with your right gripper, and keep holding it.',
 'Step1_R3': 'Use your right gripper to grasp the harness in slot 3 from the right, remove it from the rack, and do not release it.',
 'Step1_R4': 'Take the fourth wire harness from the right off the rack with your right gripper and keep holding it.',
 'Step1_R5': 'Remove the fifth wire harness from the right on the hanging rack with your right gripper and keep it in your grasp.',
 'Step2': 'Use both grippers to place the wire harness on the inspection fixture, then release it and return both arms to their home poses.',
 'Step3': 'Use both grippers to remove the wire harness from the inspection fixture, then keep holding it with the right gripper.',
 'Step4_R1': 'Place the wire harness into the first retaining clip from the right on the hanging rack using your right gripper, release it, and move '
             'your right arm back to its home pose.',
 'Step4_R2': 'Find the second retaining clip from the right on the hanging rack, secure the wire harness in it with your right gripper, then let go '
             'and return your right arm to its home pose.',
 'Step4_R3': 'Use your right gripper to put the wire harness back into retaining clip number three from the right on the hanging rack, then release '
             'the harness and return your right arm to its home pose.',
 'Step4_R4': 'Return the wire harness to the fourth retaining clip from the right on the hanging rack with your right gripper, then release it and '
             'bring your right arm back to its home pose.',
 'Step4_R5': 'With your right gripper, secure the wire harness in the fifth retaining clip from the right on the hanging rack. Release the harness '
             'and move your right arm back to its home pose.'}


def instruction(task_id):
    """Choose an explicit semantic task per single-task source, never by local index alone."""
    return INSTRUCTIONS[task_id]


def from_task_table(path):
    """Use only with samples whose task_index belongs to THIS table."""
    import pandas as pd
    table = pd.read_parquet(path)
    if 'task' not in table.columns and table.index.name == 'task':
        table = table.reset_index()
    if not {'task', 'task_index'} <= set(table.columns):
        raise ValueError('Expected task and task_index')
    result = {}
    for idx, text in zip(table['task_index'], table['task']):
        if not isinstance(text, str) or not text.strip() or int(idx) in result:
            raise ValueError(f'Missing or ambiguous task at index {idx}')
        result[int(idx)] = text
    return result


def load_v21_global_only(root):
    """Optional, for a verified v2.1 metadata-only consumer using full-set stats.
    Never creates per-episode stats. Do NOT use with subset normalization or a
    downstream LeRobotDataset that constructs its own metadata internally.
    """
    root = Path(root)
    meta = root / 'meta'
    info = json.loads((meta / 'info.json').read_text())
    if str(info.get('codebase_version')).lstrip('v') not in ('2.1','2.1.0'):
        raise ValueError('Only for confirmed v2.1 layouts')
    if (meta / 'episodes_stats.jsonl').exists():
        raise ValueError('Use the original loader when episodes_stats.jsonl is present')
    for name in ('tasks.jsonl', 'episodes.jsonl', 'stats.json'):
        if not (meta / name).is_file():
            raise FileNotFoundError(meta / name)
    from lerobot.common.datasets.lerobot_dataset import LeRobotDatasetMetadata
    from lerobot.common.datasets.utils import load_stats

    class LocalGlobalMetadata(LeRobotDatasetMetadata):
        def __reduce__(self):
            return (load_v21_global_only, (root,))

        def load_metadata(self):
            try:
                super().load_metadata()
            except FileNotFoundError as exc:
                if not exc.filename or Path(exc.filename).resolve() != (meta / 'episodes_stats.jsonl').resolve():
                    raise RuntimeError('Missing other local metadata') from exc
                if not all(hasattr(self, k) for k in ('info','tasks','episodes')):
                    raise RuntimeError('Unexpected LeRobot metadata loading order') from exc
                if len(self.episodes) != info.get('total_episodes'):
                    raise RuntimeError('Episode count differs from info.json')
                try:
                    self.stats = load_stats(root)
                except Exception as err:
                    raise RuntimeError('Cannot load global stats.json') from err
                if not self.stats:
                    raise RuntimeError('Empty stats.json')
                # Explicitly fail if this caller actually requires per-episode stats.
                self._xs_no_per_episode_stats = True

        def __getattribute__(self, name):
            if name == 'episodes_stats' and vars(self).get('_xs_no_per_episode_stats'):
                raise RuntimeError('Per-episode stats required. Supply genuine matching metadata.')
            return super().__getattribute__(name)

    return LocalGlobalMetadata(root.name, root=root)


def probe(root, project):
    meta = root / 'meta'
    print('root', root)
    try:
        print('lerobot', importlib.metadata.version('lerobot'))
    except importlib.metadata.PackageNotFoundError:
        print('lerobot package version unavailable')
    info = json.loads((meta / 'info.json').read_text())
    print({k:info.get(k) for k in ('codebase_version','total_episodes','total_frames','total_tasks','data_path','video_path')})
    for key in ('observation.state','action'):
        print(key,info.get('features',{}).get(key,{}).get('shape'))
    for name in ('tasks.jsonl','episodes.jsonl','episodes_stats.jsonl','stats.json','tasks.parquet'):
        p = meta / name
        print(name, p.stat().st_size if p.is_file() else 'broken symlink' if p.is_symlink() else 'missing')
    print('episodes parquet example', next((meta/'episodes').rglob('*.parquet'),None))
    if (meta/'tasks.jsonl').is_file():
        with (meta/'tasks.jsonl').open() as f:
            print('first JSONL task', f.readline().strip()[:400])
    if (meta/'tasks.parquet').is_file():
        try:
            print('Parquet tasks',list(from_task_table(meta/'tasks.parquet').items())[:12])
        except Exception as exc:
            print('Cannot preview tasks.parquet:', exc)
    if (meta/'stats.json').is_file():
        print('stats keys',list(json.loads((meta/'stats.json').read_text()))[:30])
    match = re.search(r'XS_step_([1-4])_',root.name)
    if match:
        stage = match.group(1)
        pos = re.search(r'_R([1-5])(?:_|$)',root.name)
        candidate = 'Step'+stage
        if stage in ('1','4'):
            candidate += '_R'+pos.group(1) if pos else '_unknown'
        if candidate in INSTRUCTIONS:
            print('Candidate only; verify before use:',candidate,instruction(candidate))
    value = project/'rlinf/data/datasets/recap/value_dataset.py'
    if value.is_file():
        print('ValueDataset references (inspect callees too):')
        for n,line in enumerate(value.read_text().splitlines(),1):
            if re.search(r'LeRobotDataset|episodes_stats|dataset_meta|\btask\b|instruction|prompt|task_index|tokeniz',line):
                print(f'{n}: {line.strip()[:200]}')
    else:
        print('ValueDataset not found; run from RLinf root or specify --project')
    if (meta/'tasks.parquet').is_file() and not (meta/'tasks.jsonl').is_file():
        print('Parquet metadata: check v3 support. Do not use the v2.1 helper.')
    elif not (meta/'episodes_stats.jsonl').is_file():
        print('No local episodes_stats.jsonl. Check declared version and each consumer before any fallback.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--project',type=Path,default=Path.cwd())
    args = parser.parse_args()
    probe(args.root,args.project)
