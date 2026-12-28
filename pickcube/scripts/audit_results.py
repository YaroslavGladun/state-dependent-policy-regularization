"""Read-only validation of the complete frozen suite; write an audit record.

Added after the experiment, without altering training, evaluation or analysis
definitions. Run from any directory with the project's Python environment.
"""
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def finite(value):
    if isinstance(value, float):
        assert math.isfinite(value), value
    elif isinstance(value, dict):
        for x in value.values():
            finite(x)
    elif isinstance(value, list):
        for x in value:
            finite(x)


def main():
    cfg = read(ROOT/'configs/protocol.json')
    manifest = read(ROOT/'configs/frozen_manifest.json')
    status = read(ROOT/'reports/status.json')
    queue = read(ROOT/'reports/queue.json')
    assert status['state'] == 'complete', status['state']
    assert len(queue) == len(status['records']) == 101
    assert {x['name'] for x in queue} == {x['job'] for x in status['records']}
    assert all(x['state'] == 'complete' for x in status['records'])
    for name, digest in manifest['sha256'].items():
        assert sha(ROOT/name) == digest, name
    for job in queue:
        out = ROOT/job['out']
        meta = read(out/'complete.json')
        finite(meta)
        assert meta['complete'], job['name']
        launch = read(out/'launch.json')
        assert launch['code_manifest'] == manifest, job['name']
        assert launch['command'] == job['cmd'], job['name']
        for name, digest in launch['dependency_sha256'].items():
            assert sha(ROOT/name) == digest, name
        for logname in ['metrics.jsonl', 'collection.jsonl']:
            log = out/logname
            if log.exists():
                for line in log.read_text().splitlines():
                    finite(json.loads(line))

    train_dirs = []
    for seed in cfg['seeds']:
        base = ROOT/f'runs/seed_{seed}'
        for variant in ['direct_bc', 'dit', 'state_distill', 'ppo_anchor',
                        'ppo_no_anchor', 'ppo_scratch', 'depth_dagger',
                        'depth_bc', 'depth_no_ppo']:
            directory = base/variant
            train_dirs.append(directory)
            meta = read(directory/'complete.json')
            if variant in ['direct_bc', 'dit']:
                assert meta['updates'] == 50000
            elif variant == 'state_distill':
                assert (meta['env_steps'], meta['updates']) == (614400, 12000)
            elif variant.startswith('ppo_'):
                assert meta['env_steps'] == 5120000
            else:
                assert (meta['env_steps'], meta['updates']) == (819200, 16000)
            assert (directory/'latest.pt').is_file()

    cohort = {(b, e) for b in cfg['test_batch_seeds'] for e in range(64)}
    expected = set()
    visual = ['dit', 'direct_bc', 'depth_dagger', 'depth_bc', 'depth_no_ppo']
    for seed in cfg['seeds']:
        for policy in visual + ['state_distill', 'ppo_anchor', 'ppo_no_anchor', 'ppo_scratch']:
            for condition in cfg['sensor_conditions'] if policy in visual else ['clean']:
                expected.add((seed, policy, condition))
    observed = set()
    initial_reference = {}
    max_difference = 0.
    episode_count = 0
    first_test = float('inf')
    for path in sorted((ROOT/'runs').glob('seed_*/eval/*/*/complete.json')):
        meta = read(path)
        a = meta['config']
        key = (a['seed'], a['policy'], a['condition'])
        assert key in expected and key not in observed, key
        observed.add(key)
        episodes = [json.loads(x) for x in (path.parent/'episodes.jsonl').read_text().splitlines()]
        assert len(episodes) == meta['episodes'] == 512
        assert {(x['batch_seed'], x['env_index']) for x in episodes} == cohort
        assert sum(x['success_once'] for x in episodes) == meta['success_once']
        assert sum(x['success_at_end'] for x in episodes) == meta['success_at_end']
        assert sha(ROOT/f'runs/seed_{a["seed"]}/{a["policy"]}/latest.pt') == meta['checkpoint_sha256']
        first_test = min(first_test, read(path.parent/'launch.json')['started_unix'])
        with np.load(path.parent/'traces.npz') as arrays:
            initial = arrays['initial_state']
            trace = arrays['trace']
        assert initial.shape == (512, 42) and trace.shape == (512, 50, 13)
        assert np.isfinite(initial).all() and np.isfinite(trace).all()
        assert (initial[:, 18] == 0).all()
        assert np.all(np.abs(trace[:, :, 9:]) <= 1.)
        for tcols, scols in [(slice(0, 3), slice(19, 22)),
                             (slice(3, 6), slice(29, 32)),
                             (slice(6, 9), slice(26, 29))]:
            np.testing.assert_allclose(trace[:, 0, tcols], initial[:, scols], rtol=0, atol=1e-5)
        for b, batch_seed in enumerate(cfg['test_batch_seeds']):
            x = initial[b*64:(b+1)*64]
            digest = hashlib.sha256(x.tobytes()).hexdigest()
            if batch_seed not in initial_reference:
                initial_reference[batch_seed] = x.copy()
            difference = float(np.max(np.abs(x-initial_reference[batch_seed])))
            max_difference = max(max_difference, difference)
            assert difference <= cfg['initial_state_pairing_absolute_tolerance']
            for e, row in enumerate(episodes[b*64:(b+1)*64]):
                finite(row)
                assert (row['batch_seed'], row['env_index']) == (batch_seed, e)
                assert row['initial_batch_sha256'] == digest
                assert (row['training_seed'], row['policy'], row['condition']) == key
                assert not row['success_at_end'] or row['success_once']
                if row['success_once']:
                    assert 1 <= row['first_success_step'] <= 50
                else:
                    assert row['first_success_step'] == -1
        episode_count += len(episodes)
    assert observed == expected and len(observed) == 72
    assert max((p/'complete.json').stat().st_mtime for p in train_dirs) < first_test
    dataset = read(ROOT/'data/source_demos/complete.json')
    data_audit = read(ROOT/'data/source_demos_audit/complete.json')
    assert dataset['episodes'] == data_audit['episodes_checked'] == 4096
    assert data_audit['initial_grasp_reset_verified']
    assert sha(ROOT/'data/source_demos/complete.json') == data_audit['dataset_manifest_sha256']
    aggregate = read(ROOT/'reports/results.json')
    assert aggregate['paired_initial_states_verified'] is True
    assert len(aggregate['aggregate']) == 24
    assert all(x['complete_group'] and x['seeds_completed'] == 3 for x in aggregate['aggregate'])
    report = {
        'passed': True, 'protocol_version': cfg['protocol_version'],
        'jobs_verified': 101, 'training_runs_verified': len(train_dirs),
        'evaluations_verified': len(observed), 'test_episodes_verified': episode_count,
        'training_seeds': cfg['seeds'], 'groups_with_all_three_seeds': 24,
        'maximum_initial_state_absolute_difference': max_difference,
        'pairing_absolute_tolerance': cfg['initial_state_pairing_absolute_tolerance'],
        'raw_counts_hashes_cohorts_and_trace_alignment_verified': True,
        'finite_metrics_and_fixed_budgets_verified': True,
        'all_training_finished_before_first_test': True,
        'frozen_files_verified': len(manifest['sha256']),
        'source_episodes_audited': 4096,
        'post_experiment_validation_script_sha256': sha(Path(__file__)),
        'checked_unix': time.time(),
    }
    (ROOT/'reports/final_audit.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
