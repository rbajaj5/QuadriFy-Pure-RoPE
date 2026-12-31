"""Recreate the v1 train/validation/test sets and score raw decisions without torch."""
from pathlib import Path
import hashlib
import json
import statistics
import sys
import numpy as np

SEEDS = (42, 123, 456)


def reconstruct(seed):
    rng = np.random.RandomState(seed)
    h = hashlib.sha256()
    for n, depth in [(8000, 5), (1000, 5), (2000, 10)]:
        left = rng.randint(0, 35, size=(n, depth)).astype('<i8')
        right = left + 35
        x = np.column_stack([np.full(n, 70, dtype='<i8'), left, right])
        y = np.full_like(x, -100)
        y[:, depth:2*depth] = right
        h.update(x.tobytes())
        h.update(y.tobytes())
    return h.hexdigest(), x, right


def verify(path):
    r = json.loads(path.read_text())
    seed, scheme = r['seed'], r['scheme']
    assert seed in SEEDS and path.stem == f'{scheme}-{seed}'
    assert r['width'] == 256 and r['pattern'] == 'cross_serial'
    assert r['n_params'] == 1614848 + (131072 if scheme=='rope_abs' else 0)
    sha, _, targets = reconstruct(seed)
    assert sha == r['data_sha256']
    preds = np.fromfile(path.with_suffix('.bin'), dtype=np.uint8).reshape(2000, 10)
    assert preds.max() < 72
    hits = preds == targets
    assert r['test'] == dict(token=float(hits.mean()),
                             teacher_forced_all=float(hits.all(axis=1).mean()),
                             by_close=hits.mean(axis=0).tolist())
    trace = r['history']
    assert [e['epoch'] for e in trace] == list(range(1,len(trace)+1))
    assert 1 <= len(trace) <= 20
    assert all(0 <= e['val'] <= 1 and np.isfinite(e['loss']) for e in trace)
    best = max(trace, key=lambda e: e['val'])
    assert best['epoch'] == r['best_epoch'] and best['val'] == r['best_val']
    assert len(trace) == 20 or best['val'] == 1
    assert (r['final_test'] is None) == (len(trace) < 20)
    print(path.stem, 'epoch', best['epoch'], 'val', best['val'],
          'hits', int(hits.sum()), 'of 20000, all correct', int(hits.all(axis=1).sum()), 'of 2000')
    return r


def main(directory):
    groups = {}
    for path in sorted(directory.glob('*.json')):
        row = verify(path)
        groups.setdefault(row['scheme'], {})[row['seed']] = row
    assert 'rope' in groups
    for label, group in groups.items():
        assert set(group) == set(SEEDS), 'missing seed'
        scores = [group[s]['test']['token'] for s in SEEDS]
        print(label, 'mean', statistics.mean(scores), 'sample sd', statistics.stdev(scores))
        print('by close', np.mean([group[s]['test']['by_close'] for s in SEEDS], axis=0))
        if label == 'alibi':
            for s in SEEDS:
                assert group[s]['initial_parameters_sha256'] == groups['rope'][s]['initial_parameters_sha256']
            print('ALiBi minus pure RoPE, pp', [round(100*(group[s]['test']['token'] -
                  groups['rope'][s]['test']['token']), 4) for s in SEEDS])


if __name__ == '__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else Path('.'))


def comparison(path):
    """Compute equal-budget summaries from logged secondary outcomes."""
    def read(scheme, seed):
        return json.loads((path / f'{scheme}-{seed}.json').read_text())
    models = {k:[read(k,s) for s in SEEDS] for k in ['rope','alibi','rope_abs']}
    initial = []
    for s,a in zip(SEEDS,models['alibi']):
        e=json.loads((path/f'early-{s}.txt').read_text())
        assert e['seed']==s and e['data']==a['data_sha256'] and e['init']==a['initial_parameters_sha256']
        assert (e['val'],e['loss'])==(a['history'][0]['val'],a['history'][0]['loss'])
        assert abs(sum(e['test']['by_close'])/10-e['test']['token']) < 1e-10
        initial.append(e['test']['token'])
    def avg(method,field):
        tests = [r[field] for r in models[method]]
        for t in tests:
            assert abs(sum(t['by_close'])/10-t['token'])<1e-10
        return statistics.mean(t['token'] for t in tests)
    assert all(r['best_epoch']==1 for k in ['rope','rope_abs'] for r in models[k])
    for row,al,ro in [('125 updates',statistics.mean(initial),avg('rope','test')),
                      ('selected',avg('alibi','test'),avg('rope','test')),
                      ('2500 updates',avg('alibi','final_test'),avg('rope','final_test'))]:
        print(f'{row}: ALiBi {al:.5%}, pure RoPE {ro:.5%}, gap {100*(al-ro):.5f} pp')


if __name__ == '__main__' and len(sys.argv)==1:
    comparison(Path('.'))
