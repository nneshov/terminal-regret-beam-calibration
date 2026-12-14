import argparse
import ast
import hashlib
import io
import json
import shutil
import sys
import tokenize
from pathlib import Path
from urllib.request import Request, urlopen

import joblib
import numpy as np
import pandas as pd


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def check(root):
    files = read(root / 'MANIFEST.json')
    for name, h in files.items():
        if sha(root / name) != h:
            raise ValueError('Changed file: ' + name)
    count = 0
    for path in root.rglob('*.py'):
        if '.venv' in path.parts or 'output' in path.parts:
            continue
        text = path.read_text()
        tree = ast.parse(text)
        kinds = (ast.Try,) + ((ast.TryStar,) if hasattr(ast, 'TryStar') else ())
        if any(isinstance(n, kinds) for n in ast.walk(tree)):
            raise ValueError('Exception block: ' + str(path))
        nodes = (n for n in ast.walk(tree) if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)))
        if any(ast.get_docstring(n) is not None for n in nodes):
            raise ValueError('Docstring: ' + str(path))
        if any(t.type == tokenize.COMMENT for t in tokenize.generate_tokens(io.StringIO(text).readline)):
            raise ValueError('Comment: ' + str(path))
        if any(c in text for c in '\u2013\u2014\u2015'):
            raise ValueError('Long dash: ' + str(path))
        count += 1
    print(json.dumps({'files_checked': len(files), 'python_files_checked': count, 'passed': True}), flush=True)


def fetch(root):
    spec = read(root / 'deepsense/data/FILE_VERIFICATION.json')['files']
    for name, item in spec.items():
        path = root / 'deepsense' / item['local_path']
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            tmp = path.with_suffix('.part')
            req = Request(item['url'], headers={'User-Agent': 'beam-calibration-reproduction'})
            with urlopen(req, timeout=60) as src, tmp.open('wb') as dst:
                shutil.copyfileobj(src, dst)
            if tmp.stat().st_size != item['size'] or sha(tmp) != item['sha256']:
                raise ValueError('Downloaded bytes differ: ' + name)
            blob = hashlib.sha1(b'blob ' + str(tmp.stat().st_size).encode() + b'\0' + tmp.read_bytes()).hexdigest()
            if blob != item['git_blob_sha1']:
                raise ValueError('Git blob differs: ' + name)
            tmp.rename(path)
        if path.stat().st_size != item['size'] or sha(path) != item['sha256']:
            raise ValueError('Source differs: ' + name)
        print(name + ': verified', flush=True)


def load(root, dataset, unit, split):
    if dataset == 'vienna':
        base = root / 'vienna/data'
        item = read(base / 'file_catalog.json')[str(unit) + '_' + split]
        path = base / item['npz']
        if sha(path) != item['npz_sha256']:
            raise ValueError('Vienna source hash differs')
        with np.load(path, allow_pickle=False) as z:
            raw = {k: z[k].copy() for k in z.files}
        return dict(powers=raw['power'], date=raw['date'], cell=raw['cell_id'],
                    measurement_id=raw['measurement_id'], row_id=raw['row_id'])
    base = root / 'deepsense'
    split = 'calibration' if split == 'validation' else split
    spec = read(base / 'data/FILE_VERIFICATION.json')['files']
    arrays = {}
    for kind in ('power_linear', 'sequence_id'):
        item = spec['scenario' + str(unit) + '_' + kind]
        path = base / item['local_path']
        if sha(path) != item['sha256'] or path.stat().st_size != item['size']:
            raise ValueError('DeepSense source hash differs')
        arrays[kind] = np.load(path, mmap_mode='r', allow_pickle=False)
    part = read(base / ('data/manifests/scenario' + str(unit) + '_split.json'))
    groups = [set(part['sequence_ids'][s]) for s in ('train', 'calibration', 'test')]
    if any(groups[i] & groups[j] for i in range(3) for j in range(i)):
        raise ValueError('Overlapping sequences')
    idx = np.asarray(part['row_indices'][split], dtype=np.int64)
    seq = np.asarray(arrays['sequence_id'][idx])
    if not np.isin(seq, part['sequence_ids'][split]).all():
        raise ValueError('Split membership differs')
    power = np.asarray(arrays['power_linear'][idx], dtype=float)
    if not np.isfinite(power).all() or (power <= 0).any():
        raise ValueError('Invalid powers')
    return dict(powers=10 * np.log10(power), sequence_id=seq, session=seq,
                row_id=np.array(['scenario' + str(unit) + ':row' + str(v) for v in idx]), n_beams=power.shape[1])


def fixed(path, k, delta):
    return dict(chosen=path.prefix_choice[:, k - 1].copy(),
                cost=np.full(path.n_rows, k, dtype=int),
                regret_db=path.prefix_regret[:, k - 1].copy(), n_beams=path.n_beams)


def replay(root, dataset, units, out, all_policies):
    from benchmark import primitives as v
    import calibration as c
    import batch_baseline as b
    import generalized_replay as g
    import external_comparators as e
    base = root / dataset
    policies = read(base / 'frozen/POLICIES.json')
    out.mkdir(parents=True, exist_ok=False)
    metrics = []
    checked = 0
    for unit in units:
        data = load(root, dataset, unit, 'test')
        own = [p for p in policies if str(p.get('operator', p.get('scenario'))) == str(unit)]
        if not all_policies:
            own = [p for p in own if p['delta'] == 3 and p['alpha'] == .05]
        models, paths, batches, ranks = {}, {}, {}, {}
        refpath = base / ('results/' + str(unit) + '/policy_outcomes.npz' if dataset == 'vienna' else 'results/scenario' + str(unit) + '_outcomes.npz')
        ref = np.load(refpath, allow_pickle=False)
        results = {}
        for p in own:
            mid = p.get('model_id')
            kind, delta, pid = p['kind'], float(p['delta']), p['policy_id']
            if kind not in ('static', 'full') and mid not in models:
                models[mid] = joblib.load(base / 'models' / str(unit) / (mid + '.joblib'))
            if kind in ('threshold', 'sequential', 'fixed_budget'):
                key = (mid, p.get('acquisition', 'ucb'), float(p.get('beta', 1)), float(p.get('acquisition_delta', 0)))
                if key not in paths:
                    print(dataset, unit, mid, key[1:], flush=True)
                    paths[key] = c.normalize_scales(v.generate_paths(data, models[mid], *key[1:])) if dataset == 'vienna' else g.generate_paths(data, models[mid], 'ucb', 1., max_adaptive_queries=16)
                path = paths[key]
                if kind == 'fixed_budget':
                    result = fixed(path, int(p['fixed_k']), delta) if dataset == 'vienna' else e.fixed_budget_result(path, p['budget'], delta)
                else:
                    result = (v if dataset == 'vienna' else g).evaluate_paths(path, delta, float(p['q_stop']))
            elif kind == 'batch':
                count = int(p['initial_count'])
                key = (mid, count)
                module = b if dataset == 'vienna' else e
                if key not in batches:
                    batches[key] = module.batch_predictions(data, models[mid], count)
                result = module.evaluate_batch(batches[key], delta, float(p['q_stop']))
            elif dataset == 'vienna':
                result = v.replay_static(data, p['subset'])
            else:
                key = tuple(p['rank'])
                if key not in ranks:
                    ranks[key] = e.rank_trace(data, key)
                result = e.fixed_budget_result(ranks[key], p['budget'], delta)
            for suffix, field in (('cost', 'cost'), ('chosen', 'chosen'), ('regret', 'regret_db')):
                actual, expected = np.asarray(result[field]), ref[pid + '_' + suffix]
                same = np.allclose(actual, expected, rtol=0, atol=1e-9) if suffix == 'regret' else np.array_equal(actual, expected)
                if not same:
                    raise AssertionError('Replay differs: ' + dataset + '/' + str(unit) + '/' + pid + '/' + suffix)
                results[pid + '_' + suffix] = actual
                checked += 1
            row = {k: val for k, val in p.items() if k not in ('calibration_metrics', 'rank', 'subset')}
            row.update((v if dataset == 'vienna' else g).metric_values(result, delta=delta))
            if dataset == 'deepsense':
                fail = result['regret_db'] > delta + 1e-7
                row['sequence_failure_count'] = int(sum(np.any(fail[data['sequence_id'] == seq]) for seq in np.unique(data['sequence_id'])))
                row['n_sequences'] = len(np.unique(data['sequence_id']))
            metrics.append(row)
        ref.close()
        np.savez_compressed(out / (str(unit) + '_outcomes.npz'), **results)
    pd.DataFrame(metrics).to_csv(out / 'metrics.csv', index=False)
    report = dict(dataset=dataset, units=units, policies=len(metrics), outcome_arrays_checked=checked,
                  passed=True, test_model_selection=False, new_independent_test=False)
    dump(out / 'CHECK.json', report)
    print(json.dumps(report), flush=True)


def fit(root, args):
    from benchmark import primitives as v
    import calibration as c
    import mixture_model as m
    import generalized_replay as g
    import general_mixture as gm
    import external_comparators as e
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    train = load(root, args.dataset, args.unit, 'train')
    cal = load(root, args.dataset, args.unit, 'validation')
    if args.dataset == 'vienna':
        model = v.fit_gaussian(train, relative=True, shrinkage=.1) if args.model == 'gaussian' else m.fit_mixture(train['powers'], components=4, reg_covar=.25, seed=args.seed)
        path = v.generate_paths(cal, model, 'ucb', 1., 0.)
        scores = c.critical_scores(path, args.delta) if args.calibration == 'critical' else c.simultaneous_path_scores(path, cal['powers'])
        q = c.rank_threshold(scores, args.alpha)
    else:
        model = g.fit_gaussian(train, relative=True, shrinkage=.1) if args.model == 'gaussian' else gm.fit_mixture(train['powers'], components=4, reg_covar=.25, seed=args.seed)
        path = g.generate_paths(cal, model, 'ucb', 1., max_adaptive_queries=16)
        scores = g.critical_scores(path, args.delta) if args.calibration == 'critical' else g.simultaneous_path_scores(path, cal)
        scores = e.group_max_scores(scores, cal['sequence_id'])
        q = g.rank_threshold(scores, args.alpha)
    joblib.dump(model, out / 'model.joblib')
    np.save(out / 'calibration_scores.npy', scores)
    dump(out / 'policy.json', dict(dataset=args.dataset, unit=args.unit, model=args.model, seed=args.seed,
         delta=args.delta, alpha=args.alpha, calibration=args.calibration, q_stop=float(q) if np.isfinite(q) else 'Infinity',
         calibration_units=len(scores), model_sha256=sha(out / 'model.joblib'), test_accessed=False))
    print(str(out / 'policy.json'), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('verify')
    sub.add_parser('fetch')
    p = sub.add_parser('replay')
    p.add_argument('--dataset', choices=['vienna', 'deepsense'], required=True)
    p.add_argument('--units', nargs='+')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--all', action='store_true')
    p = sub.add_parser('fit')
    p.add_argument('--dataset', choices=['vienna', 'deepsense'], required=True)
    p.add_argument('--unit', required=True)
    p.add_argument('--model', choices=['gaussian', 'mixture'], default='gaussian')
    p.add_argument('--calibration', choices=['critical', 'path_residual'], default='critical')
    p.add_argument('--delta', type=float, default=3.)
    p.add_argument('--alpha', type=float, default=.05)
    p.add_argument('--seed', type=int, default=20261127)
    p.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    sys.path[:0] = [str(root / 'vienna'), str(root / 'deepsense')]
    if args.command == 'verify':
        check(root)
    elif args.command == 'fetch':
        fetch(root)
    elif args.command == 'replay':
        check(root)
        units = args.units or (['A', 'B', 'C'] if args.dataset == 'vienna' else ['1', '8'])
        replay(root, args.dataset, units, args.output, args.all)
    else:
        check(root)
        fit(root, args)


if __name__ == '__main__':
    main()
