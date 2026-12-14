import ast
import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

out = Path(__file__).resolve().parent
package = out / 'extracted/MDPI_Paper_v2'
root = package / 'Reproducibility/beam-calibration'
source = package / 'Reproducibility/revision_replay.py'
sys.path[:0] = [str(root), str(root / 'vienna'), str(root / 'deepsense')]
from benchmark import primitives as v
import calibration as vc
import generalized_replay as g
import general_mixture
import mixture_model
from reproduce import load

tree = ast.parse(source.read_text())
node = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == 'online')
scope = {'np': np}
exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), 'exec'), scope)
online = scope['online']
records = []
fallbacks = 0
decisions = 0
helper_calls = 0

with threadpool_limits(limits=2):
    for dataset, unit in [('vienna', x) for x in 'ABC'] + [('deepsense', 1), ('deepsense', 8)]:
        for label in ('Gaussian', 'GMM4'):
            mid = ('gaussian_relative_s0.1' if label == 'Gaussian' else 'mixture_relative_k4_r0.25') if dataset == 'vienna' else ('gaussian_relative' if label == 'Gaussian' else 'gmm4_relative')
            model_path = root / dataset / 'models' / str(unit) / (mid + '.joblib')
            model = joblib.load(model_path)
            beams = model.n_beams
            if dataset == 'vienna':
                raw = load(root, dataset, unit, 'validation')['powers']
                powers = raw[np.linspace(0, len(raw) - 1, 8, dtype=int)]
                provenance = 'Eight existing validation records, no fitting'
            else:
                rng = np.random.default_rng(20261208 + int(unit))
                powers = rng.normal(-80, 8, (8, beams))
                powers[0] = -80
                provenance = 'Eight deterministic synthetic interface-test vectors, including a tie; not measurement evidence'
            limit = beams if dataset == 'vienna' else 16
            helper = v._conditional_excess if dataset == 'vienna' else g._conditional_excess
            path = vc.normalize_scales(v.generate_paths(powers, model, 'ucb', 1., 0.)) if dataset == 'vienna' else g.generate_paths(powers, model, 'ucb', 1., max_adaptive_queries=limit)
            settings = [0., 1.5, 1e6, np.inf]
            if dataset == 'deepsense' and unit == 8:
                pid = 'e0217' if label == 'Gaussian' else 'e0289'
                policies = json.loads((root / 'deepsense/frozen/POLICIES.json').read_text())
                settings.append(float(next(p['q_stop'] for p in policies if p['policy_id'] == pid)))
            for q in settings:
                ref = (v if dataset == 'vienna' else g).evaluate_paths(path, 3., q)
                for cachemode in ('continuous', 'clear_each_decision'):
                    model.cache.clear()
                    for i, row in enumerate(powers):
                        if cachemode == 'clear_each_decision':
                            model.cache.clear()
                        paid = []
                        def query(j):
                            assert 0 <= j < beams and j not in paid
                            paid.append(j)
                            return row[j]
                        def guarded(model, mask, observed):
                            global helper_calls
                            helper_calls += 1
                            assert mask == sum(1 << j for j in paid)
                            hidden = [j for j in range(beams) if j not in paid]
                            assert np.isnan(observed[0, hidden]).all()
                            np.testing.assert_array_equal(observed[0, paid], row[paid])
                            return helper(model, mask, observed)
                        choice, order = online(model, query, guarded, limit, 3., q)
                        np.testing.assert_array_equal(order, paid)
                        assert choice in paid and row[choice] == row[paid].max()
                        assert choice == ref['chosen'][i] and len(paid) == ref['cost'][i]
                        assert np.isclose(row.max() - row[choice], ref['regret_db'][i], rtol=0, atol=1e-9)
                        if np.isfinite(q):
                            np.testing.assert_array_equal(order, ref['query_order'][i, :len(paid)])
                        else:
                            np.testing.assert_array_equal(order, model.rank)
                        if dataset == 'deepsense' and np.isfinite(q) and len(paid) == 64:
                            fallbacks += 1
                        assert len(model.cache) <= getattr(model, 'max_cache_entries', 1 << beams)
                        decisions += 1
            records.append(dict(dataset=dataset, unit=str(unit), model=label, inputs=provenance, model_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest()))

report = dict(passed=True, decisions_checked=decisions, paid_input_helper_checks=helper_calls, finite_64beam_fallbacks_checked=fallbacks, source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), records=records, no_refit=True, no_new_runtime_measurements=True, note='For q=+infinity the callback directly uses model.rank; its complete-scan order need not match the adaptive path retained by offline replay. Choice, cost, regret and distinct paid inputs match.')
(out / 'runtime_callback_independent_check.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps({k: val for k, val in report.items() if k != 'records'}, indent=2))
