"""Prepare variable-size NR beam vectors with B/C model holdouts locked.

Calendar splits are written before opening power columns. This is data
preparation only: no model, predictor, policy or power-loss score is evaluated.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SOURCE_DEFAULT = (ROOT.parent / 'encore6g_ran_pivot/dataset_audit/selected/'
                  'Vienna-full-4G-5G-dataset-main/scanner/scanner_data_5g.csv')
SETTINGS = {'A': {'channel': 636000, 'frequency_khz': 3540000, 'beams': 6},
            'B': {'channel': 639936, 'frequency_khz': 3599040, 'beams': 8},
            'C': {'channel': 649920, 'frequency_khz': 3748800, 'beams': 8}}
KEYS = ['measurement_id', 'time', 'cell_id']
SOURCE_URL = ('https://zenodo.org/records/21372657/files/'
              'Vienna-full-4G-5G-dataset-v1.0.5.zip')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for b in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def freeze_calendars(source, out, source_sha):
    # This pass deliberately does not read powers, beam labels or radio quality.
    dates_only = pd.read_csv(source, usecols=['operator', 'channel_number', 'time'])
    manifests = {}
    for operator, config in SETTINGS.items():
        sub = dates_only[(dates_only.operator == operator) &
                         (dates_only.channel_number == config['channel'])]
        dates = sorted(pd.to_datetime(sub.time, format='mixed').dt.strftime('%Y-%m-%d').unique())
        if operator == 'A':
            if len(dates) != 17:
                raise ValueError('A no longer matches the existing 17-day development calendar.')
            ntrain, nval_end = 10, 13
        else:
            if len(dates) < 5:
                raise ValueError('Insufficient calendar days for the declared split.')
            ntrain, nval_end = int(np.floor(.6 * len(dates))), int(np.floor(.8 * len(dates)))
        manifest = dict(operator=operator, source_sha256=source_sha,
                        created_date='2026-11-27', calendar_dates=dates,
                        train_dates=dates[:ntrain], validation_dates=dates[ntrain:nval_end],
                        test_dates=dates[nval_end:], n_dates=len(dates),
                        expected_dates=17 if operator == 'A' else 10,
                        expected_date_count_matches=len(dates) == (17 if operator == 'A' else 10),
                        split_rule='First 10/next 3/final 4 days' if operator == 'A' else
                                   'Calendar boundaries floor(0.6*N) and floor(0.8*N)',
                        status='Development split already used in stage1' if operator == 'A' else
                               'LOCKED_TEST: no stage2 model fitting or evaluation on these test vectors',
                        freeze_uses_powers=False,
                        prior_exposure='A prior descriptive source-data audit included B/C aggregate availability and margins; no B/C model scores were evaluated',
                        channel_number=config['channel'], frequency_khz=config['frequency_khz'],
                        candidate_indices=list(range(config['beams'])),
                        candidate_definition='All globally observed indices; full configured SSB codebook not independently verified')
        path = out / 'manifests' / f'split_{operator}.json'
        if path.exists():
            if json.loads(path.read_text()) != manifest:
                raise ValueError(f'Existing incompatible calendar: {path}')
        else:
            save_json(path, manifest)
        manifests[operator] = manifest
        print('Calendar frozen:', operator,
              len(manifest['train_dates']), len(manifest['validation_dates']),
              len(manifest['test_dates']), 'days; test status:', manifest['status'], flush=True)
    return manifests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=SOURCE_DEFAULT)
    parser.add_argument('--out', type=Path, default=ROOT / 'data')
    args = parser.parse_args()
    if not args.source.is_file():
        raise SystemExit('Missing raw v5 scanner CSV; supply --source. No old project code is imported.')
    if (args.out / 'preparation_metadata.json').exists():
        raise SystemExit('Prepared data already exist. Use a new --out; do not overwrite evidence.')
    for directory in ['manifests', 'ready', 'locked']:
        (args.out / directory).mkdir(parents=True, exist_ok=True)
    source_sha = digest(args.source)
    manifests = freeze_calendars(args.source, args.out, source_sha)

    columns = ['measurement_id', 'time', 'latitude', 'longitude', 'beam_index',
               'rsrp_dbm', 'operator', 'frequency_khz', 'channel_number', 'pci', 'cell_id', 'gnb_id']
    raw = pd.read_csv(args.source, usecols=columns)
    files, operator_reports, day_rows = {}, {}, []
    for operator, config in SETTINGS.items():
        d = raw[(raw.operator == operator) & (raw.channel_number == config['channel'])].copy()
        b = config['beams']
        candidates = list(range(b))
        if not d.frequency_khz.eq(config['frequency_khz']).all():
            raise ValueError(f'Unexpected frequency for operator {operator}')
        if d[['measurement_id', 'cell_id', 'gnb_id', 'beam_index']].isna().any().any():
            raise ValueError(f'Missing physical identifiers in {operator} scanner rows')
        for col in ['measurement_id', 'cell_id', 'gnb_id', 'beam_index']:
            d[col] = d[col].astype(np.int64)
        if not set(d.beam_index.unique()).issubset(candidates):
            raise ValueError('Unexpected beam index; do not silently redefine the candidate set.')
        d['time'] = pd.to_datetime(d.time, format='mixed')
        if not d.groupby('measurement_id').time.nunique().eq(1).all():
            raise ValueError('A measurement ID maps to more than one time.')
        duplicate_rows = int(d.duplicated(KEYS + ['beam_index']).sum())
        meta = d.groupby(KEYS).agg(latitude=('latitude', 'median'), longitude=('longitude', 'median'),
                                  raw_rows=('beam_index', 'size'), pci=('pci', 'first'),
                                  pci_count=('pci', 'nunique'), gnb_id=('gnb_id', 'first'),
                                  gnb_count=('gnb_id', 'nunique'))
        if not meta.pci_count.eq(1).all() or not meta.gnb_count.eq(1).all():
            raise ValueError('Conflicting identifiers within a physical-cell snapshot.')
        power = d.groupby(KEYS + ['beam_index']).rsrp_dbm.median().unstack('beam_index')
        power = power.reindex(columns=candidates).rename(columns={i: f'rsrp_{i}' for i in candidates})
        full = meta.join(power).reset_index()
        pcols = [f'rsrp_{i}' for i in candidates]
        full['complete'] = np.isfinite(full[pcols]).all(axis=1)
        full['date'] = full.time.dt.strftime('%Y-%m-%d')
        assignment = {date: name for name in ['train', 'validation', 'test']
                      for date in manifests[operator][name + '_dates']}
        full['split'] = full.date.map(assignment)
        if full.split.isna().any():
            raise ValueError('Unexpected date after calendar freeze.')
        vectors = full[full.complete].copy()
        vectors['operator'] = operator
        vectors['candidate_count'] = b
        vectors['channel_number'] = config['channel']
        vectors['frequency_khz'] = config['frequency_khz']
        vectors['timestamp_ns'] = vectors.time.astype('int64')
        vectors['time_s'] = vectors.timestamp_ns.to_numpy(np.float64) / 1e9
        vectors['row_id'] = (operator + ':' + vectors.measurement_id.astype(str) + ':' + vectors.cell_id.astype(str))
        vectors = vectors.sort_values(['time', 'measurement_id', 'cell_id']).reset_index(drop=True)
        keep = ['row_id', 'operator', 'split', 'date', 'time_s', 'timestamp_ns', 'measurement_id',
                'cell_id', 'gnb_id', 'pci', 'channel_number', 'frequency_khz', 'candidate_count'] + pcols + [
                'latitude', 'longitude', 'raw_rows']
        vectors = vectors[keep]
        if not vectors.row_id.is_unique:
            raise ValueError('Nonunique prepared row identifiers.')
        split_counts = {}
        for split in ['train', 'validation', 'test']:
            part = vectors[vectors.split == split].reset_index(drop=True)
            locked = operator in ['B', 'C'] and split == 'test'
            destination = args.out / ('locked' if locked else 'ready')
            stem = f'{operator}_{split}'
            csv = destination / f'{stem}.csv.gz'
            npz = destination / f'{stem}.npz'
            part.to_csv(csv, index=False, compression={'method': 'gzip', 'mtime': 0})
            arrays = dict(power=part[pcols].to_numpy(np.float64),
                          candidate_indices=np.array(candidates, dtype=np.int64))
            for col in ['time_s', 'timestamp_ns', 'measurement_id', 'cell_id', 'gnb_id',
                        'latitude', 'longitude', 'raw_rows']:
                arrays[col] = part[col].to_numpy()
            for col in ['row_id', 'operator', 'split', 'date']:
                arrays[col] = part[col].to_numpy(dtype=str)
            np.savez_compressed(npz, **arrays)
            files[stem] = dict(operator=operator, split=split, locked_test=locked,
                               csv=str(csv.relative_to(args.out)), npz=str(npz.relative_to(args.out)),
                               csv_sha256=digest(csv), npz_sha256=digest(npz),
                               rows=len(part), candidate_count=b,
                               csv_columns=part.columns.tolist())
            split_counts[split] = dict(vectors=len(part),
                                       calendar_days=len(manifests[operator][split + '_dates']),
                                       days_with_complete_vectors=int(part.date.nunique()),
                                       physical_cells=int(part.cell_id.nunique()),
                                       locked_test=locked)
            print('Prepared', operator, split, len(part), 'vectors;', b, 'candidates;',
                  'LOCKED' if locked else 'ready', flush=True)
        for (date, split), h in full.groupby(['date', 'split']):
            eligible = h[h.complete]
            day_rows.append(dict(operator=operator, date=date, split=split,
                                 observed_snapshot_cell_groups=len(h), complete_vectors=len(eligible),
                                 incomplete_observed_groups=int((~h.complete).sum()),
                                 complete_fraction=float(h.complete.mean()),
                                 cells_with_complete_vectors=int(eligible.cell_id.nunique()),
                                 locked_test=operator in ['B', 'C'] and split == 'test'))
        operator_reports[operator] = dict(candidate_count=b, candidate_indices=candidates,
                                          selected_raw_rows=len(d), observed_snapshot_cell_groups=len(full),
                                          complete_vectors=len(vectors), incomplete_observed_groups=int((~full.complete).sum()),
                                          complete_fraction=float(full.complete.mean()),
                                          duplicate_extra_raw_rows=duplicate_rows, split_counts=split_counts)

    pd.DataFrame(day_rows).to_csv(args.out / 'coverage_by_operator_date.csv', index=False)
    save_json(args.out / 'file_catalog.json', files)
    report = dict(created_date='2026-11-27', source_url=SOURCE_URL,
                  source_member='Vienna-full-4G-5G-dataset-main/scanner/scanner_data_5g.csv',
                  source_sha256=source_sha, source_bytes=args.source.stat().st_size,
                  source_total_nr_rows=len(raw), operators=operator_reports,
                  duplicate_aggregation='Median RSRP within measurement ID, timestamp, physical cell and beam',
                  snapshot_identity=KEYS,
                  scope='Static partial-query replay conditional on observed complete candidate vectors',
                  no_temporal_episode_requirement=True,
                  identification_warning='Beam indices are local to a cell. Global candidate counts are not independently verified configured codebooks.',
                  lock_status='B/C test values prepared for future scoring but no model/policy was fitted or evaluated on them',
                  prior_exposure='The preceding descriptive public-data audit included aggregate availability and power-margin statistics; no B/C method-specific test scores existed.',
                  metadata_use='Time, identities and GPS are diagnostics only by default, not implicit prediction inputs',
                  python=sys.version, numpy=np.__version__, pandas=pd.__version__, platform=platform.platform(),
                  prepare_script_sha256=digest(Path(__file__)),
                  calendar_manifest_sha256={o: digest(args.out / 'manifests' / f'split_{o}.json') for o in SETTINGS})
    save_json(args.out / 'preparation_metadata.json', report)
    print('Data preparation complete; no learned models or test power outcomes were printed.', flush=True)


if __name__ == '__main__':
    main()
