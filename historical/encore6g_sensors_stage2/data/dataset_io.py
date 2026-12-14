"""Load prepared variable-size beam vectors while guarding B/C test holdouts.

This is a research workflow guard, not a claim of cryptographic access control.
The root must record a frozen method and parameters before explicit unlocking.
"""
from pathlib import Path
import hashlib
import json
import re
import numpy as np

DATA_ROOT = Path(__file__).resolve().parent


def load_split(operator, split, *, data_root=DATA_ROOT, allow_locked=False):
    """Return object-free arrays, with `power` shaped [rows, candidate_count].

    For B/C test, require both allow_locked=True and a root-written
    locked/UNLOCK_MANIFEST.json naming the operators and frozen method hashes.
    No unlocking file is created by this loader or by data preparation.
    """
    root = Path(data_root)
    operator = str(operator).upper()
    if operator not in ['A', 'B', 'C'] or split not in ['train', 'validation', 'test']:
        raise ValueError('Expected operator A/B/C and split train/validation/test.')
    item = json.loads((root / 'file_catalog.json').read_text())[f'{operator}_{split}']
    if item['locked_test']:
        if not allow_locked:
            raise RuntimeError('B/C test is locked: freeze the method and parameters before explicit root unlock.')
        unlock = root / 'locked' / 'UNLOCK_MANIFEST.json'
        if not unlock.is_file():
            raise RuntimeError('Missing root-written UNLOCK_MANIFEST.json.')
        state = json.loads(unlock.read_text())
        if operator not in state.get('operators', []):
            raise RuntimeError('This operator is not explicitly unlocked.')
        for key in ['frozen_protocol_sha256', 'frozen_hyperparameters_sha256']:
            if not re.fullmatch('[0-9a-f]{64}', str(state.get(key, ''))):
                raise RuntimeError(f'Missing valid frozen method reference: {key}')
        if not state.get('unlocked_by') or not state.get('unlocked_at'):
            raise RuntimeError('Unlock manifest must identify who and when.')
    path = root / item['npz']
    if hashlib.sha256(path.read_bytes()).hexdigest() != item['npz_sha256']:
        raise ValueError('Prepared input hash differs from the catalog.')
    with np.load(path, allow_pickle=False) as packed:
        result = {name: packed[name].copy() for name in packed.files}
    if result['power'].shape != (item['rows'], item['candidate_count']):
        raise ValueError('Unexpected power matrix shape.')
    return result
