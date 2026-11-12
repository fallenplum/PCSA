"""Replayable source-affine path caches; roles and supervision remain explicit."""
from __future__ import annotations
import time
import numpy as np
from . import common as c, data, path

def load(fold, role, source_selection_seal=None):
    if role == 'test':
        data._verify_target_seal(source_selection_seal)
    root = c.PRIVATE / 'features' / fold
    arrays_path, meta_path = root / (role + '.npz'), root / (role + '.json')
    identity = {'data_manifest_sha256': c.sha(c.PRIVATE / 'DATA_MANIFEST.json'),
        'path_code_sha256': c.sha(c.ROOT / 'scripts/signal_only_4lodo_epo/path.py'),
        'data_code_sha256': c.sha(c.ROOT / 'scripts/signal_only_4lodo_epo/data.py'),
        'preprocessing_code_sha256': c.sha(c.ROOT / 'scripts/signal_only_4lodo_epo/preprocessing.py'),
        'fold': fold, 'role': role}
    if role == 'test':
        identity['source_selection_seal_sha256'] = c.sha(source_selection_seal)
    if meta_path.exists():
        meta = c.read(meta_path)
        c.require(all(meta[k] == v for k, v in identity.items()) and c.sha(arrays_path) == meta['archive_sha256'],
            'PATH_FEATURE_CACHE_IDENTITY_CHANGED')
        return c.load_npz(arrays_path)
    c.require(not arrays_path.exists(), 'INCOMPLETE_FEATURE_CACHE_REQUIRES_REVIEW')
    started = time.perf_counter()
    pack = data.load_role(fold, role, with_labels=True, source_selection_seal=source_selection_seal)
    print('PATH_PREPROCESS_BEGIN', fold, role, len(pack['raw']), flush=True)
    descriptions = path.extract_prefix(pack['raw'], pack['point_mask'])
    pack.update(path_features=descriptions['features'].astype(np.float32), path_mask=descriptions['mask'],
        path_bin_index=descriptions['bin_index'], path_run_index=descriptions['run_index'],
        path_run_starts=descriptions['run_starts'])
    c.save_npz(arrays_path, **pack)
    metadata = {**identity, 'archive_sha256': c.sha(arrays_path), 'cells': len(pack['raw']),
        'padded_token_width': descriptions['padded_width'],
        'token_count_min': int(descriptions['token_count'].min()),
        'token_count_max': int(descriptions['token_count'].max()),
        'static_tokens': int(descriptions['static_token_count'].sum()),
        'token_count_total': int(descriptions['token_count'].sum()),
        'phase_observation_count': int(descriptions['phase_valid'].sum()),
        'gap_boundaries_retained': True, 'unknown_native_gaps_reconstructed': False,
        'seconds': time.perf_counter() - started}
    c.write(meta_path, metadata)
    c.write(c.PUBLIC / 'preprocessing' / (fold + '_' + role + '.json'), metadata)
    print('PATH_PREPROCESS_COMPLETE', fold, role, 'width', descriptions['padded_width'],
        'seconds', round(metadata['seconds'], 2), flush=True)
    return pack
