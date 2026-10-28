"""Fresh split-local transforms of authenticated, unstandardized P0 prefixes.

Eligibility inspects only target availability and the certified V1.1 state.
Future numeric targets are not opened for test roles until selection is sealed.
"""
from __future__ import annotations
import numpy as np
from . import common as c
from scripts.causal_delta_bridge.prefix import fit_source_scaler, apply_source_scaler
from .metadata import fit_metadata_scaler, encode_metadata

def certified_index():
    effective = c.AUDIT_PRIVATE / 'priority_v1_1/CENSUS_INDEX.json'
    repair_path = c.AUDIT_PRIVATE / 'priority_v1_1/REPAIR_RECEIPT.json'
    repair = c.read(repair_path)
    public = c.read(c.AUDIT_ROOT / 'results/target_observation_validity_20261028/IMPLEMENTATION_REPAIR_CHECK.json')
    c.require(c.sha(repair_path) == public['repair_receipt_sha256'], 'REPAIR_RECEIPT_CHANGED')
    c.require(repair['status'] == 'PASS' and c.sha(effective) == repair['census_index_sha256'], 'CERTIFIED_V1_1_INDEX_CHANGED')
    c.require(c.sha(c.AUDIT_ROOT / 'report/target_observation_validity_20261028/OBSERVATION_RULES_V1_1.json') == repair['rules_sha256'], 'CERTIFIED_RULES_CHANGED')
    old_path = c.OLD_PRIVATE / 'P0_DATA_MANIFEST.json'
    pub = c.read(c.OLD_ROOT / 'results/causal_delta_bridge_20261028/P0_DATA_SUMMARY.json')
    c.require(c.sha(old_path) == pub['private_data_manifest_sha256'], 'CERTIFIED_PREFIX_MANIFEST_CHANGED')
    return c.read(old_path), c.read(effective), {
        'prefix_manifest_sha256': c.sha(old_path), 'V1_1_index_sha256': c.sha(effective),
        'V1_1_rules_sha256': repair['rules_sha256'], 'repair_receipt_sha256': c.sha(repair_path)}

def eligibility():
    old, census, lineage = certified_index()
    rows = []
    for bid, entry in sorted(old['cells'].items()):
        if entry['domain'] not in ('MATR', 'ISU_ILCC'):
            continue
        eligible = bool(entry['eligible'])
        why = '' if eligible else 'original_prefix_ineligible'
        points = 0
        if eligible:
            for name in ('prefix', 'receipt'):
                c.authenticated(c.OLD_PRIVATE, entry[name])
            mask = c.load_npz(c.authenticated(c.OLD_PRIVATE, entry['target']), ('target_mask',))['target_mask']
            state = c.load_npz(c.authenticated(c.AUDIT_PRIVATE, census['cells'][bid]['capacity_npz']), ('capacity_state',))['capacity_state']
            points = int((mask & (state == 1))[100:].sum())
            eligible = points > 0
            if not eligible:
                why = 'no_scored_future_V1_1_support'
        rows.append({'battery_id': bid, 'source_dataset': entry['domain'], 'eligible': eligible,
                     'eligibility_reason': why, 'future_supported_points_for_availability_only': points})
    result = {'lineage': lineage, 'cells': rows, 'eligible_ids': [r['battery_id'] for r in rows if r['eligible']],
              'future_numeric_targets_opened': False, 'selection_uses_future_value_lifetime_or_error': False}
    c.write(c.PRIVATE / 'ELIGIBLE_CELL_INDEX.json', result)
    return result

def _item(path):
    return {'path': path.relative_to(c.PRIVATE).as_posix(), 'sha256': c.sha(path)}

def prepare(splits, rows, schema):
    c.require(not c.LOCK.exists(), 'DATA_PREPARATION_AFTER_LOCK_FORBIDDEN')
    old, census, lineage = certified_index()
    by_id = {r['battery_id']: r for r in rows}
    index = {'lineage': lineage, 'splits_sha256': c.sha(c.PRIVATE / 'SPLITS.json'), 'splits': {}}
    public_support = {}
    for split, roles in splits.items():
        training = [c.load_npz(c.authenticated(c.OLD_PRIVATE, old['cells'][bid]['prefix'])) for bid in roles['train']]
        scaler = fit_source_scaler(training)
        # IDs are private and recorded separately from the shareable statistics.
        mp = fit_metadata_scaler([by_id[bid] for bid in roles['train']], schema)
        directory = c.PRIVATE / 'splits' / split
        c.write(directory / 'prefix_scaler.json', scaler)
        c.write(directory / 'metadata_scaler.json', mp)
        manifest = {'roles': {}, 'prefix_scaler': _item(directory / 'prefix_scaler.json'),
                    'metadata_scaler': _item(directory / 'metadata_scaler.json'),
                    'metadata_dim': mp['dimension'], 'scaler_fit_ids': roles['train'], 'support': {}}
        for role, ids in roles.items():
            prefixes = [apply_source_scaler(c.load_npz(c.authenticated(c.OLD_PRIVATE, old['cells'][bid]['prefix'])), scaler) for bid in ids]
            pack = {k: np.stack([p[k] for p in prefixes]) for k in
                    ('RAW','S','physical','soh_mask','point_mask','anchor_encoded','soh_real')}
            pack['anchor'] = pack.pop('anchor_encoded')
            pack.update(ids=np.asarray(ids), sources=np.asarray([by_id[b]['source_dataset'] for b in ids]),
                domains=np.asarray([by_id[b]['source_dataset'] for b in ids]),
                physical_cell_ids=np.asarray([by_id[b]['physical_cell_id'] for b in ids]),
                split_groups=np.asarray([by_id[b]['split_group_id'] for b in ids]),
                metadata=encode_metadata([by_id[b] for b in ids], mp),
                query_cycles=c.query_cycles(),query_indices=c.query_indices())
            states = []; vmasks = []; lmask = []
            for bid in ids:
                state = c.load_npz(c.authenticated(c.AUDIT_PRIVATE,census['cells'][bid]['capacity_npz']),('capacity_state',))['capacity_state']
                mask = c.load_npz(c.authenticated(c.OLD_PRIVATE,old['cells'][bid]['target']),('target_mask',))['target_mask']
                states.append(state); lmask.append(mask); vmasks.append(mask & (state == 1))
            pack['capacity_state'] = np.stack(states)
            pack['target_mask'] = np.stack(vmasks)
            pack['mask_L'] = np.stack(lmask)
            # Only train/validation labels are materialized before the selection barrier.
            if role != 'test':
                targets = [c.load_npz(c.authenticated(c.OLD_PRIVATE,old['cells'][b]['target']),('target_encoded','provenance')) for b in ids]
                pack['target_encoded'] = np.stack([p['target_encoded'] for p in targets])
                pack['provenance'] = np.stack([p['provenance'] for p in targets])
            c.require(np.isfinite(pack['RAW']).all() and np.isfinite(pack['S']).all() and np.isfinite(pack['metadata']).all(), 'NONFINITE_PREFIX_PACK')
            c.require(np.all(pack['RAW'][~np.broadcast_to(pack['point_mask'][:,:,:,None,:],pack['RAW'].shape)] == 0), 'UNMASKED_MISSING_RAW')
            c.require(np.array_equal(pack['physical'][:,:,0],pack['S']) and not pack['physical'][:,:,1:].any(), 'PHYSICAL_EXTRA_FIELDS')
            path = directory / (role + '.npz')
            c.save_npz(path, **pack)
            manifest['roles'][role] = _item(path)
            support = pack['target_mask'][:,c.query_indices()]
            manifest['support'][role] = {'cells':len(ids), 'groups':len(set(pack['split_groups'])),
                'V_future_points':int(pack['target_mask'][:,100:].sum()),
                'zero_query_cells':int((~support.any(axis=1)).sum()),
                'queries':[{'coordinate':int(q),'cells':int(support[:,i].sum()),
                    'groups':len(set(pack['split_groups'][support[:,i]]))} for i,q in enumerate(c.query_cycles())]}
        # A dense coordinate depends only on nodes with nonzero interpolation weight.
        q = c.query_cycles(); active = manifest['support']['train']['queries']
        no_source = np.asarray([r['cells']==0 for r in active])
        grid = np.arange(101,5001); right = np.searchsorted(q,grid,side='left'); right=np.clip(right,0,len(q)-1)
        left=np.maximum(right-1,0); exact=q[right]==grid; left=np.where(exact,right,left)
        unsupported=no_source[left] | no_source[right]
        for role in ('val','test'):
            mask = c.load_npz(c.PRIVATE/manifest['roles'][role]['path'],('target_mask',))['target_mask'][:,100:]
            manifest['support'][role]['dense_points_with_unsupported_interpolation_endpoint'] = int(mask[:,unsupported].sum())
        manifest['support']['unsupported_interpolation_definition']='At exact knots only that knot; between knots both positive-weight endpoints; no dense scored point removed.'
        c.write(directory/'manifest.json',manifest)
        index['splits'][split]=_item(directory/'manifest.json')
        public_support[split]=manifest['support']
    c.write(c.PRIVATE/'DATA_MANIFEST.json',index)
    c.write(c.PUBLIC/'QUERY_SUPPORT.json',public_support)
    return index

def load_manifest(split):
    index=c.read(c.PRIVATE/'DATA_MANIFEST.json')
    return c.read(c.authenticated(c.PRIVATE,index['splits'][split]))

def load_pack(split,role):
    c.require(role in ('train','val','test'),'UNKNOWN_ROLE')
    if role=='test':
        seal=c.read(c.PUBLIC/'SELECTION_COMPLETE.json')
        c.require(seal['status']=='COMPLETE' and seal['lock_sha256']==c.sha(c.LOCK),'TEST_REQUIRES_SELECTION_SEAL')
    manifest=load_manifest(split)
    pack=c.load_npz(c.authenticated(c.PRIVATE,manifest['roles'][role]))
    if role=='test':
        old=c.read(c.OLD_PRIVATE/'P0_DATA_MANIFEST.json')
        tt=[c.load_npz(c.authenticated(c.OLD_PRIVATE,old['cells'][str(b)]['target']),('target_encoded','provenance')) for b in pack['ids']]
        pack.update(target_encoded=np.stack([t['target_encoded'] for t in tt]),provenance=np.stack([t['provenance'] for t in tt]))
    c.require(np.array_equal(pack['query_cycles'],c.query_cycles()),'QUERY_GRID_CHANGED')
    return pack
