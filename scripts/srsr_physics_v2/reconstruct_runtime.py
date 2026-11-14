"""Reconstruct exact registered code and explicitly supplied private bindings."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def reconstruct(args):
    repository = Path(args.repository).resolve()
    destination = Path(args.destination).resolve()
    assert destination != repository and not repository.is_relative_to(destination)
    config = repository/'configs/srsr_physics_v2'
    lock = read(config/'EXECUTION_LOCK.json')
    required = ('parent_binding','parent_private_root','parent_runtime_root','parent_public_root',
                'parent_prefix_features','original_data_root','private_root','initializations',
                'pm16_initializers','public_root')
    if not args.code_only:
        assert all(getattr(args,name) for name in required), 'EXPLICIT_PRIVATE_DATA_AND_CHECKPOINT_BINDINGS_REQUIRED'
        parent_public = Path(args.parent_public_root).resolve()
        assert parent_public.is_dir(), 'EXPLICIT_PARENT_PUBLIC_ROOT_MISSING'
        for name in ('FINAL_SUMMARY.json','R0_SOURCE_CERTIFICATION.json','ALL_SOURCE_SELECTIONS_SEALED.json'):
            assert (parent_public/name).is_file(), 'PARENT_PUBLIC_SUMMARY_MISSING_'+name
        for name, key in (('R0_SOURCE_CERTIFICATION.json','historical_R0_source_certification_sha256'),
                          ('ALL_SOURCE_SELECTIONS_SEALED.json','historical_source_seal_sha256')):
            assert sha(parent_public/name) == lock[key], 'PARENT_SOURCE_SUMMARY_SHA_MISMATCH_'+name
    if destination.exists():
        assert not any(destination.iterdir()), 'USE_AN_EMPTY_RUNTIME_DESTINATION'
    destination.mkdir(parents=True, exist_ok=True)
    sources = repository/'research/srsr_physics_v1/source_snapshot'
    shutil.copytree(sources, destination, dirs_exist_ok=True)
    for package in ('srsr_physics_v1','srsr_physics_v2'):
        shutil.copytree(repository/'scripts'/package, destination/'scripts'/package,
                        dirs_exist_ok=True, ignore=shutil.ignore_patterns('__pycache__'))
    for package in ('scripts','src'):
        namespace = destination/package/'__init__.py'
        if not namespace.exists():
            namespace.write_bytes(b'')
    shutil.copyfile(config/'SPEC.json', destination/'SPEC.json')
    shutil.copyfile(config/'EXECUTION_LOCK.json', destination/'EXECUTION_LOCK.json')
    assert sha(destination/'SPEC.json') == lock['spec_sha256']
    for name, expected in lock['code_sha256'].items():
        relative = PurePosixPath(name)
        assert not relative.is_absolute() and '..' not in relative.parts
        path = destination.joinpath(*relative.parts)
        assert path.is_relative_to(destination) and sha(path) == expected, name
    supplement = config/'DIAGNOSTICS_PROTOCOL_SUPPLEMENT.json'
    if supplement.exists():
        protocol = read(supplement)
        assert protocol['training_execution_lock_sha256'] == sha(destination/'EXECUTION_LOCK.json')
        for name, expected in protocol['implementation_sha256'].items():
            assert sha(destination/'scripts/srsr_physics_v2'/name) == expected, name
        shutil.copyfile(supplement,destination/'DIAGNOSTICS_PROTOCOL_SUPPLEMENT.json')
    result = dict(status='REGISTERED_CODE_VERIFIED_PRIVATE_INPUTS_NOT_BOUND',
                  registered_python_files_verified=len(lock['code_sha256']),
                  spec_sha256=sha(destination/'SPEC.json'),
                  execution_lock_sha256=sha(destination/'EXECUTION_LOCK.json'),
                  arrays_or_checkpoints_decoded=0, optimizer_updates=0)
    if args.code_only:
        return result
    private = Path(args.private_root).resolve()
    original_data = Path(args.original_data_root).resolve()
    parent = read(args.parent_binding)
    parent_runtime = Path(args.parent_runtime_root).resolve()
    parent.update(runtime_root=str(parent_runtime), private_root=str(Path(args.parent_private_root).resolve()),
                  public_root=str(parent_public),
                  existing_root=str(original_data), prefix_features=str(Path(args.parent_prefix_features).resolve()),
                  execution_lock=str(parent_runtime/'EXECUTION_LOCK.json'),
                  nested_contracts=str(parent_runtime/'NESTED_SOURCE_CONTRACTS.json'))
    assert sha(parent['prefix_features']) == parent['prefix_features_sha256']
    assert sha(parent['execution_lock']) == lock['original_execution_lock_sha256']
    parent_path = destination/'PARENT_BINDING_PRIVATE.json'
    parent_path.write_bytes((json.dumps(parent, indent=2)+'\n').encode('utf-8'))
    initializers = {}
    certification = read(repository/'results/srsr_physics_v2/INITIALIZATION_CERTIFICATION.json')
    original_hashes = {str(row['seed']): row['initializer_archive_sha256'] for row in certification['metadata']}
    for seed, expected in original_hashes.items():
        path = Path(args.pm16_initializers).resolve()/f'PM16_seed{seed}.pt'
        assert sha(path) == expected
        # This private legacy field accepts an absolute path on relocation.
        initializers[seed] = dict(relative_path=str(path),sha256=expected)
    archives = Path(args.initializations).resolve()
    for entry in lock['initializations'].values():
        relative = PurePosixPath(entry['relative_path'])
        source = archives/relative.name
        assert sha(source) == entry['archive_sha256']
        path = destination.joinpath(*relative.parts)
        path.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source,path)
    prefix = private/'PREFIX_FEATURES_V2.npz'
    assert sha(prefix) == lock['prefix_features_sha256']
    for context, expected in lock['data_manifest_sha256'].items():
        assert sha(private/'data'/context/'MANIFEST.json') == expected
    binding = dict(runtime_root=str(destination),private_root=str(private),public_root=str(Path(args.public_root).resolve()),
                   existing_root=str(original_data),prefix_features=str(prefix),prefix_features_sha256=sha(prefix),
                   parent_binding=str(parent_path),execution_lock=str(destination/'EXECUTION_LOCK.json'),
                   initializers=initializers)
    (destination/'BINDING_PRIVATE.json').write_bytes((json.dumps(binding,indent=2)+'\n').encode('utf-8'))
    result.update(status='REGISTERED_CODE_AND_EXPLICIT_PRIVATE_BINDINGS_VERIFIED',
                  registered_initialization_archives_verified=len(lock['initializations']),
                  parent_public_root_explicitly_bound=True,
                  parent_source_summary_hashes_verified=True,
                  parent_target_summary_contents_read=False,
                  command='python -m scripts.srsr_physics_v2.study --binding BINDING_PRIVATE.json --spec SPEC.json',
                  command_working_directory='the reconstructed runtime directory')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repository',default=str(Path(__file__).resolve().parents[2]))
    parser.add_argument('--destination',required=True)
    parser.add_argument('--code-only',action='store_true')
    for name in ('parent-binding','parent-private-root','parent-runtime-root','parent-public-root','parent-prefix-features',
                 'original-data-root','private-root','initializations','pm16-initializers','public-root'):
        parser.add_argument('--'+name)
    print(json.dumps(reconstruct(parser.parse_args()),indent=2))
