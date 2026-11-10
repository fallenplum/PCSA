"""Remove only the explicitly invalid eighty units' redundant binary outputs."""
import argparse
import hashlib
import json
from pathlib import Path


def sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''):
            digest.update(block)
    return digest.hexdigest()


def save(path,value):
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,indent=2),encoding='utf-8')
    temporary.replace(path)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--project',type=Path,required=True)
    parser.add_argument('--old-private-parent',type=Path,required=True)
    parser.add_argument('--additional-private-parent',type=Path)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    project=args.project.resolve()
    parent=args.old_private_parent.resolve()
    parents=[parent]
    if args.additional_private_parent:
        parents.append(args.additional_private_parent.resolve())
    expected={'viq_only_10lodo_new_baselines_v1':50,'viq_only_10lodo_smamba_v1':30}
    rows=[]
    seen=set()
    for stage,count in expected.items():
        root=parent/stage
        if root.is_symlink() or root.resolve().parent!=parent:
            raise ValueError('OLD_STAGE_OUTSIDE_AUTHORIZED_PARENT')
        receipts=project/'results'/stage/'fits'
        units=[json.loads(path.read_text())['unit']['name'] for path in receipts.glob('*.json')]
        if len(units)!=count or len(set(units))!=count:
            raise ValueError('EXACT_INVALID_UNIT_REGISTRY_REQUIRED_'+stage)
        for unit in units:
            for role in ('fits','evaluations'):
                directory=root/role/unit
                if not directory.exists():
                    continue
                for path in sorted(directory.rglob('*')):
                    if path.is_file() and path.suffix in ('.pt','.npz'):
                        absolute=path.resolve()
                        owners=[base for base in parents
                                if absolute.is_relative_to(base/stage/role/unit)]
                        if len(owners)!=1:
                            raise ValueError('BINARY_OUTSIDE_INVALID_STAGE')
                        if absolute in seen:
                            continue
                        seen.add(absolute)
                        owner=owners[0]
                        rows.append(dict(stage=stage,unit=unit,storage_parent=str(owner),
                            relative_path=str(absolute.relative_to(owner/stage)),bytes=path.stat().st_size,
                            sha256=sha(path),deleted=False))
    result=dict(status='PLANNED',allowed_old_stages=expected,files=rows,
                candidate_bytes=sum(row['bytes'] for row in rows),deleted_bytes=0,
                protected='all common data/scalers/splits, valid extension, SR/PM16/NORM/FUSE, and text audit files')
    args.manifest.parent.mkdir(parents=True,exist_ok=True)
    if args.manifest.exists():
        raise ValueError('CLEANUP_LEDGER_ALREADY_EXISTS_KEEP_PRIOR_RECORD')
    save(args.manifest,result)
    if args.execute:
        # Hashes and the complete absolute target boundary were checked above.
        for row in rows:
            path=Path(row['storage_parent'])/row['stage']/row['relative_path']
            if path.stat().st_size!=row['bytes'] or sha(path)!=row['sha256']:
                raise ValueError('FILE_CHANGED_AFTER_CLEANUP_INVENTORY')
            path.unlink()
            row['deleted']=True
            result['deleted_bytes']+=row['bytes']
            save(args.manifest,result)
        result['status']='INVALID_BINARIES_REMOVED_AUDIT_RETAINED'
        save(args.manifest,result)
    print(result['status'],len(rows),result['deleted_bytes'],flush=True)


if __name__=='__main__':
    main()
