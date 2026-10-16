"""Freeze paths for already selected identities; do not deserialize any data."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
from feasibility_core import safe_basename

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True,type=Path);ap.add_argument('--raw-root',required=True,type=Path);ap.add_argument('--processed-root',required=True,type=Path);args=ap.parse_args()
    out=args.out.resolve();private=out/'local_private';destination=private/'located_files.json'
    if destination.exists():raise RuntimeError('Location plan already frozen; no replacement')
    selection=json.loads((private/'selection.json').read_text(encoding='utf-8'))
    rows=[];summary=[]
    for r in selection['selected']:
        bid=safe_basename(r['battery_id']);domain=r['domain'];soh_folder='total_MICH' if domain=='MICH' else domain
        raw_dir=args.raw_root/domain;soh_dir=args.processed_root/soh_folder
        def matches(folder):return sorted(p for p in folder.iterdir() if p.is_file() and p.name==bid) if folder.is_dir() else []
        raw=matches(raw_dir);soh=matches(soh_dir)
        meta=lambda p:{'path':str(p.resolve()),'bytes':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns}
        rows.append({'domain':domain,'battery_id':bid,'raw':list(map(meta,raw)),'processed_SOH':list(map(meta,soh)),
                     'raw_folder_rule':'original BatteryLife dataset/domain; no alternate sample',
                     'processed_folder_rule':'current configured loader: MICH->total_MICH; otherwise canonical domain; exact filename after documented Tongji -# to -- rename'})
        summary.append({'domain':domain,'raw_candidates':len(raw),'processed_SOH_candidates':len(soh),
                        'raw_MiB':round(raw[0].stat().st_size/2**20,2) if len(raw)==1 else None})
    with destination.open('x',encoding='utf-8') as f:json.dump({'created_utc':datetime.now(timezone.utc).isoformat(),'private_do_not_publish':True,'records':rows},f,ensure_ascii=False,indent=2);f.write('\n')
    with (out/'LOCATION_SUMMARY.json').open('x',encoding='utf-8') as f:json.dump(summary,f,indent=2);f.write('\n')
    print(json.dumps(summary))

if __name__=='__main__':main()
