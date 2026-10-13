"""Delivery byte inventory and Git blob verification; no experiment mutation."""
from n35_common import *
import argparse,subprocess

def inventory():
    figs=['p2_three_seed_task_gain','trained_random_misaligned_saliency','l5_frozen_probe_mae_ci',
        'encoder_dataflow','frozen_three_view_r2_ci','p1_matrix_task_ranges','resource_pareto',
        'p2_horizon_bins','p2_seed_gain','patch_identity']
    jwrite(OUT/'FIGURE_QA.json',{'status':'PASS_FOR_REVIEWED_FIGURES','total_png_figures':len(list((ROOT/'report/figures/n35').glob('*.png'))),
        'review_method':'images actually viewed using view_image in this session; no claim all25 were manually viewed',
        'reviewed':[{'path':f'report/figures/n35/{f}.png','sha256':sha(ROOT/f'report/figures/n35/{f}.png'),
                     'legible_without_observed_clipping_or_overlap':True} for f in figs],
        'repairs':'saliency colorbar and resource parameter ticks repaired before final review',
        'drawio_xml_validation':{'errors':0,'warnings':0,'native_export':'UNAVAILABLE'}})
    manifest=OUT/'DELIVERY_FILES_SHA256.csv';files=set()
    for pattern in ['configs/N35*.json','src/models/n35_dual_axis/*.py','tests/test_n35*.py',
            'scripts/*n35*.py','audit/N35*.md','report/N35*.md','report/figures/n35/*','results/n35/**/*']:
        files.update(p for p in ROOT.glob(pattern) if p.is_file() and p!=manifest)
    cwrite(manifest,[{'path':p.relative_to(ROOT).as_posix(),'bytes':p.stat().st_size,'sha256':sha(p)} for p in sorted(files)])
    print(json.dumps({'inventory_files':len(files),'bytes':sum(p.stat().st_size for p in files)}))

def verify(ref):
    path=OUT/'DELIVERY_FILES_SHA256.csv';rr=list(csv.DictReader(path.open(encoding='utf-8-sig')))
    rr.append({'path':path.relative_to(ROOT).as_posix(),'sha256':sha(path),'bytes':path.stat().st_size})
    names=[(':'+r['path']) if ref=='index' else ref+':'+r['path'] for r in rr]
    p=subprocess.run(['git','cat-file','--batch'],cwd=ROOT,input=('\n'.join(names)+'\n').encode(),capture_output=True,check=True)
    offset=0;failures=[]
    for r in rr:
        end=p.stdout.index(b'\n',offset);header=p.stdout[offset:end].decode().split();offset=end+1
        if len(header)!=3 or header[1]!='blob':raise RuntimeError('missing blob '+r['path'])
        size=int(header[2]);blob=p.stdout[offset:offset+size];offset+=size+1
        if size!=int(r['bytes']) or hashlib.sha256(blob).hexdigest()!=r['sha256']:failures.append(r['path'])
    assert not failures, 'Git bytes differ from evidence inventory: '+repr(failures)
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    jwrite(ROOT/'.cache/n35_git_bytes_audit.json',{'status':'PASS','ref':ref,'head':commit,'files':len(rr),'failures':failures})
    print(json.dumps({'git_blob_bytes':'PASS','ref':ref,'files':len(rr),'head':commit}))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--verify-ref');args=parser.parse_args()
    if args.verify_ref:verify(args.verify_ref)
    else:inventory()
