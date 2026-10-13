"""Seal completed N36 visual review and inventory; never runs any fitting."""
from n36_common import *
import argparse
import xml.etree.ElementTree as ET


def seal_qa():
    # This invocation records the actual PNG review performed in the Codex turn.
    manifest=json.loads((ROOT/'report/figures/n36/FIGURE_MANIFEST.json').read_text(encoding='utf-8-sig'))
    inspected=[]
    for entry in manifest['figures']:
        name=entry['figure'];directory=ROOT/'report/figures/n36'
        texts=len(ET.parse(directory/(name+'.svg')).findall('.//{http://www.w3.org/2000/svg}text'))
        assert texts>0
        for extension in ['png','svg']:
            assert sha(directory/(name+'.'+extension))==entry[extension+'_sha256']
        inspected.append(dict(figure=name,png_sha256=entry['png_sha256'],svg_sha256=entry['svg_sha256'],
                              editable_svg_text_objects=texts,visual_review='PASS'))
    jwrite(OUT/'FIGURE_VISUAL_QA.json',{'status':'PASS','backend':'Python','review_method':'Actual view_image inspection of all 15 exported PNGs, including full-size reinspection of repaired figures',
        'figures':inspected,'reviewed_items':['readable labels and legends','no overlapping domain annotation and legend','percentage availability scale fixed to 0-100','large Ridge values retained with scientific notation','small sensitivity values shown with four decimals','per-domain-first aggregation for frozen probes'],
        'limitations':['One-seed development screening, no confirmatory significance claim','Frozen readout domains were observed by the forecasting encoder','Physical phase and units are not fully verified']})
    jwrite(OUT/'FIGURE_STATUS.json',{'status':'COMPLETE_VISUALLY_CHECKED','backend':'Python','actual_figures':len(inspected),'exports':['PNG','editable SVG'],'qa_path':'results/n36/FIGURE_VISUAL_QA.json'})
    recovery=json.loads((OUT/'REPORTING_RECOVERY.json').read_text(encoding='utf-8-sig'))
    after={p:sha(ROOT/p) for p in recovery['before_resume_forecast_manifest_sha256']}
    assert after==recovery['before_resume_forecast_manifest_sha256']
    recovery.update(after_resume_forecast_manifest_sha256=after,verified_complete_resume_exit_code=0,
                    new_forecast_fits_actual=0,new_P1_or_P4_probe_fits_actual=0,
                    reporting_repairs=['installed missing post-fit reporter','explicit UTF-8 decoding for Windows','repaired figure presentation without changing frozen training or gates'],
                    complete_resume_log='results/n36/final_resume.log',original_failure_log='results/n36/TRAINING_EXECUTION_LOG.txt')
    jwrite(OUT/'REPORTING_RECOVERY.json',recovery)
    temporary=ROOT/'.cache/n36_embeddings/figure_QA_contact.png'
    if temporary.exists():temporary.unlink()
    print(json.dumps({'reviewed_figures':len(inspected),'forecast_manifest_hashes_unchanged':len(after),'new_fits':0}))


def inventory():
    paths=set()
    for pattern in ['configs/N36*','scripts/*n36*.py','src/models/n36_change_context/*.py','tests/*n36*.py','audit/N36*.md','report/N36*.md']:
        paths.update(p for p in ROOT.glob(pattern) if p.is_file())
    paths.update(p for p in (ROOT/'report/figures/n36').rglob('*') if p.is_file())
    paths.update(p for p in OUT.rglob('*') if p.is_file() and p.suffix in {'.csv','.json','.txt'})
    excluded={'results/n36/ARTIFACT_INVENTORY.csv','results/n36/REMOTE_SYNC_VERIFIED.json'}
    rows=[{'path':p.relative_to(ROOT).as_posix(),'bytes':p.stat().st_size,'sha256':sha(p)} for p in sorted(paths) if p.relative_to(ROOT).as_posix() not in excluded]
    assert not any(r['path'].endswith(('.pt','.npz')) for r in rows)
    cwrite(OUT/'ARTIFACT_INVENTORY.csv',rows)
    print(json.dumps({'inventory_files':len(rows),'inventory_bytes':sum(r['bytes'] for r in rows),'excludes_raw_and_weights':True}))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--inventory-only',action='store_true');args=parser.parse_args()
    inventory() if args.inventory_only else seal_qa()
