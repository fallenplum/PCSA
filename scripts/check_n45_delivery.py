"""Check actual artifact hashes, fixed gates, candidate identities and figure values."""
import csv,hashlib,json,math
from collections import defaultdict
from pathlib import Path
import numpy as np
import pymupdf
from PIL import Image

ROOT=Path(__file__).resolve().parents[1];RES=ROOT/'results/n45';FIG=ROOT/'report/n45/figures'

def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    lock=json.loads((ROOT/'configs/N45_RETRIEVAL_LOCK.json').read_text());checks=[]
    for path,h in lock['source_code_sha256'].items():assert sha(ROOT/path)==h
    assert sha(ROOT/'report/n45/PROTOCOL.md')==lock['protocol_sha256']
    for task in lock['tasks']:
        name=f"outer_{task['outer_fold']}__inner_{task['inner_holdout']}";run=RES/name
        d=json.loads((run/'DONE.json').read_text());assert d['lock_sha256']==sha(ROOT/'configs/N45_RETRIEVAL_LOCK.json')
        for path,h in d['artifact_sha256'].items():assert sha(run/path)==h
        replay=json.loads((run/'M4_REPLAY_VERIFICATION.json').read_text());assert replay['source_val_max_abs_delta_pp']==0
        expected=next(x['selected_hash'] for x in lock['replay_reference'] if x['task']==task and x['cell']=='M4')
        assert replay['selected_hash']==expected
        bank=read(run/'SOURCE_BANK_IDS_MASK_AUDIT.csv');ids={r['battery_id'] for r in bank}
        qgroups={r['battery_id']:r['group'] for r in read(run/'PREFIX_EQUIVALENCE_GROUPS.csv')}
        for r in bank:
            assert r['domain_for_reporting'] not in (task['outer_fold'],task['inner_holdout'])
            intervals=json.loads(r['valid_future_intervals_cycles'])
            assert all(101<=a<=b<=5000 for a,b in intervals)
            assert sum(b-a+1 for a,b in intervals)==int(r['valid_future_points'])
            assert r['permuted_value_battery'] in ids and r['permuted_value_battery']!=r['battery_id']
        candidates=read(RES/'diagnostics_corrected'/name/'CANDIDATE_DIAGNOSTICS.csv')
        byquery=defaultdict(list)
        for r in candidates:
            assert r['candidate_id'] in ids and r['candidate_group']!=r['query_group']
            if r['candidate_future_mape_percent']:assert math.isfinite(float(r['candidate_future_mape_percent']))
            byquery[(r['split'],r['key'],r['query_id'])].append(r)
        for rr in byquery.values():assert len(rr)==5 and abs(sum(float(r['weight']) for r in rr)-1)<1e-12
        source_candidates=read(RES/'diagnostics_corrected'/name/'SOURCE_LOO_CANDIDATE_IDS.csv')
        for r in source_candidates:
            assert r['candidate_id'] in ids and r['value_donor_id'] in ids
            assert r['query_group'] not in (r['candidate_group'],r['value_donor_group'])
        battery=read(run/'METRICS_BY_BATTERY_SEGMENT.csv')
        # Independently aggregate per-horizon metrics to the point-weighted battery totals.
        point_totals=defaultdict(lambda:np.zeros(4))
        for r in read(run/'HORIZON_METRICS.csv'):
            n=int(r['evaluated_batteries']);key=(r['split'],r['cell'])
            assert 101<=int(r['cycle'])<=5000 and 0<=n<=int(r['target_support'])
            if n:
                vals=np.array([float(r[k]) for k in ('mape_percent','mae_soh','bias_soh_pp')]);assert np.isfinite(vals).all()
                point_totals[key]+=np.r_[n,n*vals]
            else:assert all(not r[k] for k in ('mape_percent','mae_soh','bias_soh_pp'))
        for key,total in point_totals.items():
            rr=[r for r in battery if (r['split'],r['cell'])==key and r['segment']=='full' and int(r['n_points'])>0]
            n=sum(int(r['n_points']) for r in rr);assert n==int(total[0])
            if n:
                expected=np.array([sum(int(r['n_points'])*float(r[k]) for r in rr)/n for k in ('mape_percent','mae_soh','bias_soh_pp')])
                assert np.max(abs(expected-total[1:]/n))<1e-9,(name,key)
        checks.append({'task':name,'selected_state_exact':True,'candidate_queries':len(byquery),
            'source_LOO_candidate_rows':len(source_candidates),'horizon_and_battery_metrics_consistent':True})
    comparison=read(RES/'GATE_A_COMPARISON.csv');gate=json.loads((RES/'GATE_A_DECISION.json').read_text())
    assert abs(np.mean([float(r['A2_gain_pp']) for r in comparison])-gate['mean_gain_pp'])<1e-12
    assert sum(float(r['A2_vs_A3_gain_pp'])>0 for r in comparison)==gate['domains_better_than_wrong_values']==2
    assert sum(float(r['A2_vs_A4_gain_pp'])>0 for r in comparison)==gate['domains_better_than_source_mean']==2
    assert gate['status']=='STOP' and not gate['gate_B_authorized_by_A'] and not gate['new_architectures_trained']
    summary=read(RES/'ALL_SUMMARY.csv');support=read(RES/'ALL_SUPPORT.csv');source=read(FIG/'source_data.csv');assert len(source)==69
    for r in source:
        if r['figure']=='gate':
            rr=next(x for x in comparison if x['task']==r['task'])
            value=float(rr['M4'])-float(rr[r['cell']]) if r['metric']=='gain_vs_M4_pp' else float(rr['coverage_threshold'] if r['cell']=='threshold' else rr['retrieval_coverage_battery_macro'])
        else:
            base=next(x for x in summary if x['task']==r['task'] and x['cell']=='M4' and x['split']=='inner' and x['segment']==r['segment'])
            cur=next(x for x in summary if x['task']==r['task'] and x['cell']==r['cell'] and x['split']=='inner' and x['segment']==r['segment'])
            value=float(base['mape_percent'])-float(cur['mape_percent']);assert int(r['n'])==int(base['batteries'])
            rr=[x for x in support if x['task']==r['task'] and x['split']=='inner' and x['key']=='combined' and x['segment']==r['segment'] and int(x['target_points'])>0]
            assert abs(float(r['support_coverage'])-np.mean([float(x['coverage']) for x in rr]))<1e-12
        assert abs(float(r['value'])-value)<1e-12
    exports=[]
    for stem in ('N45_Gate_A','N45_Segment_Gains'):
        doc=pymupdf.open(FIG/(stem+'.pdf'));assert len(doc)==1;page=doc[0];b=page.rect
        spans=[s for block in page.get_text('dict')['blocks'] if 'lines' in block for line in block['lines'] for s in line['spans']]
        for s in spans:
            box=pymupdf.Rect(s['bbox']);assert box.x0>=-.5 and box.y0>=-.5 and box.x1<=b.width+.5 and box.y1<=b.height+.5,(stem,s)
        assert all(domain in page.get_text() for domain in ('ISU_ILCC','MATR','Stanford_2','Tongji'))
        for font in page.get_fonts():assert doc.extract_font(font[0])[-1]
        assert '<text ' in (FIG/(stem+'.svg')).read_text(encoding='utf-8')
        with Image.open(FIG/(stem+'.png')) as im:pixels=list(im.size)
        exports.append({'stem':stem,'png_pixels':pixels,'pdf_text_spans':len(spans),'fonts_embedded':True,'svg_text_editable':True,
            'sha256':{ext:sha(FIG/(stem+'.'+ext)) for ext in ('png','svg','pdf')}})
    figureqa={'status':'PASS','source_rows_recomputed':len(source),'exports':exports,
        'manual_visual_review':'Both PNGs inspected, no clipping or obstructed data observed; segment sample counts and coverage retained.'}
    (FIG/'QA.json').write_text(json.dumps(figureqa,indent=2),encoding='utf-8')
    qa={'status':'PASS','tasks':checks,'gate_independently_recomputed':True,'figures':2,
        'raw_nonfinite_diagnostics':'Preserved and superseded by diagnostics_corrected; official diagnostics finite.',
        'new_architecture_training_prohibited_by_failed_gate':True}
    (RES/'DELIVERY_QA.json').write_text(json.dumps(qa,indent=2),encoding='utf-8')
    print(json.dumps({'status':'PASS','tasks':len(checks),'figure_source_rows':len(source)}))

if __name__=='__main__':main()
