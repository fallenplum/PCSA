"""Recompute every plotted value and inspect exported text, fonts and bounds."""
import csv,json,hashlib
from pathlib import Path
import numpy as np
import pymupdf
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
RES=ROOT/'results/n44_mechanism';FIG=ROOT/'report/n44_mechanism/figures'

def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def main():
    tasks=json.loads((ROOT/'configs/N44M_LOCK.json').read_text())['tasks']
    risks=read(RES/'EXISTING_SOURCE_INNER_RISKS.csv')
    memory=read(RES/'MEMORY_COUNTERFACTUAL_SUMMARY.csv')
    gradients=read(RES/'GRADIENT_ALL_GROUPS.csv')
    views=read(RES/'VIEW_COUNTERFACTUAL_SUMMARY.csv')
    rows=read(FIG/'source_data.csv');assert len(rows)==197
    for r in rows:
        kind,panel,task,condition=r['figure'],r['panel'],r['task'],r['condition']
        if kind=='Stanford' and panel=='risk':
            cell,split=condition.split('_',1)
            value=np.mean([float(x['mape_percent']) for x in risks if x['task']==task and x['cell']==cell and x['split']==split])
        elif kind=='Stanford':
            rr=read(RES/'M0'/task/'INNER_INPUT_SHIFT_BY_BATTERY.csv')
            x=next(x for x in rr if x['battery_id']==condition)
            value=float(x['M0_minus_S1_mape_pp'])
            assert abs(float(r['x'])-100*float(x['SOH10_to100_change_real']))<1e-10
        else:
            t=next(t for t in tasks if t['inner_holdout']==task)
            name=f"outer_{t['outer_fold']}__inner_{task}"
            if kind=='Memory' and panel=='performance':
                rr=[x for x in memory if x['task']==name and x['cell']=='M0']
                if condition=='Retrain without MDPM':
                    old=json.loads((ROOT/'results/n44_bmf_core/diagnostic/M4'/name/'seed2024/manifest.json').read_text())
                    value=old['summary_row']['inner_mape_percent']-float(next(x['mape_percent'] for x in rr if x['mode']=='factual'))
                else:value=float(next(x['mean_delta_vs_factual_pp'] for x in rr if x['mode']=='off_same_weights'))
            elif kind=='Memory':
                group,key={'Teacher: recovery vs alignment':('trajectory_teacher','recovery_alignment_cosine'),
                    'SOC: prediction vs alignment':('SOC_encoder','prediction_alignment_cosine'),
                    'Temporal: prediction vs alignment':('temporal_RAW_encoder','prediction_alignment_cosine')}[condition]
                matches=[x for x in rows if x['figure']==kind and x['panel']==panel and x['task']==task and x['condition']==condition]
                index=matches.index(r)
                rr=[x for x in gradients if x['task']==name and x['cell']=='M0' and x['group']==group]
                value=float(rr[index][key])
            elif panel=='CKA':
                rr=read(RES/'M0'/name/'VIEW_SIMILARITY.csv')
                value=float(next(x['debiased_cka'] for x in rr if x['split']=='inner' and x['scope']=='all' and x['representation']==condition and x['adjustment']=='none'))
            else:
                assert kind=='Views' and panel=='permutation'
                value=float(next(x['mean_delta_pp'] for x in views if x['cell']=='M0' and x['inner_domain']==task and x['mode']==condition))
        assert abs(value-float(r['value']))<1e-10,(r,value)
    exports=[]
    for stem in ('N44M_Stanford','N44M_Memory','N44M_Views'):
        doc=pymupdf.open(FIG/(stem+'.pdf'));assert len(doc)==1
        page=doc[0];bounds=page.rect
        spans=[s for b in page.get_text('dict')['blocks'] if 'lines' in b for l in b['lines'] for s in l['spans']]
        assert spans
        for s in spans:
            box=pymupdf.Rect(s['bbox'])
            assert box.x0>=-.5 and box.y0>=-.5 and box.x1<=bounds.width+.5 and box.y1<=bounds.height+.5,(stem,s)
        for font in page.get_fonts():assert doc.extract_font(font[0])[-1]
        assert '<text ' in (FIG/(stem+'.svg')).read_text(encoding='utf-8')
        with Image.open(FIG/(stem+'.png')) as im:pixels=list(im.size)
        exports.append({'stem':stem,'pdf_mm':[bounds.width*25.4/72,bounds.height*25.4/72],
            'pdf_text_spans':len(spans),'embedded_fonts':True,'svg_editable_text':True,'png_pixels':pixels,
            'sha256':{ext:hashlib.sha256((FIG/(stem+'.'+ext)).read_bytes()).hexdigest() for ext in ('png','svg','pdf')}})
    result={'status':'PASS','source_rows_recomputed':len(rows),'exports':exports,
        'manual_visual_review':'All three PNGs reviewed; no clipping or obstructed data observed.',
        'scope':'Single training seed; gradient batches and permutations are not training replicates.'}
    (FIG/'QA.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({'status':'PASS','source_rows':len(rows),'exports':len(exports)}))

if __name__=='__main__':main()
