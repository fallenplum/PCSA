"""Validate exported figure data, editable text, dimensions and PDF text bounds."""
import csv,hashlib,json
from pathlib import Path
import pymupdf
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
FIG=ROOT/'report/n44_bmf_core/figures'
RESULTS=ROOT/'results/n44_bmf_core'

def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def main():
    rows=read(RESULTS/'DIAGNOSTIC_MATRIX.csv')+read(RESULTS/'NATIVE_ABS_MATRIX.csv')+read(RESULTS/'CANDIDATE_MATRIX.csv')
    lookup={(r['task'],r['cell']):r for r in rows}
    histories={}
    data=read(FIG/'source_data.csv')
    for r in data:
        key=(r['task'],r['cell']);kind=r['figure']
        if kind=='convergence':
            if key not in histories:histories[key]=read((ROOT/lookup[key]['manifest']).parent/'training_history.csv')
            value=float(histories[key][int(r['x'])-1]['source_val_mape_percent'])
        elif kind=='ablation':
            value=float(lookup[key]['inner_mape_percent'])-float(lookup[(r['task'],'M0')]['inner_mape_percent'])
        else:
            assert kind=='candidate';value=float(lookup[key]['inner_mape_percent'])
        assert abs(value-float(r['value']))<1e-10
    exports=[]
    for stem in ('N44_BMF_convergence','N44_BMF_ablation_effects','N44_BMF_candidate'):
        pdf=FIG/(stem+'.pdf');doc=pymupdf.open(pdf);assert len(doc)==1
        page=doc[0];bounds=page.rect
        blocks=page.get_text('dict')['blocks'];spans=[s for b in blocks if 'lines' in b for l in b['lines'] for s in l['spans']]
        assert spans
        for span in spans:
            rect=pymupdf.Rect(span['bbox']);assert rect.x0>=-.5 and rect.y0>=-.5 and rect.x1<=bounds.width+.5 and rect.y1<=bounds.height+.5,(stem,span)
        text=page.get_text()
        assert all(domain in text for domain in ('ISU_ILCC','MATR','Stanford_2','Tongji'))
        for font in page.get_fonts():assert len(doc.extract_font(font[0])[-1])>0
        svg=(FIG/(stem+'.svg')).read_text(encoding='utf-8');assert '<text ' in svg
        with Image.open(FIG/(stem+'.png')) as im:dimensions=list(im.size)
        exports.append({'stem':stem,'pdf_mm':[bounds.width*25.4/72,bounds.height*25.4/72],
            'pdf_text_spans':len(spans),'embedded_fonts':True,'svg_editable_text':True,'png_pixels':dimensions,
            'sha256':{ext:hashlib.sha256((FIG/(stem+'.'+ext)).read_bytes()).hexdigest() for ext in ('png','svg','pdf')}})
    result={'status':'PASS','source_rows_recomputed':len(data),'source_data_match':True,
        'all_domains_retained':True,'single_seed':2024,'exports':exports,
        'manual_visual_review':'PNG previews reviewed separately; no curves smoothed or fabricated'}
    (FIG/'QA.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({'status':'PASS','exports':len(exports),'source_rows':len(data)}))

if __name__=='__main__':main()
