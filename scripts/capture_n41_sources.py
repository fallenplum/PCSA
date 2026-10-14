"""Capture primary paper/code metadata; PDFs stay local, not in the deliverable."""
from pathlib import Path
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
import requests
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
SOURCES = [
    ('BatteryMFormer','paper','https://arxiv.org/pdf/2605.27044v1'),
    ('ImplicitForecaster','paper','https://papers.nips.cc/paper_files/paper/2025/file/0e82ef0c89df6a6eff8734ea7e27c42f-Paper-Conference.pdf'),
    ('FreDF','paper','https://proceedings.iclr.cc/paper_files/paper/2025/file/1457fb1e5d72cdc4ecd88bc10f916095-Paper-Conference.pdf'),
    ('BatteryMFormer','code','https://raw.githubusercontent.com/Ruifeng-Tan/BatteryMFormer/master/models/BatteryMFormer.py'),
    ('ImplicitForecaster','code','https://raw.githubusercontent.com/rakuyorain/Implicit-Forecaster/main/layers/IFT_EncDec.py'),
    ('FreDF','code','https://raw.githubusercontent.com/Master-PLC/FreDF/main/exp/exp_long_term_forecasting.py'),
]


def capture(item):
    name,kind,url=item
    path=ROOT/'.cache/n41_literature'/f'{name}.{ "pdf" if kind=="paper" else "py"}'
    path.parent.mkdir(parents=True,exist_ok=True)
    try:
        response=requests.get(url,timeout=40)
        response.raise_for_status()
        path.write_bytes(response.content)
        out={'name':name,'kind':kind,'url':url,'status':'CAPTURED','http_status':response.status_code,
             'bytes':len(response.content),'sha256':hashlib.sha256(response.content).hexdigest(),
             'local_cache':path.relative_to(ROOT).as_posix()}
        if kind=='paper':
            reader=PdfReader(path)
            texts=[page.extract_text() or '' for page in reader.pages]
            path.with_suffix('.txt').write_text('\n\n'.join(texts),encoding='utf-8')
            out['pages']=len(reader.pages)
            out['keyword_pages']={term:[i+1 for i,t in enumerate(texts) if term.lower() in t.lower()]
                                  for term in ['inductive','autocorrelation','global view','Theorem','Ablation']}
        return out
    except Exception as error:
        return {'name':name,'kind':kind,'url':url,'status':'UNAVAILABLE','error':str(error)}


def main():
    with ThreadPoolExecutor(max_workers=3) as pool:
        records=list(pool.map(capture,SOURCES))
    out=ROOT/'report/n41/PRIMARY_SOURCES.json';out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps({'verified_on':'2026-10-14','sources':records,
                   'papers_are_not_redistributed':True,'code_not_copied_into_model':True},indent=2)+'\n',encoding='utf-8')
    print(json.dumps(records))


if __name__=='__main__':
    main()
