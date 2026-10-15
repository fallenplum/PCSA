"""Read public primary sources; never execute downloaded research code."""
from pathlib import Path
import hashlib, json, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
import requests

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / '.cache/n44_literature'
OUT = ROOT / 'report/n44'
SOURCES = [
 ('DifferentialTransformer', 'paper', 'https://proceedings.iclr.cc/paper_files/paper/2025/file/00b67df24009747e8bbed4c2c6f9c825-Paper-Conference.pdf'),
 ('DifferentialTransformer', 'code', 'https://raw.githubusercontent.com/microsoft/unilm/master/Diff-Transformer/multihead_diffattn.py'),
 ('TimeBridge', 'paper', 'https://raw.githubusercontent.com/mlresearch/v267/main/assets/liu25cb/liu25cb.pdf'),
 ('TimeBridge', 'code', 'https://raw.githubusercontent.com/Hank0626/TimeBridge/main/layers/SelfAttention_Family.py'),
 ('BatteryGPT', 'publisher', 'https://www.nature.com/articles/s41467-025-66819-0'),
 ('VisionTS', 'code', 'https://raw.githubusercontent.com/Keytoyze/VisionTS/main/visionts/model.py'),
 ('IntegralTransformer_overlap_only', 'preprint', 'https://arxiv.org/html/2508.18387v1'),
]

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def fetch(item):
    name, kind, url = item
    rec = dict(name=name, kind=kind, url=url)
    try:
        r = requests.get(url, timeout=50); r.raise_for_status()
        suffix = '.pdf' if 'pdf' in r.headers.get('Content-Type','') or url.endswith('.pdf') else '.txt'
        path = CACHE / (name + '_' + kind + suffix)
        path.write_bytes(r.content)
        rec.update(status='CAPTURED', http_status=r.status_code, bytes=len(r.content),
                   sha256=digest(path), cache=path.relative_to(ROOT).as_posix())
        if suffix == '.pdf':
            import fitz
            with fitz.open(path) as doc:
                text = '\n'.join(f'\n[PDF PAGE {i+1}]\n'+p.get_text() for i,p in enumerate(doc))
                path.with_suffix('.txt').write_text(text, encoding='utf-8')
                rec['pages'] = len(doc)
    except Exception as e:
        rec.update(status='UNAVAILABLE', error=repr(e))
    return rec

def main():
    CACHE.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        records = list(pool.map(fetch, SOURCES))
    previous = json.loads((ROOT/'report/n42/PRIMARY_SOURCES.json').read_text())
    for rec in previous['sources']:
        if rec['name'] not in ('BatteryMFormer','PBT','DITING'):
            continue
        local = rec.get('cache',rec.get('local_cache'))
        if local and (ROOT/local).exists():
            assert digest(ROOT/local)==rec['sha256']
        records.append(dict(rec, reuse='unchanged N41/N42 source capture; publication page rechecked in N44'))
    (OUT/'PRIMARY_SOURCES.json').write_text(json.dumps(dict(captured_unix=time.time(),sources=records,
        downloaded_code_executed=False), ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    script = Path('C:/Users/23301/.codex/skills/cumcm-step-review/tools/paper_search/scripts/hybrid_scholar.py')
    queries = ['battery degradation forecasting transformer', 'Differential Transformer', 'TimeBridge Non Stationarity']
    searches=[]
    for query in queries:
        r = subprocess.run([sys.executable,str(script),'--query',query,'--year-from','2025','--year-to','2026','--limit','8','--json'],
            capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=150)
        text=r.stdout; begin=text.find('{')
        try: result=json.loads(text[begin:])
        except Exception: result={'parse_failed':True,'stdout':text[-2000:]}
        searches.append(dict(query=query,returncode=r.returncode,result=result,stderr=r.stderr[-1500:]))
    (OUT/'SEARCH_RESULTS.json').write_text(json.dumps(searches,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'sources':[(r['name'],r['kind'],r['status']) for r in records],
                      'searches':[(r['query'],r['result'].get('stats')) for r in searches]}),flush=True)

if __name__=='__main__':main()
