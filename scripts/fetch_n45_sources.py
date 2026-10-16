"""Capture primary-source checksums; temporary papers are not part of delivery."""
import concurrent.futures,hashlib,json,time
from pathlib import Path
import requests

ROOT=Path(__file__).resolve().parents[1];CACHE=ROOT/'.cache/n45_sources';REPORT=ROOT/'report/n45'
PROXY={'http':'http://127.0.0.1:7897','https':'http://127.0.0.1:7897'}

def get(url):
    response=requests.get(url,timeout=45,proxies=PROXY);response.raise_for_status();return response.content

def main():
    CACHE.mkdir(parents=True,exist_ok=True);REPORT.mkdir(parents=True,exist_ok=True)
    raft=json.loads(get('https://api.github.com/repos/archon159/RAFT/commits/main'))['sha']
    sources={'RAFT_retrieval':f'https://raw.githubusercontent.com/archon159/RAFT/{raft}/layers/Retrieval.py',
        'RAFT_model':f'https://raw.githubusercontent.com/archon159/RAFT/{raft}/models/RAFT.py',
        'BMF_model':'https://raw.githubusercontent.com/Ruifeng-Tan/BatteryMFormer/febe174032ad4861fa057b9af23f5bcee8a8fb77/models/BatteryMFormer.py',
        'RAFT_paper':'https://arxiv.org/pdf/2505.04163','BMF_paper':'https://arxiv.org/pdf/2605.27044',
        'RKD_paper':'https://arxiv.org/pdf/1904.05068','VICReg_paper':'https://arxiv.org/pdf/2105.04906',
        'PCGrad_paper':'https://proceedings.neurips.cc/paper/2020/file/3fe78a8acf5fda99de95303940a2420c-Paper.pdf',
        'CAGrad_paper':'https://papers.nips.cc/paper/2021/file/9d27fdf2477ffbff837d73ef7ae23db9-Paper.pdf'}
    def capture(item):
        name,url=item
        try:
            data=get(url);pdf=name.endswith('paper');path=CACHE/(name+('.pdf' if pdf else '.txt'));path.write_bytes(data)
            r={'name':name,'url':url,'status':'CAPTURED','sha256':hashlib.sha256(data).hexdigest(),'bytes':len(data),'temporary_path':path.relative_to(ROOT).as_posix()}
            if pdf:
                import pymupdf
                doc=pymupdf.open(path);r['pages']=len(doc)
            return r
        except Exception as e:return {'name':name,'url':url,'status':'ERROR','error':str(e)}
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:receipts=list(pool.map(capture,sources.items()))
    report={'fetched_at_unix':time.time(),'RAFT_official_commit':raft,'BMF_official_commit':'febe174032ad4861fa057b9af23f5bcee8a8fb77',
        'sources':receipts,'third_party_papers_and_code_redistributed':False}
    (REPORT/'PRIMARY_SOURCES.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report))

if __name__=='__main__':main()
