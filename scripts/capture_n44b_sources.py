"""Public primary-source snapshots and exact paper/code provenance, no execution."""
import concurrent.futures,hashlib,json,subprocess,sys
from pathlib import Path
import requests
import pymupdf

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'report/n44_bmf_core';CACHE=ROOT/'.cache/n44_bmf_sources'
SOURCE=ROOT.parent/'_n40_prefix_adaptive_refinement_worktree'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    OUT.mkdir(parents=True,exist_ok=True);CACHE.mkdir(parents=True,exist_ok=True)
    session=requests.Session();session.headers['User-Agent']='PCSA research source verification'
    info=session.get('https://api.github.com/repos/Ruifeng-Tan/BatteryMFormer',timeout=35);info.raise_for_status()
    branch=info.json()['default_branch'];commit=session.get(f'https://api.github.com/repos/Ruifeng-Tan/BatteryMFormer/commits/{branch}',timeout=35);commit.raise_for_status();revision=commit.json()['sha']
    urls=[('BMF_model',f'https://raw.githubusercontent.com/Ruifeng-Tan/BatteryMFormer/{revision}/models/BatteryMFormer.py'),
       ('BMF_attention',f'https://raw.githubusercontent.com/Ruifeng-Tan/BatteryMFormer/{revision}/layers/SelfAttention_Family.py'),
       ('BMF_decoder',f'https://raw.githubusercontent.com/Ruifeng-Tan/BatteryMFormer/{revision}/layers/Transformer_EncDec.py'),
       ('BMF_train',f'https://raw.githubusercontent.com/Ruifeng-Tan/BatteryMFormer/{revision}/run_main.py'),
       ('BMF_hyperparameters',f'https://raw.githubusercontent.com/Ruifeng-Tan/BatteryMFormer/{revision}/assets/per_fold_hyperparameters.md'),
       ('NST_model','https://raw.githubusercontent.com/thuml/Nonstationary_Transformers/main/ns_models/ns_Transformer.py'),
       ('TimeMixer_model','https://raw.githubusercontent.com/kwuking/TimeMixer/main/models/TimeMixer.py'),
       ('BatteryLife_paper','https://arxiv.org/pdf/2502.18807'),
       ('NST_paper','https://proceedings.neurips.cc/paper_files/paper/2022/file/4054556fcaa934b0bf76da52cf4f92cb-Paper-Conference.pdf')]
    def capture(item):
        name,url=item
        try:
            response=requests.get(url,timeout=60);response.raise_for_status();pdf=response.content.startswith(b'%PDF')
            path=CACHE/(name+('.pdf' if pdf else '.txt'));path.write_bytes(response.content)
            if pdf:
                doc=pymupdf.open(path);path.with_suffix('.txt').write_text('\n'.join(f'[PAGE {i+1}]\n'+p.get_text() for i,p in enumerate(doc)),encoding='utf-8')
            return {'name':name,'url':url,'status':'CAPTURED','sha256':sha(path),'bytes':path.stat().st_size,'path':path.relative_to(ROOT).as_posix()}
        except Exception as e:return {'name':name,'url':url,'status':'UNAVAILABLE','error':str(e)}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:records=list(pool.map(capture,urls))
    for name,path,url in [('BatteryMFormer_paper',SOURCE/'.cache/n41_literature/BatteryMFormer.pdf','https://arxiv.org/pdf/2605.27044v1'),
       ('DITING_paper',SOURCE/'.cache/n42_literature/DITING_paper.pdf','https://proceedings.mlr.press/v306/miao26d.html'),
       ('PBT_preprint_v6',SOURCE/'.cache/n42_literature/PBT_preprint_v6_paper.pdf','https://doi.org/10.1039/d6ee03446b')]:
        if path.exists():
            dest=CACHE/(name+'.pdf');dest.write_bytes(path.read_bytes());doc=pymupdf.open(dest)
            dest.with_suffix('.txt').write_text('\n'.join(f'[PAGE {i+1}]\n'+p.get_text() for i,p in enumerate(doc)),encoding='utf-8')
            records.append({'name':name,'url':url,'status':'CAPTURED_REUSED','sha256':sha(dest),'path':dest.relative_to(ROOT).as_posix(),
                'scope':'PBT is captured preprint version, not a successful publisher PDF fetch' if name.startswith('PBT') else 'primary paper'})
    (OUT/'PRIMARY_SOURCES.json').write_text(json.dumps({'BMF_official_commit':revision,'sources':records,'downloaded_code_executed':False},indent=2),encoding='utf-8')
    searches=[];skill=Path('C:/Users/23301/.codex/skills/cumcm-step-review/tools/paper_search/scripts/hybrid_scholar.py')
    for query in ('BatteryMFormer','Non-stationary Transformers','DITING battery lifetime'):
        run=subprocess.run([sys.executable,str(skill),'--query',query,'--limit','5','--json'],capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=160)
        try:value=json.loads(run.stdout)
        except Exception:value={'stdout':run.stdout,'stderr':run.stderr,'returncode':run.returncode}
        searches.append({'query':query,'response':value})
    (OUT/'SEARCH_RESULTS.json').write_text(json.dumps(searches,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'commit':revision,'captures':[(r['name'],r['status']) for r in records],'searches':len(searches)}))

if __name__=='__main__':main()
