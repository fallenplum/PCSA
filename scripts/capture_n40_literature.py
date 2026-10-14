"""Optional discovery record; primary pages decide publication metadata."""
from pathlib import Path
import subprocess,json,sys,argparse
ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--skill-script',default='C:/Users/23301/.codex/skills/cumcm-step-review/tools/paper_search/scripts/hybrid_scholar.py')
    args=p.parse_args()
    result=subprocess.run([sys.executable,args.skill_script,'--query','Moirai Time-MoE mixture experts','--limit','5','--json'],capture_output=True,text=True,encoding='utf-8')
    assert result.returncode==0,result.stderr
    discovery=json.loads(result.stdout)
    out=ROOT/'report/n40/literature_discovery.json'
    out.write_text(json.dumps(discovery,ensure_ascii=False,indent=2),encoding='utf-8')
    primary={'checked_on':'2026-10-14','sources_are_discovery_not_performance_evidence':True,
        'sources':[{'title':'Moirai-MoE: Empowering Time Series Foundation Models with Sparse Mixture of Experts',
            'formal_year':2025,'venue':'ICML; PMLR267:38940-38962',
            'publication':'https://proceedings.mlr.press/v267/liu25an.html',
            'technical_content':'https://arxiv.org/html/2410.10469v1',
            'borrowed':'history-dependent expert allocation without manual dataset grouping',
            'not_borrowed':['large pretraining','token clustering','load balancing loss']},
           {'title':'Time-MoE: Billion-Scale Time Series Foundation Models with Mixture of Experts',
            'formal_year':2025,'venue':'ICLR2025',
            'publication':'https://openreview.net/forum?id=e1wDDFmlVu',
            'technical_content':'https://arxiv.org/html/2409.16040v2',
            'official_code':'https://github.com/Time-MoE/Time-MoE/blob/main/time_moe/models/modeling_time_moe.py',
            'borrowed':'always-active shared path and input-conditioned expert contributions',
            'not_borrowed':['sparse top-k inference','new foundation model','multi-resolution loss']}],
        'metadata_note':'Search engines return2024 arXiv records; formal2025 venue verified separately. The2026 preprints in discovery are not claimed as accepted top-conference papers.'}
    (ROOT/'report/n40/PRIMARY_SOURCE_NOTES.json').write_text(json.dumps(primary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'discovery_sources':discovery.get('stats'),'primary_papers':2}))


if __name__=='__main__':main()
