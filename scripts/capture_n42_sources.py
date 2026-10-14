"""Read primary sources for N42; paper PDFs remain in a local research cache."""
from pathlib import Path
import hashlib,json
from concurrent.futures import ThreadPoolExecutor
import requests
from pypdf import PdfReader

ROOT=Path(__file__).resolve().parents[1]
ITEMS=[
 ('DITING','paper','https://raw.githubusercontent.com/mlresearch/v306/main/assets/miao26d/miao26d.pdf'),
 ('PBT','publisher_paper','https://pubs.rsc.org/en/content/articlepdf/2026/ee/d6ee03446b'),
 ('PBT_preprint_v6','paper','https://arxiv.org/pdf/2512.16334v6'),
 ('PBT','official_code','https://raw.githubusercontent.com/Ruifeng-Tan/PBT/main/models/PBT.py'),
 ('DITING','official_code_page','https://anonymous.4open.science/r/Batt_DITING/'),
]


def capture(item):
 name,kind,url=item
 try:
  response=requests.get(url,timeout=40);response.raise_for_status()
  is_pdf=response.content.startswith(b'%PDF')
  if kind in ('paper','publisher_paper') and not is_pdf:raise RuntimeError('NOT_A_PDF')
  path=ROOT/'.cache/n42_literature'/f"{name}_{kind}.{ 'pdf' if is_pdf else 'txt'}"
  path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(response.content)
  receipt={'name':name,'kind':kind,'url':url,'status':'CAPTURED','http_status':response.status_code,
           'sha256':hashlib.sha256(response.content).hexdigest(),'bytes':len(response.content),
           'cache':path.relative_to(ROOT).as_posix()}
  if is_pdf:
   pages=[p.extract_text() or '' for p in PdfReader(path).pages]
   path.with_suffix('.txt').write_text('\n\n'.join(pages),encoding='utf-8',errors='replace')
   receipt.update(pages=len(pages),keyword_pages={k:[i+1 for i,t in enumerate(pages) if k.lower() in t.lower()]
                for k in ['selective','transport','tri-coupled','mixture','condition','Ablation']})
  return receipt
 except Exception as error:return {'name':name,'kind':kind,'url':url,'status':'UNAVAILABLE','error':str(error)}


def main():
 with ThreadPoolExecutor(max_workers=3) as pool:records=list(pool.map(capture,ITEMS))
 old=json.loads((ROOT/'report/n41/PRIMARY_SOURCES.json').read_text())
 bmf=[s for s in old['sources'] if s['name']=='BatteryMFormer']
 for s in bmf:
  path=ROOT/s['local_cache'];assert hashlib.sha256(path.read_bytes()).hexdigest()==s['sha256']
  records.append(dict(s,reused_from='N41 primary source cache'))
 path=ROOT/'report/n42/PRIMARY_SOURCES.json';path.parent.mkdir(parents=True,exist_ok=True)
 path.write_text(json.dumps({'verified_on':'2026-10-14','sources':records,
  'publication_record':'PBT DOI10.1039/d6ee03446b; compare publisher version with v6, do not mix performance numbers',
  'no_source_code_executed_or_copied_into_CRDF':True},indent=2)+'\n',encoding='utf-8')
 print(json.dumps(records))


if __name__=='__main__':main()
