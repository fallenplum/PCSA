"""Pin public converters and compare executable syntax with local provenance."""
import ast
import hashlib
import requests
from . import common as c


FILES={domain:'preprocess_'+domain+'.py' for domain in (
    'CALCE','HUST','ISU_ILCC','MATR','MICH','RWTH','SNL','Stanford','Tongji','UL_PUR')}
FILES['time_normalization']='time_normalization_utils.py'


def syntax_sha(text):
    return hashlib.sha256(ast.dump(ast.parse(text),include_attributes=False).encode()).hexdigest()


def run():
    session=requests.Session()
    session.headers['User-Agent']='PCSA-read-only-cycle-coordinate-audit'
    response=session.get('https://api.github.com/repos/Ruifeng-Tan/BatteryLife/commits/main',timeout=25)
    response.raise_for_status()
    commit=response.json()['sha']
    rows=[]
    for domain,filename in FILES.items():
        local=c.BATTERYLIFE/'process_scripts'/filename
        source=local.read_text(encoding='utf-8-sig')
        url=f'https://raw.githubusercontent.com/Ruifeng-Tan/BatteryLife/{commit}/process_scripts/{filename}'
        response=session.get(url,timeout=25)
        response.raise_for_status()
        official=response.text
        private=c.PRIVATE/'official_converters'/filename
        private.parent.mkdir(parents=True,exist_ok=True)
        private.write_bytes(response.content)
        rows.append(dict(domain=domain,file=filename,
            local_byte_sha256=c.sha(local),local_AST_sha256=syntax_sha(source),
            official_byte_sha256=c.sha(private),official_AST_sha256=syntax_sha(official),
            executable_syntax_identical=syntax_sha(source)==syntax_sha(official),
            official_commit=commit,official_source=url,
            product_generation_version_certified_by_current_code_match=False))
    result=dict(status='PASS',upstream_repository='Ruifeng-Tan/BatteryLife',
        upstream_commit=commit,rows=rows,
        local_data_reprocessed=False,upstream_latest_does_not_certify_historical_product_build=True)
    c.write(c.PUBLIC/'CONVERTER_SOURCE_AUTHENTICATION.json',result)
    print('PUBLIC_CONVERTER_SYNTAX',commit,
          sum(r['executable_syntax_identical'] for r in rows),len(rows),flush=True)
    return result


if __name__=='__main__':run()
