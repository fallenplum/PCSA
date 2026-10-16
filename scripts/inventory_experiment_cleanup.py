"""Read-only workspace inventory; never follow Windows reparse points or secrets."""
import json,os,stat,time,subprocess,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT.parent;OUT=ROOT/'report/cleanup'
SKIP={'.git','.ssh','.aws','.codex','.agents'}

def scan(top):
    buckets={};count=0;large=[];links=[];errors=[];stack=[top];dirs_seen=0
    while stack:
        parent=stack.pop();dirs_seen+=1
        try:
            with os.scandir(parent) as it:items=list(it)
        except OSError as e:errors.append(str(e));continue
        for item in items:
            try:
                st=item.stat(follow_symlinks=False)
                if getattr(st,'st_file_attributes',0)&0x400:
                    try:target=os.readlink(item.path)
                    except (OSError,ValueError):target='reparse point; traversal skipped'
                    links.append({'path':item.path,'target':target});continue
                if item.is_dir(follow_symlinks=False):
                    if item.name not in SKIP:stack.append(Path(item.path))
                    continue
                rel=Path(item.path).relative_to(top);bucket=rel.parts[0] if len(rel.parts)>1 else '[files]'
                buckets[bucket]=buckets.get(bucket,0)+st.st_size;count+=1
                if st.st_size>=100*1024**2:large.append({'path':item.path,'bytes':st.st_size})
            except OSError as e:errors.append(str(e))
        if dirs_seen%3000==0:print(json.dumps({'scanning':top.name,'dirs':dirs_seen,'files':count}),flush=True)
    return {'root':str(top),'bytes':sum(buckets.values()),'files':count,'children':dict(sorted(buckets.items(),key=lambda kv:-kv[1])),
        'large_files':sorted(large,key=lambda x:-x['bytes']),'links':links,'errors':errors}

def main():
    OUT.mkdir(parents=True,exist_ok=True);results=[];start=time.time()
    for top in sorted(BASE.iterdir()):
        if not top.is_dir() or top.name in SKIP:continue
        result=scan(top);results.append(result)
        (OUT/'LOCAL_INVENTORY.json').write_text(json.dumps({'base':str(BASE),'results':results,'elapsed':time.time()-start},indent=2),encoding='utf-8')
        print(json.dumps({'directory':top.name,'GiB':round(result['bytes']/1024**3,3),'files':result['files'],'links':len(result['links']),
            'largest_children':dict(list(result['children'].items())[:5])}),flush=True)
    (OUT/'DISK_BEFORE.json').write_text(json.dumps({drive:dict(zip(('total','used','free'),shutil.disk_usage(drive))) for drive in ('C:/','D:/')},indent=2),encoding='utf-8')

if __name__=='__main__':main()
