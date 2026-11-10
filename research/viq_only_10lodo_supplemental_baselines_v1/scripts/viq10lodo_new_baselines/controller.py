import os,subprocess,sys,time,psutil,shutil
from . import common as c
def gpus():
 out=subprocess.check_output(["nvidia-smi","--query-gpu=index,memory.free,utilization.gpu","--format=csv,noheader,nounits"],text=True)
 return [dict(zip(("index","free","util"),map(int,x.split(",")))) for x in out.strip().splitlines()]
def main():
 active={};failed=set();events=[]
 while True:
  for n,v in list(active.items()):
   if v["p"].poll() is not None:
    code=v["p"].returncode;v["h"].close();active.pop(n)
    events.append({"event":"FINISH","name":n,"gpu":v["gpu"],"returncode":code,"unix":time.time()})
    if code: failed.add(n)
  pending=[u for u in c.units() if not (c.PUBLIC/"fits"/(u["name"]+".json")).exists() and u["name"] not in active and u["name"] not in failed]
  if not pending and not active: break
  for d in sorted(gpus(),key=lambda x:(x["util"],-x["free"])):
   if d["index"] in (3,7) or d["free"]<5000 or len(active)>=10: continue
   if sum(v["gpu"]==d["index"] for v in active.values())>=2: continue
   u=pending.pop(0) if pending else None
   if u is None: break
   log=c.PRIVATE/"logs"/(u["name"]+".log");log.parent.mkdir(parents=True,exist_ok=True);h=log.open("a")
   env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(d["index"]),PCSA_PRIVATE_ROOT=str(c.PRIVATE),PYTHONUNBUFFERED="1",OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2")
   p=subprocess.Popen([sys.executable,"-m","scripts.viq10lodo_new_baselines.run_unit","--name",u["name"],"--phase","source"],cwd=c.ROOT,env=env,stdout=h,stderr=subprocess.STDOUT)
   active[u["name"]]={"p":p,"h":h,"gpu":d["index"]};events.append({"event":"START","name":u["name"],"gpu":d["index"],"pid":p.pid,"unix":time.time()})
  c.write(c.PRIVATE/"CONTROLLER_STATE.json",{"status":"RUNNING_SOURCE","active":[{"name":n,"pid":v["p"].pid,"gpu":v["gpu"]} for n,v in active.items()],"complete":len(list((c.PUBLIC/"fits").glob("*.json"))),"pending":len(pending),"failed":sorted(failed),"unix":time.time()})
  c.write(c.PRIVATE/"WORKER_EVENTS.json",events)
  time.sleep(15)
 if failed: raise RuntimeError("FAILED_UNITS:"+",".join(sorted(failed)))
 fits={}
 for u in c.units():
  p=c.PUBLIC/"fits"/(u["name"]+".json");r=c.read(p);assert r["status"]=="COMPLETE";fits[u["name"]]=c.sha(p)
 c.write(c.PUBLIC/"SOURCE_SELECTIONS_SEALED.json",{"status":"ALL_NEW_SOURCE_SELECTIONS_SEALED","fit_receipt_sha256":fits,"lock_sha256":c.sha(c.REPORT/"EXPERIMENT_LOCK.json"),"target_scored":False,"unix":time.time()})
 c.write(c.PRIVATE/"CONTROLLER_STATE.json",{"status":"SOURCE_SEALED","complete":len(fits),"unix":time.time()})
if __name__=="__main__": main()

