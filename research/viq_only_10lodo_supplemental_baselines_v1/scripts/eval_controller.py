import os,sys,time,subprocess,importlib
def main(pkg,private):
 os.environ['PCSA_PRIVATE_ROOT']=private
 c=importlib.import_module(pkg+'.common')
 units=c.units(); active={}; failed=set(); events=[]
 while True:
  for n,v in list(active.items()):
   code=v['p'].poll()
   if code is not None:
    v['h'].close(); active.pop(n)
    events.append({'event':'FINISH','name':n,'gpu':v['gpu'],'returncode':code,'unix':time.time()})
    if code: failed.add(n)
  pending=[u for u in units if not (c.PUBLIC/'evaluation_receipts'/(u['name']+'.json')).exists() and u['name'] not in active and u['name'] not in failed]
  if not pending and not active: break
  out=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
  devices=[dict(zip(('index','free','util'),map(int,x.split(',')))) for x in out.strip().splitlines()]
  for d in sorted(devices,key=lambda x:(x['util'],-x['free'])):
   if d['index'] in (3,7) or d['free']<4000 or len(active)>=10: continue
   if sum(v['gpu']==d['index'] for v in active.values())>=2: continue
   if not pending: break
   u=pending.pop(0); log=c.PRIVATE/'logs'/(u['name']+'_evaluate.log'); log.parent.mkdir(parents=True,exist_ok=True); h=log.open('a')
   env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(d['index']),PCSA_PRIVATE_ROOT=private,PYTHONUNBUFFERED='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1')
   p=subprocess.Popen([sys.executable,'-m',pkg+'.run_unit','--name',u['name'],'--phase','evaluate'],cwd=c.ROOT,env=env,stdout=h,stderr=subprocess.STDOUT)
   active[u['name']]={'p':p,'h':h,'gpu':d['index']}; events.append({'event':'START','name':u['name'],'gpu':d['index'],'pid':p.pid,'unix':time.time()})
  c.write(c.PRIVATE/'EVALUATION_CONTROLLER_STATE.json',{'status':'RUNNING_EVALUATION','active':[{'name':n,'pid':v['p'].pid,'gpu':v['gpu']} for n,v in active.items()],'complete':len(units)-len(pending)-len(active)-len(failed),'pending':len(pending),'failed':sorted(failed),'unix':time.time()})
  c.write(c.PRIVATE/'EVALUATION_WORKER_EVENTS.json',events)
  time.sleep(10)
 if failed: raise RuntimeError('FAILED_EVALUATIONS:'+','.join(sorted(failed)))
 c.write(c.PRIVATE/'EVALUATION_CONTROLLER_STATE.json',{'status':'EVALUATION_COMPLETE','complete':len(units),'unix':time.time()})
 print('EVALUATION_COMPLETE_ALL',pkg,len(units),flush=True)
if __name__=='__main__': main(sys.argv[1],sys.argv[2])
