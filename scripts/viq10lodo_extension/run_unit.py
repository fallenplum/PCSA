"""One new baseline source fit or globally gated target evaluation."""
import argparse,os,platform,time
import torch
from . import common as c

def run(unit,phase):
    began=time.time();torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    env=dict(platform=platform.platform(),python=platform.python_version(),torch=str(torch.__version__),cuda=torch.version.cuda,device=torch.cuda.get_device_name(0),visible_device=os.environ.get('CUDA_VISIBLE_DEVICES'),cpu_threads=2,phase=phase)
    name=unit['name'];c.write(c.PRIVATE/'runtime_actual'/(name+'_'+phase+'.json'),dict(status='RUNNING',unit=unit,environment=env,start_unix=began,pid=os.getpid()))
    try:
        if phase=='source':
            from .train_native import fit
            result=fit(unit)
        else:
            from .evaluate import eval_one
            result=eval_one(unit)
        c.write(c.PUBLIC/'runtime_actual'/(name+'_'+phase+'.json'),dict(status='COMPLETE',unit=unit,environment=env,wall_seconds=time.time()-began))
        c.write(c.PRIVATE/'runtime_actual'/(name+'_'+phase+'.json'),dict(status='COMPLETE',unit=unit,environment=env,start_unix=began,end_unix=time.time(),pid=os.getpid()))
        return result
    except BaseException as error:
        c.write(c.PUBLIC/'failures'/(name+'_'+phase+'.json'),dict(status='FAILED_RETAINED',unit=unit,phase=phase,exception_type=type(error).__name__,new_initialization=False))
        raise
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--name',required=True);p.add_argument('--phase',choices=('source','evaluate'),required=True);a=p.parse_args()
    run(next(u for u in c.units() if u['name']==a.name),a.phase)
