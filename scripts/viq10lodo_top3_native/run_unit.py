import argparse,time
from . import common as c
def main():
    p=argparse.ArgumentParser();p.add_argument('--name',required=True);a=p.parse_args()
    u=next(u for u in c.units() if u['name']==a.name)
    from .train_native import fit
    def progress(unit,row):
        c.write(c.PUBLIC/'progress'/(unit['name']+'.json'),dict(epoch=row['epoch'],update=row['update'],best_epoch=row['best_epoch'],unix=time.time(),target_scored=False))
    print('FORMAL_SOURCE_TRAIN_START',u,flush=True)
    fit(u,on_epoch=progress)
if __name__=='__main__':main()
