import argparse,os,platform,time
import torch
from . import common as c
def main():
 p=argparse.ArgumentParser(); p.add_argument('--name',required=True); p.add_argument('--phase',choices=('source','evaluate'),default='source'); a=p.parse_args()
 unit=next(u for u in c.units() if u['name']==a.name)
 if a.phase=='source':
  from .train import fit
  fit(unit)
 else:
  from .evaluate import eval_one
  eval_one(unit)
if __name__=='__main__': main()
