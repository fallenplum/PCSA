import argparse
from . import common as c
def main():
    p=argparse.ArgumentParser();p.add_argument('--name',required=True);a=p.parse_args()
    u=next(u for u in c.units() if u['name']==a.name)
    print('FORMAL_SOURCE_TRAIN_START',u,flush=True)
    from .train import fit
    fit(u)
if __name__=='__main__':main()
