"""Selected checkpoint computational diagnostics, never checkpoint selection."""
import csv
from n41_common import *


def main():
    torch.set_num_threads(4)
    lock=json.loads(LOCK.read_text())
    with (OUT/'DOMAIN_SEED_RESULTS.csv').open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    receipts=[]
    device=torch.device('cuda')
    for row in rows:
        cell,seed=row['cell'],int(row['seed'])
        if cell not in ('A1','A3','A4','A5','A6','A7','A9'):continue
        task=lock['tasks'][int(row['task_index'])]
        mp=ROOT/row['manifest'];m=json.loads(mp.read_text())
        cp=ROOT/m['checkpoint_path'].replace('\\','/');assert sha(cp)==m['checkpoint_sha256']
        ck=torch.load(cp,map_location='cpu',weights_only=False)
        model,_,_=build(cell,seed,device);model.load_state_dict(ck['state_dict'])
        assert thash(model.state_dict())==m['selected_state_hash']
        sets,_,_,_=get_data(task)
        loader=DataLoader(sets['val'],batch_size=32,shuffle=False,num_workers=0)
        receipt=dict(task=row['task'],cell=cell,seed=seed,
                     intervention_output='unweighted Joint correction, fixed pooled history and coarse prediction',
                     **diagnostics(model,loader,device))
        receipts.append(receipt)
        del model
    jwrite(OUT/'SELECTED_CHECKPOINT_MECHANISM_DIAGNOSTICS.json',receipts)
    cwrite(OUT/'SELECTED_CHECKPOINT_MECHANISM_DIAGNOSTICS.csv',receipts)
    print(json.dumps({'selected_checkpoints_inspected':len(receipts),'prediction_fits':0,'selection_runs':0,'outer_assessments':0}))


if __name__=='__main__':
    main()
