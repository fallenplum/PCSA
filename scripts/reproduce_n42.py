"""Optional full fresh reproduction into a separate output/cache namespace.

The delivered N42 reused exact B0/B1 artifacts; this entrypoint can retrain
those controls as well. It does not overwrite any N33:N42 formal result.
"""
import argparse
import n42_common as c
import run_n40 as engine


def main():
    p=argparse.ArgumentParser();p.add_argument('--cells',nargs='+',choices=list(c.LABELS),default=list(c.LABELS))
    p.add_argument('--task-indices',nargs='+',type=int,default=[0,1,2,3]);args=p.parse_args()
    lock=c.json.loads(c.LOCK.read_text())
    for path,digest in lock['source_code_sha256'].items():assert c.sha(c.ROOT/path)==digest
    assert c.sha(c.FEATURES)==lock['features']['sha256']
    c.torch.set_num_threads(4);assert c.torch.cuda.is_available()
    c.OUT=c.ROOT/'results/n42_reproduction';engine.OUT,engine.LOCK=c.OUT,c.LOCK
    engine.build,engine.decoder_diagnostics=c.build,c.diagnostics
    rows=[]
    for i in args.task_indices:
        assert 0<=i<4
        task=lock['tasks'][i]
        for cell in args.cells:
            c.CURRENT['cell']=cell
            # The original controls get exactly their original 3 physical channels.
            engine.get_data=c.old.get_data if cell in ('B0','B1') else c.get_data
            engine.decoder_diagnostics=c.old.decoder_diagnostics if cell in ('B0','B1') else c.diagnostics
            row=engine.fit(task,cell,2024,c.torch.device('cuda'),'n42_reproduction',lock)
            rows.append(dict(row,task_index=i))
            c.cwrite(c.OUT/'MATRIX.csv',rows)
    c.jwrite(c.OUT/'DONE.json',{'status':'COMPLETE','entries':len(rows),'lock_sha256':c.sha(c.LOCK),
        'original_results_overwritten':False,'scope':'selected task/cell subset from CLI'})


if __name__=='__main__':main()
