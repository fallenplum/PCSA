"""Use the exact locked N44 fit implementation for the separate C3 confirmation."""
import n44_common as c
import run_n44 as engine

OUT=c.ROOT/'results/n44_c3_confirmation'
LOCK=c.ROOT/'configs/N44_C3_CONFIRMATION_LOCK.json'

def main():
    c.torch.set_num_threads(4)
    lock=c.json.loads(LOCK.read_text())
    assert c.sha(c.LOCK)==lock['parent_screen_lock_sha256']
    assert c.sha(c.OUT/'SCREEN_DECISION.json')==lock['parent_screen_decision_sha256']
    assert c.sha(c.ROOT/'report/n44/C3_CONFIRMATION_PROTOCOL.md')==lock['confirmation_protocol_sha256']
    for p,h in lock['source_code_sha256'].items():assert c.sha(c.ROOT/p)==h,('CODE_CHANGED',p)
    assert c.torch.cuda.is_available()
    engine.OUT,engine.LOCK=OUT,LOCK
    reuse={(r['task'],r['cell'],r['seed']):r for r in lock['reuse']};rows=[]
    for index,task in enumerate(lock['tasks']):
        for seed in lock['seeds']:
            for cell in lock['cells']:
                key=(c.taskname(task),cell,seed)
                if key in reuse:
                    r=reuse[key];path=c.ROOT/r['manifest'];assert c.sha(path)==r['sha256']
                    m=c.json.loads(path.read_text());assert m['status']=='COMPLETE'
                    for file,h in m['artifact_sha256'].items():assert c.sha(path.parent/file)==h
                    row=dict(m['summary_row'],cell=cell,result_reused=True,manifest=r['manifest'])
                else:
                    row=dict(engine.fit(task,cell,seed,'confirmation',lock),result_reused=False,
                        manifest=(OUT/'confirmation'/cell/c.taskname(task)/f'seed{seed}/manifest.json').relative_to(c.ROOT).as_posix())
                row.update(task_index=index,cell_label=lock['cells'][cell]);rows.append(row)
                c.cwrite(OUT/'MATRIX.csv',rows)
                c.jwrite(OUT/'STATUS.json',{'status':'RUNNING','entries':len(rows),'planned':90,'latest':key})
    c.jwrite(OUT/'STATUS.json',{'status':'COMPLETE','entries':len(rows),'lock_sha256':c.sha(LOCK)})

if __name__=='__main__':main()
