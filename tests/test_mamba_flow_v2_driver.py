from scripts.mamba_flow_v2 import common as c,driver


def test_sealed_failed_phase_is_never_retrained(tmp_path,monkeypatch):
    private,public=tmp_path/'private',tmp_path/'public'
    lockpath=tmp_path/'lock.json'
    monkeypatch.setattr(c,'PRIVATE',private);monkeypatch.setattr(c,'PUBLIC',public);monkeypatch.setattr(c,'LOCK',lockpath)
    c.write(lockpath,{'identity':'frozen'})
    units=[{'unit_id':str(i)} for i in range(8)]
    receipts=[{'unit_id':str(i),'status':'FAILED'} for i in range(8)]
    ledger=private/'P2_TRAINING_RECEIPTS.json';c.write(ledger,receipts)
    c.write(public/'P2_SELECTION_COMPLETE.json',{'lock_sha256':c.sha(lockpath),
        'training_receipts_sha256':c.sha(ledger),'readout_units':['immutable']})
    monkeypatch.setattr(driver,'phase_selection_rows',lambda *args:['immutable'])
    def forbidden(*args,**kwargs):raise AssertionError('A sealed terminal phase must not fit again')
    monkeypatch.setattr(driver.train,'fit',forbidden)
    monkeypatch.setattr(driver.train,'UpdateBudget',forbidden)
    assert driver.fit_phase({},units,'P2')==receipts
