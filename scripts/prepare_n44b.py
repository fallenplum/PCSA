"""Seal native-module experiment before any forecasting training."""
import time,subprocess
import n44b_common as c

def main():
    assert not c.LOCK.exists()
    check=c.json.loads((c.OUT/'INTERFACE_CHECK.json').read_text());assert check['status']=='PASS'
    parent=c.json.loads((c.ROOT/'configs/N41_MECHANISM_LOCK.json').read_text())
    sources=dict(parent['source_code_sha256'])
    for path in ['src/models/n44_bmf_core.py','scripts/n44b_common.py','scripts/run_n44b.py','scripts/prepare_n44b.py',
      'scripts/check_n44b_interfaces.py','baselines/BatteryMFormer/models/BatteryMFormer.py',
      'baselines/BatteryMFormer/layers/SelfAttention_Family.py','baselines/BatteryMFormer/layers/Transformer_EncDec.py']:
        sources[path]=c.sha(c.ROOT/path)
    lock={'experiment':'N44 BatteryMFormer native core mechanism audit','parent_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=c.ROOT,text=True).strip(),
      'created_unix':time.time(),'tasks':parent['tasks'],'source_contracts':parent['source_contracts'],'seeds':[42,2024,3407],
      'source_code_sha256':sources,'protocol_sha256':c.sha(c.ROOT/'report/n44_bmf_core/PROTOCOL.md'),
      'cells':c.LABELS,'native_config':vars(c.native_config()),
      'training':{'optimizer':'AdamW','lr':1.5e-4,'weight_decay':0.,'batch_size':32,'max_epochs':300,'patience':30,'min_epochs':40,
        'clip':1.,'prediction_loss':'global valid-point masked MSE on full5000 outputs; future indices100:',
        'auxiliary_weights':{'reconstruction':100.,'alignment':10.,'life':0.},'selection':'source-validation dataset macro real-SOH MAPE',
        'source_only':True,'condition':'constant zero1024 as existing formal corpus adapter','anchor':'SOH100'},
      'gate':{'candidate':'C0','comparators':['M0','C1','C2','S0','S1','Ridge_P1'],
        'mean_gain_pp':.03,'screen_positive_domains':3,'confirmation_positive_domains':4,
        'confirmation_positive_seed_macros':2,'max_domain_harm_pp':.2,'all_comparisons_required':True},
      'storage':'selected states inRAM only; no checkpoints or optimizer states saved'}
    c.jwrite(c.LOCK,lock);print(c.json.dumps({'lock_sha256':c.sha(c.LOCK),'diagnostic_fits':40,'innovation_fits_if_authorized':12}))

if __name__=='__main__':main()
