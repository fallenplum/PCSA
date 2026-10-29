from scripts.mamba_flow_v2 import readout as r


def test_budget_B_four_way_head_interaction_is_paired():
    arms=('HierMamba_Direct_B','HierMamba_Flow_B','HierGRU_Direct_B','HierGRU_Flow_B')
    values=dict(zip(arms,(.020,.018,.021,.016)))
    rows=[]
    for model,risk in values.items():
        for split in ('G1','G2'):
            for seed in (42,3407):
                for population in ('all','B_joint'):
                    for window in ('full','near','mid','far'):
                        for group in ('a','b'):
                            rows.append(dict(split=split,model=model,seed=seed,population=population,window=window,
                                subset='all',battery_id=split+group,source_dataset='ISU_ILCC',split_group_id=group,
                                points=10,in_population=True,mae=risk))
    contract=r.contract_for('ISU_ILCC',('G1','G2'),arms,())
    output,groups=r.head_interaction(rows,contract)
    assert len(output)==8 and len(groups)==32
    assert all(abs(x['interaction']+.003)<1e-14 for x in output)
    assert all(x['budget']=='B' and x['paired_batteries']==4 and x['points']==40 for x in output)


def test_contract_retains_both_strong_baselines_and_internal_control():
    arms=('Mamba_SSMCarry_A','Mamba_SSMBypass_A','HierMamba_Flow_A')
    value=r.contract_for('MATR',('MG1','MG2'),arms,('Ridge_S_A','Ridge_RAW_A'))
    assert ('Mamba_SSMCarry_A','Mamba_SSMBypass_A') in value['contrasts']
    assert ('Mamba_SSMCarry_A','Ridge_S_A') in value['contrasts']
    assert ('Mamba_SSMCarry_A','Ridge_RAW_A') in value['contrasts']
    assert ('Mamba_SSMCarry_A','HierMamba_Flow_A') in value['contrasts']
