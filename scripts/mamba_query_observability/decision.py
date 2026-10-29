"""Fixed post-selection benchmark interpretation, never a training router."""
from . import common as c,gates


def find(pairs,candidate,baseline,window='full',population='all'):
    return next((r for r in pairs if r['candidate']==candidate and r['baseline']==baseline
                 and r['window']==window and r['population']==population),None)


def benchmark_comparison(group_rows,candidate,baseline,splits):
    value=gates.compare(group_rows,candidate,baseline,splits=splits,scope='development_test_benchmark')
    value.update(source_validation_only=False,test_results_used=True,
                 scope='fixed_development_test_benchmark_not_stage_authorization')
    return value


def decide(pairs,bootstrap,*,phase,source,splits,interaction=None,execution_flags=None,scope=None,group_rows=()):
    budget='B' if any(r['candidate']=='QSR_FULL_B' for r in pairs) else 'A'
    full='QSR_FULL_'+budget;projected='QSR_PROJECTED_'+budget;bypass='QSR_BYPASS_'+budget
    pc=benchmark_comparison(group_rows,full,projected,splits)
    bc=benchmark_comparison(group_rows,full,bypass,splits)
    pchecks=gates._checks(pc,splits,magnitude=True)
    bchecks=gates._checks(bc,splits)
    memory_pass=all(pchecks.values()) and all(bchecks.values())
    same_budget=[r['baseline'] for r in pairs if r['candidate']==full and r['window']=='full'
                 and r['population']=='all' and r['baseline'].endswith('_'+budget) and '_CFIX_' not in r['baseline']]
    family=list(dict.fromkeys(same_budget));resources={}
    for baseline in family:
        comp=benchmark_comparison(group_rows,full,baseline,splits)
        checks=gates._checks(comp,splits,magnitude=True,groups=True)
        resources[baseline]={'comparison':comp,'checks':checks,'pass':all(checks.values()),
            'paired':find(pairs,full,baseline),'CI':find(bootstrap,full,baseline)}
    complete={k:v for k,v in resources.items() if v['comparison']['status']=='COMPLETE'}
    strongest=min(complete,key=lambda k:(complete[k]['comparison']['full']['baseline_mae'],k)) if complete else None
    accuracy_pass=bool(strongest and complete[strongest]['pass'] and len(complete)==len(family))
    ridge_direction=True
    if source=='MATR':
        ridge_direction=all(resources.get('Ridge_'+f+'_'+budget,{}).get('comparison',{}).get('status')=='COMPLETE'
                            and all(gates._checks(resources['Ridge_'+f+'_'+budget]['comparison'],splits).values())
                            for f in ('RAW','S'))
    development=bool(memory_pass and accuracy_pass and ridge_direction)
    generic=[]
    for candidate in (projected,bypass):
        for baseline in ('HierMamba_Flow_'+budget,'HierGRU_Flow_'+budget):
            pair=find(pairs,candidate,baseline)
            if pair and pair.get('status')=='COMPLETE' and pair['gain_abs']>0:generic.append(pair)
    finding=('ORTHOGONAL_STATE_INCREMENT_SUPPORTED' if memory_pass else
             'GENERIC_QUERY_HEAD_SIGNAL_ONLY' if any(x['candidate']==bypass for x in generic) else
             'PARALLEL_STATE_OR_HEAD_SIGNAL_ONLY' if generic else 'QUERY_OBSERVABILITY_NOT_SUPPORTED')
    return {'status':'COMPLETE','phase':phase,'source':source,'budget':budget,'finding':finding,
        'orthogonal_increment':{'paired':find(pairs,full,projected),'CI':find(bootstrap,full,projected),
            'comparison':pc,'checks':pchecks,'pass':all(pchecks.values())},
        'explicit_state_increment':{'paired':find(pairs,full,bypass),'CI':find(bootstrap,full,bypass),
            'comparison':bc,'checks':bchecks,'pass':all(bchecks.values())},
        'extra_state_predictive_value_supported':memory_pass,'reference_resources':resources,
        'strongest_matching_reference':strongest,'development_resource_pass':development,
        'strongest_reference_rule':'minimum full risk in preregistered matching comparator family; descriptive benchmark only',
        'generic_query_head_positive_comparisons':generic,
        'external_scope':'EXTERNAL_SUPPORTED' if source=='MATR' and development else 'EXTERNAL_NOT_SUPPORTED' if source=='MATR' else 'ISU_EXPOSED_DEVELOPMENT_ONLY',
        'novelty':'NOVELTY_NOT_YET_ESTABLISHED','Mamba_specific_necessity_established':False,
        'physical_state_identification':False,'whole_2048_state_observed':False,
        'CFIX_is_frozen_intervention_not_retrained_control':True,
        'source_validation_only':False,'test_results_used_for_stage_authorization':False,
        'CI_is_extra_gate':False,'additional_training_authorized':False,
        'execution_flags':execution_flags or {},'scope':scope or {},
        'main_followup_decision':('仅保留受控QSR候选，仍须现代强基线和未暴露验证。' if development else
            '不晋级当前固定C到query C架构假设；保留正负对照，关闭本轮支线，不继续调整basis/谱/seed。')}
