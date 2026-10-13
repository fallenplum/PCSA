"""Source-train-only statistics, domain-held-out conditional probes, forensics."""
from n35_common import *
import warnings,os
os.environ.setdefault('OMP_NUM_THREADS','4')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.compose import TransformedTargetRegressor
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits
FIG=ROOT/'report/figures/n35'

def savefig(name):
    FIG.mkdir(parents=True,exist_ok=True);plt.tight_layout();plt.savefig(FIG/f'{name}.png',dpi=160,bbox_inches='tight');plt.savefig(FIG/f'{name}.svg',bbox_inches='tight');plt.close()
def feature(data,ids,mode):
    soh=(data['soh_input'][ids].astype(np.float32)*.2+.8)
    if mode=='SOH_ONLY':return soh
    x=data['cycle_curve_data'][ids,:,:3].astype(np.float32)
    if mode=='PER_BATTERY_CYCLE_SHUFFLE':
        for i,idx in enumerate(ids):x[i]=x[i,permutation(str(data['file_name'][idx]),100,'probe')]
    elif mode=='WRONG_BATTERY':
        for d in sorted(set(data['canonical_dataset_id'][ids].astype(str))):
            loc=np.flatnonzero(data['canonical_dataset_id'][ids].astype(str)==d)
            if len(loc)>1:x[loc]=x[np.roll(loc,1)]
            else:x[loc]=0
    p=x.reshape(len(ids),100,3,15,20)
    mean=p.mean(-1);std=p.std(-1);ran=np.ptp(p,axis=-1);delta=mean[:,-10:].mean(1)-mean[:,:5].mean(1)
    t=np.linspace(-1,1,100,dtype=np.float32);slope=(mean*t[None,:,None,None]).mean(1)/(t*t).mean()
    raw=np.concatenate([mean.mean(1).reshape(len(ids),-1),std.mean(1).reshape(len(ids),-1),ran.mean(1).reshape(len(ids),-1),delta.reshape(len(ids),-1),slope.reshape(len(ids),-1)],1)
    return raw if mode=='VIQ_ONLY' else np.concatenate([soh,raw],1)
def probe(x,y,xt,kind):
    if kind=='ridge':mod=make_pipeline(StandardScaler(),Ridge(alpha=1.))
    elif kind=='tree':mod=HistGradientBoostingRegressor(max_iter=25,max_leaf_nodes=7,learning_rate=.05,random_state=2024)
    else:mod=TransformedTargetRegressor(regressor=make_pipeline(StandardScaler(),MLPRegressor(hidden_layer_sizes=(16,),max_iter=40,random_state=2024)),transformer=StandardScaler())
    with threadpool_limits(limits=4),warnings.catch_warnings():
        warnings.simplefilter('ignore');return mod.fit(x,y).predict(xt)
def scores(y,p):
    den=np.sum((y-y.mean())**2)
    return {'n':len(y),'r2':float(1-np.sum((y-p)**2)/den) if den>1e-12 else float('nan'),'mae':float(np.mean(abs(y-p))),'spearman':float(spearmanr(y,p).statistic) if len(y)>2 and np.std(y)>0 and np.std(p)>0 else float('nan')}

def run(lock):
    marker=OUT/'P0/COMPLETE.json'
    if marker.exists():
        if json.loads(marker.read_text())['lock_sha256']!=sha(LOCKPATH):raise RuntimeError('P0 stale lock')
        return
    statrows=[];probes=[];splitrows=[];trace=[];matrices=[];precision=[]
    for task in lock['tasks']:
        data,tr,va,inner,path,audit=load_task(task);splitrows.append({'task':taskname(task),**audit})
        domains=data['canonical_dataset_id'].astype(str)
        precision.append({'task':taskname(task),'stored_curve_dtype':str(data['cycle_curve_data'].dtype),'axis_channel':'normalized_coordinate, not independently verified SOC','source_train_batteries':len(tr),'source_validation_batteries':len(va),'inner_batteries':len(inner),'outer_batteries':0})
        raw=data['cycle_curve_data'][tr,:,:3].astype(np.float32)
        for size in (10,20,60):
            patches=raw.reshape(len(tr),100,3,300//size,size);means=patches.mean(-1)
            delta=means[:,-10:].mean(1)-means[:,:5].mean(1)
            for d in sorted(set(domains[tr])):
                ix=domains[tr]==d
                for c in range(3):
                    for p in range(300//size):
                        vals=patches[ix,:,c,p,:];dd=np.diff(vals,axis=1)
                        noise=np.abs(np.diff(means[ix,:,c,p],axis=1)).mean()
                        statrows.append({'task':taskname(task),'dataset':d,'channel':['V','I','Q'][c],'patch_size':size,'patch_index':p,'battery_count':int(ix.sum()),'early_delta_abs':float(abs(delta[ix,c,p]).mean()),'snr_proxy':float(abs(delta[ix,c,p]).mean()/(noise+1e-8)),'zero_float32_difference_fraction':float((dd==0).mean()),'flat_fraction':float((np.ptp(vals,axis=-1)==0).mean()),'finite_fraction':float(np.isfinite(vals).mean()),'unit':'canonical-space proxy; no SOC/physical mechanism interpretation'})
            if size==20 and len(matrices)<4:matrices.append((taskname(task),means.mean(0)))
        # Domain-grouped 3-fold probe holdout inside source-train only. Neither
        # checkpoint-validation nor named inner/outer labels fit this probe.
        ds=sorted(set(domains[tr]),key=lambda d:hashlib.sha256(('2024|'+d).encode()).hexdigest());groups=np.array_split(ds,3)
        for fold,group in enumerate(groups):
            te=tr[np.isin(domains[tr],group)];fit=tr[~np.isin(domains[tr],group)]
            for mode in ('SOH_ONLY','VIQ_ONLY','SOH_PLUS_VIQ','PER_BATTERY_CYCLE_SHUFFLE','WRONG_BATTERY'):
                xf,xt=feature(data,fit,mode),feature(data,te,mode)
                for tau in (50,100,200,400):
                    pos=100+tau;gf=data['trajectory_mask'][fit,pos].astype(bool);gt=data['trajectory_mask'][te,pos].astype(bool)
                    if gf.sum()<6 or gt.sum()<3:continue
                    yf=(data['soh_trajectory'][fit,pos]-data['soh_input'][fit,99])*.2;yt=(data['soh_trajectory'][te,pos]-data['soh_input'][te,99])*.2
                    for kind in ('ridge','tree','mlp'):
                        pred=probe(xf[gf],yf[gf],xt[gt],kind)
                        probes.append({'task':taskname(task),'probe_fold':fold,'scope':'source-train grouped domain holdout','feature':mode,'probe':kind,'tau':tau,**scores(yt[gt],pred)})
        del raw;print(json.dumps({'P0_task_done':taskname(task),'probe_rows':len(probes)}),flush=True)
        cwrite(OUT/'P0/LOCAL_SIGNAL_STATS.csv',statrows);cwrite(OUT/'P0/CONDITIONAL_PROBES.csv',probes)
    jwrite(OUT/'P0/SPLIT_AUDIT.json',splitrows);cwrite(OUT/'P0/PRECISION_AND_AXIS_SEMANTICS.csv',precision)
    model,_,_=build('B0_EXACT_SADT',2024,torch.device('cpu'))
    hooks=[]
    for name,mod in model.base.cycle_encoder.named_modules():
        if name and not list(mod.children()):hooks.append(mod.register_forward_hook(lambda module,inp,out,n=name:trace.append({'operator':n,'input_shape':list(inp[0].shape),'output_shape':list(out.shape)})))
    with torch.no_grad():model(torch.randn(2,100,4,300),torch.randn(2,100,3),torch.ones(2,100,dtype=torch.bool),torch.zeros(2))
    for h in hooks:h.remove()
    jwrite(OUT/'P0/SADT_SHAPE_TRACE.json',trace)
    # Archived prior N34 results are text-transport-decoded exactly, not refit.
    source=ROOT.parent/'_n34_info_worktree'
    restored=[]
    for p in subprocess_paths():
        a=ROOT/p;b=source/p
        restored.append({'path':p,'restored_sha256':sha(a),'prior_local_sha256':sha(b) if b.exists() else None,'bytes_equal_prior_local':b.exists() and a.read_bytes()==b.read_bytes()})
    jwrite(OUT/'P0/N34_TEXT_TRANSPORT_REPAIR.json',restored)
    auditdir=ROOT/'audit';auditdir.mkdir(exist_ok=True)
    required=['configs/N0_TASK_CONTRACT.json','configs/N31_0_ARCHITECTURE_ATTRIBUTION_LOCK.json','configs/N34_INFO_DYNAMICS_REPAIR_LOCK.json','reports/N30_OUTER_ANCHOR_CONFIRMATION_REPORT.md','reports/N31_0_ARCHITECTURE_ATTRIBUTION_REPORT.md','report/N32_P0_OBSERVABILITY_REPORT.md','report/N33_INPUT_REPRESENTATION_MAIN_REPORT.md','report/N34_P0_INFORMATION_DIAGNOSTIC_REPORT.md','report/N34_REPAIRED_DECISION.md','report/N34_REPAIRED_PROTOCOL_AUDIT.md','src/models/n1_history_query/model.py','src/models/n33_input_representation/model.py','src/models/n34_info_dynamics/model.py','scripts/run_n1a_input_attribution.py','scripts/run_n14_source_holdout_coordinates.py','scripts/run_n31_0_architecture_attribution.py','scripts/run_n33_input_representation.py','scripts/run_n34_repaired_protocol.py']
    evidence=[]
    for p in required:
        if not (ROOT/p).exists():raise RuntimeError(f'missing evidence {p}')
        content=(ROOT/p).read_text(encoding='utf-8-sig');evidence.append({'path':p,'sha256':sha(ROOT/p),'chars':len(content)})
    jwrite(OUT/'P0/EVIDENCE_FILE_HASHES.json',evidence)
    prior=[];official=ROOT.parent/'third_party/BatteryMFormer/models/BatteryMFormer.py';paths=[official]
    for folder in ['raw_shape_adapted_batterymformer','hierarchical_multiscale_batterymformer','encoder_pretrained_hyper_batterymformer','pdet_batterymformer']:paths.extend((ROOT.parent/'src/models'/folder).glob('*.py'))
    for p in paths:
        if not p.exists():continue
        content=p.read_text(encoding='utf-8-sig');prior.append({'file':str(p),'sha256':sha(p),'source_lines':len(content.splitlines()),'has_checkpoint_path':any(t in content for t in ['torch.load','load_state_dict']),'has_conditioning_code':any(t in content.lower() for t in ['metadata','aging_condition','condition_embed']),'official_soc_view_temporal_mlp':p==official,'reuse_status':'ADAPTED_NOT_FAITHFUL_REPRODUCTION','reason':'only encoder idea reused; no metadata/checkpoint/memory/new decoder allowed','complexity_boundary':'official SOC view temporal MLP K-axis; full-model complexity not used for N35 claim'})
    cwrite(OUT/'P0/BATTERYMFORMER_IMPLEMENTATION_MATRIX.csv',prior)
    (auditdir/'N35_PARENT_AND_EVIDENCE_AUDIT.md').write_text('# N35 父提交与证据审计\n\n实际远端父提交：`'+lock['parent_actual_remote_head']+'`。SSH/代理失败后通过禁用代理的 HTTPS fetch 获得。\n\nN34 父分支部分文本被 Base64 文本传输，本分支只恢复原始字节，不修改数值；逐文件对比在 P0/N34_TEXT_TRANSPORT_REPAIR.json。N34 v3 与旧 P2 不纳入本轮。\n\n历史 N30：ABS 3.529104%、SADT 2.763750%，仅历史背景。N34 修复版未证明 ODE 必要性；本轮只改 encoder。N0 原始合同曾禁止 anchor，后续 N30/N31 明确锁定 anchor，N35 服从后者，不能把 N0 的历史限制默认为当前限制。\n\n所有必读文件 hash 见 P0/EVIDENCE_FILE_HASHES.json。BatteryMFormer 论文：PAPER_ARTIFACT_NOT_LOCAL；没有声称阅读全文。额外四任务在任何 probe/训练前锁定，仍为 development。\n',encoding='utf-8')
    (auditdir/'N35_INPUT_ENCODER_FORENSIC.md').write_text('# N35 编码器逐算子审计\n\nSADT shape trace：P0/SADT_SHAPE_TRACE.json。300→75→19→8；pool8/展平线性层仍保留粗位置，不是完全位置无关。\n\nN33 depthwise kernel1 无跨圈混合；N35 kernel5/dilation1,2,4 感受野29圈，合成响应见 RECEPTIVE_FIELD_TEST.json。L8 用位置参数均值且读出逐 patch 非线性后取均值，消除隐式展平位置路径。\n\nN34 F0 保留 SOH/normalized-coordinate，CF归零；F4 改写SOH prefix；F5替换主干为descriptor MLP；F3为全电池同一固定重排。不能把上述数字当严格特征因果证明。\n\n本轮26主cell+5必要补充control在训练前锁定。F2/F8/部分替换结构缺少完全同构容量和输入控制，即使分数低也禁止晋级。F9 遇到同域同分割单例，标 BLOCKED_SINGLETON_DONOR，不借用别的分割 donor。\n\nBatteryMFormer官方代码位于 ../third_party/BatteryMFormer/models/BatteryMFormer.py：SOCPatchEncoder 把[B,K,C,L]转[B*P,D,K]，真实Linear(K,ff)跨圈聚合，产生[B,P,D]；完整模型还包含aging_condition_embed、memory和decoder。RawShape/HMS/pretrained/PDET衍生实现改变head或引入checkpoint/metadata，因此本轮ADAPTED_NOT_FAITHFUL_REPRODUCTION，只借鉴合法patch跨圈思想。\n',encoding='utf-8')
    (auditdir/'N35_PHYSICAL_COORDINATE_SEMANTICS.md').write_text('# 物理坐标边界\n\ncanonical float16，四通道 V/I/Q/normalized coordinate。没有可信 timestamp、电流积分、初始 SOC/容量与 phase 元数据合同；300位置不是验证SOC。float32 cast不恢复量化前信息。A组 BLOCKED_UNVERIFIED_PHYSICAL_COORDINATE，P3物理轴比较 UNTESTABLE_IN_CANONICAL。\n',encoding='utf-8')
    for c in range(3):
        for mode in ['raw','delta']:
            fig,axes=plt.subplots(1,len(matrices),figsize=(13,3),sharey=True)
            for ax,(name,z) in zip(axes,matrices):
                values=z[:,c]-z[:5,c].mean(0) if mode=='delta' else z[:,c];im=ax.imshow(values.T,aspect='auto',origin='lower');ax.set_xlabel('Observed cycle');ax.set_title(name.replace('outer_','').replace('__inner_',' → '),fontsize=9);fig.colorbar(im,ax=ax,fraction=.045)
            axes[0].set_ylabel('Normalized-coordinate patch');savefig('p0_'+mode+'_'+['V','I','Q'][c])
    frame=[r for r in probes if r['probe']=='ridge'];fig,ax=plt.subplots(figsize=(7,4))
    for mode in ['SOH_ONLY','VIQ_ONLY','SOH_PLUS_VIQ']:
        ax.plot([50,100,200,400],[np.nanmean([r['r2'] for r in frame if r['feature']==mode and r['tau']==t]) for t in [50,100,200,400]],marker='o',label=mode)
    ax.set_xlabel('Future cycle gap');ax.set_ylabel('Source-only grouped holdout R²');ax.legend();savefig('p0_conditional_probe')
    jwrite(marker,{'status':'PASS_WITH_PHYSICAL_AXIS_BLOCKED','lock_sha256':sha(LOCKPATH),'probes':len(probes),'source_only':True,'paper':'PAPER_ARTIFACT_NOT_LOCAL'})

def subprocess_paths():
    import subprocess
    paths=subprocess.check_output(['git','diff','--name-only','0bfd5325','1b916227'],cwd=ROOT,text=True).splitlines()
    return [p for p in paths if (ROOT/p).exists()]
if __name__=='__main__':run(json.loads(LOCKPATH.read_text()))
