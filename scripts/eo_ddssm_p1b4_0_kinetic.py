"""Source-fit kinetic feasibility summary for P1-B4-0. Target role is never loaded."""
from __future__ import annotations
import csv, json
from pathlib import Path
import numpy as np
from scripts.voltage_state_mamba import source_data

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'research'/'eo_ddssm_p1b4_0'
FOLDS=('ISU_ILCC','MATR'); SPLIT_SEED=20261129; CUT_PCT=70.0

def split_indices(pack,fold):
 d=np.asarray(pack['domains'],str); rng=np.random.default_rng(np.random.SeedSequence([SPLIT_SEED,0 if fold=='ISU_ILCC' else 1])); fit=[];sel=[];ev=[]
 for dom in sorted(set(d)):
  ix=np.where(d==dom)[0]; p=rng.permutation(ix); n=len(ix); ne=max(1,int(round(.2*n))) if n>=3 else 0; ns=max(1,int(round(.15*n))) if n>=3 else (1 if n>=2 else 0)
  if ne+ns>=n: ns=max(0,n-ne-1)
  fit+=sorted(p[:n-ne-ns].tolist()); sel+=sorted(p[n-ne-ns:n-ne].tolist()); ev+=sorted(p[n-ne:].tolist()) if ne else []
 return np.array(sorted(fit)),np.array(sorted(sel)),np.array(sorted(ev))

def slope(x,y):
 return float(np.polyfit(x,y,1)[0]) if len(x)>=2 and np.ptp(x)>0 else np.nan

def summarize(ids, domains, y, m, idx, fold, scope):
 cyc=np.arange(1,y.shape[1]+1); rows=[]
 for dom in sorted(set(domains[idx])):
  ii=idx[domains[idx]==dom]; vals=[]
  for i in ii:
   vi=np.flatnonzero(m[i] & np.isfinite(y[i])); xx=cyc[vi]; yy=y[i,vi]
   if len(xx)<2: continue
   # Descriptive fixed partition at 70th percentile of each battery's legal support.
   cut=float(np.percentile(xx,CUT_PCT)); pre=xx<=cut; post=xx>cut
   dy=np.diff(yy); mid=(xx[:-1]+xx[1:])/2; early_d=dy[mid<=cut]; late_d=dy[mid>cut]
   sl0=slope(xx[pre],yy[pre]); sl1=slope(xx[post],yy[post]);
   # Knee support is deliberately conservative and descriptive, not a fitted component.
   knee_support=bool(pre.sum()>=20 and post.sum()>=20 and (xx.max()-xx.min())>=200)
   knee_candidate=bool(knee_support and np.isfinite(sl0) and np.isfinite(sl1) and (sl1-sl0)<=-1e-4)
   rec0=early_d[early_d>0]; rec1=late_d[late_d>0]
   vals.append(dict(n_valid=len(xx),max_cycle=int(xx.max()),cum_loss=float(yy[0]-yy[-1]),early_rate=sl0,late_rate=sl1,rate_change=sl1-sl0,recovery_early_steps=int((early_d>0).sum()),recovery_late_steps=int((late_d>0).sum()),recovery_early_amp=float(rec0.sum()) if len(rec0) else 0.0,recovery_late_amp=float(rec1.sum()) if len(rec1) else 0.0,knee_support=int(knee_support),knee_candidate=int(knee_candidate),knee_pre_points=int(pre.sum()),knee_post_points=int(post.sum())))
  if not vals: continue
  def agg(k,q=None):
   a=np.asarray([v[k] for v in vals],float); return float(np.percentile(a,q)) if q is not None else float(np.nanmedian(a))
  e=np.asarray([v['early_rate'] for v in vals]); l=np.asarray([v['late_rate'] for v in vals]); rc=np.asarray([v['rate_change'] for v in vals])
  # fixed descriptive bins relative to source-fit median absolute late rate are included in row text.
  row={'fold':fold,'scope':scope,'domain':dom,'n_batteries':len(vals),'n_valid_median':agg('n_valid'),'max_cycle_median':agg('max_cycle'),'cum_loss_median':agg('cum_loss'),'cum_loss_q10':agg('cum_loss',10),'cum_loss_q90':agg('cum_loss',90),'early_rate_median':agg('early_rate'),'early_rate_q10':agg('early_rate',10),'early_rate_q90':agg('early_rate',90),'late_rate_median':agg('late_rate'),'late_rate_q10':agg('late_rate',10),'late_rate_q90':agg('late_rate',90),'rate_change_median':agg('rate_change'),'rate_change_q10':agg('rate_change',10),'rate_change_q90':agg('rate_change',90),'recovery_early_steps_median':agg('recovery_early_steps'),'recovery_late_steps_median':agg('recovery_late_steps'),'recovery_early_amp_median':agg('recovery_early_amp'),'recovery_late_amp_median':agg('recovery_late_amp'),'knee_support_count':int(sum(v['knee_support'] for v in vals)),'knee_candidate_count':int(sum(v['knee_candidate'] for v in vals)),'knee_support_fraction':float(np.mean([v['knee_support'] for v in vals])),'late_rate_positive_count':int((l>0).sum()),'slow_descriptive_count_abs_rate_lt_1e4':int((np.abs(l)<1e-4).sum()),'fast_descriptive_count_abs_rate_ge_5e4':int((np.abs(l)>=5e-4).sum()),'cum_loss_negative_count':int((np.asarray([v['cum_loss'] for v in vals])<0).sum()),'recovery_any_count':int(sum((v['recovery_early_steps']+v['recovery_late_steps'])>0 for v in vals)),'rate_threshold_note':'descriptive only: slow=abs(late_rate)<1e-4, fast=abs(late_rate)>=5e-4; thresholds are not physical labels','knee_rule':'descriptive: >=20 points on each side, span>=200, late_rate-early_rate<=-1e-4','h0_norm':'NA','frozen_query_radial_sensitivity':'NA','h0_note':'No checkpoint forward was run in this source-only summary; see separate SIN intervention artifact','source_only':True,'target_reads':0}
  rows.append(row)
 return rows

rows=[]
for fold in FOLDS:
 p=source_data.load_role(fold,'train'); d=np.asarray(p['domains'],str); y=(.8+.2*np.asarray(p['target_encoded'],np.float64)); m=np.asarray(p['loss_mask'],bool); fit,sel,ev=split_indices(p,fold); rows.extend(summarize(p['ids'],d,y,m,fit,fold,'source_fit'))
 # one fold total row using all fit rows
 rows.extend(summarize(p['ids'],d,y,m,fit,fold,'source_fit_all_domains'))
OUT.mkdir(parents=True,exist_ok=True)
with (OUT/'P1B4_KINETIC_FEASIBILITY.csv').open('w',encoding='utf-8',newline='') as f:
 fields=sorted({k for r in rows for k in r}); w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
(OUT/'P1B4_KINETIC_FEASIBILITY_META.json').write_text(json.dumps({'source_only':True,'target_reads':0,'split_seed':SPLIT_SEED,'cut_percentile':CUT_PCT,'h0_and_query_sensitivity':'NA in this table; no checkpoint forward run by this source-only summary','knee_rule':'descriptive and not a fitted KRH component'},indent=2),encoding='utf-8')
print('rows',len(rows),'out',OUT/'P1B4_KINETIC_FEASIBILITY.csv')


