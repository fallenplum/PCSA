"""One bounded source-train legal-label shape description; no model fitting."""
import numpy as np
from . import common as c
WINDOWS=((101,200),(201,500),(501,1000),(1001,5000))

def run():
    path=c.PUBLIC/'SOURCE_SHAPE_DESCRIPTION.json'
    if path.exists():return c.read(path)
    private=[];groups=[];unique=set();paired=[]
    for fold in c.FOLDS:
        with np.load(c.data_path(fold,'train'),allow_pickle=False) as z:
            y=(np.float32(.8)+np.float32(.2)*z['target_encoded'].astype(np.float32)).astype(np.float64)
            mask=z['score_mask'].astype(bool);ids=z['ids'].copy();domains=z['domains'].copy()
        assert np.isfinite(y[mask]).all()
        slopes=np.full((len(y),4),np.nan);counts=np.zeros((len(y),4),dtype=np.int64)
        for j,(left,right) in enumerate(WINDOWS):
            x=np.arange(left,right+1,dtype=np.float64)
            for i in range(len(y)):
                m=mask[i,left-1:right]&(y[i,left-1:right]>.01);counts[i,j]=int(m.sum())
                if counts[i,j]>=5:
                    xx=x[m];yy=y[i,left-1:right][m];xc=xx-xx.mean()
                    slopes[i,j]=float((xc*(yy-yy.mean())).sum()/(xc*xc).sum())
            for domain in sorted(set(str(v) for v in domains)):
                ix=np.asarray([str(v)==domain for v in domains]);v=slopes[ix,j];legal=np.isfinite(v)
                groups.append(dict(fold=fold,source_domain=domain,window=f'{left}-{right}',cell_appearances=int(ix.sum()),supported=int(legal.sum()),unsupported=int((~legal).sum()),legal_label_positions=int(counts[ix,j].sum()),slope_mean=float(v[legal].mean()) if legal.any() else None,slope_median=float(np.median(v[legal])) if legal.any() else None))
        for i in range(len(y)):unique.add((str(domains[i]),str(ids[i])))
        for j in range(3):
            m=np.isfinite(slopes[:,j])&np.isfinite(slopes[:,j+1]);d=slopes[m,j+1]-slopes[m,j]
            paired.append(dict(fold=fold,earlier=f'{WINDOWS[j][0]}-{WINDOWS[j][1]}',later=f'{WINDOWS[j+1][0]}-{WINDOWS[j+1][1]}',cell_appearances=int(m.sum()),mean_slope_change=float(d.mean()) if len(d) else None,steeper_decline_appearances=int((d<0).sum()),flatter_or_rising_appearances=int((d>0).sum())))
        c.save_npz(c.PRIVATE/'source_shape'/(fold+'.npz'),ids=ids,domains=domains,slopes=slopes,support_counts=counts)
        private.append(dict(fold=fold,sha256=c.sha(c.PRIVATE/'source_shape'/(fold+'.npz'))))
    result=dict(status='COMPLETE',source_only=True,source_windows=[list(w) for w in WINDOWS],minimum_distinct_legal_records=5,
        native_label_conversion='unchanged_float32_0.8_plus_0.2_encoded_then_float64',support='frozen_dense_score_mask_and_original_native_positive_guard',
        contexts=4,unique_source_train_cells=len(unique),context_appearances_not_independent=True,aggregates=groups,slope_changes=paired,
        private_archives=private,new_fits=0,new_optimizer_updates=0,neural_forward_calls=0,target_labels_read=0,
        shapes_do_not_prove_PM16_incapacity=True,used_to_choose_model_bounds_or_budget=False)
    c.write(path,result);print('NC_SOURCE_SHAPE_DESCRIPTION_COMPLETE',len(unique),flush=True);return result
