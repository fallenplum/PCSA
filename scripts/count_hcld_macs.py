"""Runtime dense matrix/conv multiply-accumulate accounting, including SDPA."""
from __future__ import annotations
import math
from collections import Counter
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from hcld_common import REPORT,VARIANTS,seed,write_json,source_hashes
from hcld_factory import create_model


class MatrixMACCounter(TorchDispatchMode):
    """One dot-product multiply plus accumulate is one MAC.

    Bias, activation, normalization, softmax, indexing and elementwise gates are
    excluded. Counts executed dense operations, even when a mask zeroes inputs;
    sparse-memory top-k still executes a dense similarity/retrieval matmul.
    """
    def __init__(self):super().__init__();self.by_operator=Counter();self.fused_unknown=Counter()
    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        kwargs=kwargs or {};out=func(*args,**kwargs);name=func._schema.name
        if name=='aten::mm':
            a,b=args[:2];self.by_operator[name]+=a.shape[0]*a.shape[1]*b.shape[1]
        elif name=='aten::addmm':
            a,b=args[1:3];self.by_operator[name]+=a.shape[0]*a.shape[1]*b.shape[1]
        elif name=='aten::bmm':
            a,b=args[:2];self.by_operator[name]+=a.shape[0]*a.shape[1]*a.shape[2]*b.shape[2]
        elif name=='aten::convolution':
            x,w=args[:2];transposed=args[6];groups=args[8]
            if transposed:raise RuntimeError('Transposed conv counting not implemented')
            self.by_operator[name]+=out.numel()*(x.shape[1]//groups)*math.prod(w.shape[2:])
        elif name.startswith('aten::_scaled_dot_product_') and 'backward' not in name:
            q,k,v=args[:3]
            self.by_operator[name]+=math.prod(q.shape[:-2])*q.shape[-2]*k.shape[-2]*(q.shape[-1]+v.shape[-1])
        elif name in ('aten::_transformer_encoder_layer_fwd','aten::_native_multi_head_attention','aten::_efficient_attention_forward'):
            self.fused_unknown[name]+=1
        return out


def main():
    seed(2024);old=torch.backends.mha.get_fastpath_enabled();torch.backends.mha.set_fastpath_enabled(False)
    rows=[]
    try:
        for variant in VARIANTS:
            model=create_model(variant,2024).eval()
            for batch in (1,32):
                S=torch.ones(batch,100);z=S[:,-1];raw=torch.randn(batch,100,2,3,150);valid=torch.ones_like(raw,dtype=torch.bool)
                counter=MatrixMACCounter()
                with torch.no_grad(),counter:prediction=model(S,z,raw,valid)
                if counter.fused_unknown:raise RuntimeError('Uncounted fused operations: '+str(counter.fused_unknown))
                if not counter.by_operator:raise RuntimeError('No matrix operations intercepted; do not report zero model MAC')
                rows.append(dict(variant=variant,batch=batch,MACs=sum(counter.by_operator.values()),
                    by_operator=dict(counter.by_operator),output_shape=list(prediction.shape)))
                print(variant,batch,rows[-1]['MACs'],flush=True)
    finally:torch.backends.mha.set_fastpath_enabled(old)
    write_json(REPORT/'MATRIX_CONV_MAC_COUNTS.json',dict(status='PASS_RUNTIME_MATRIX_CONV_MAC_ACCOUNTING',
        definition=MatrixMACCounter.__doc__,scope='DEPLOYMENT_FORWARD_FULL_OBSERVATIONS_FP32_CPU_SHAPE_EXECUTION',
        not_total_all_operator_FLOPs=True,source_sha256=source_hashes(),models=rows))


if __name__=='__main__':main()
