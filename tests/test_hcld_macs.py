from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from count_hcld_macs import MatrixMACCounter


def test_linear_convolution_and_attention_products_counted_once():
    linear=torch.nn.Linear(3,4)
    conv=torch.nn.Conv1d(2,3,3,bias=False)
    counter=MatrixMACCounter()
    with torch.no_grad(),counter:
        _=linear(torch.ones(2,3))
        _=conv(torch.ones(2,2,10))
        q=torch.ones(2,3,5,4);k=torch.ones(2,3,7,4);v=torch.ones(2,3,7,4)
        _=torch.nn.functional.scaled_dot_product_attention(q,k,v)
    expected=2*3*4+2*3*8*2*3+2*3*5*7*(4+4)
    assert sum(counter.by_operator.values())==expected
    assert not counter.fused_unknown
