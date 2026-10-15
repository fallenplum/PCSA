"""Constant metadata can be folded into queries/biases; not a test of real metadata."""
import copy,math
import n44b_common as c

class NoConditionAttention(c.torch.nn.Module):
    def __init__(self,original):super().__init__();self.original=original
    def forward(self,queries,keys,values,condition_queries,attn_mask,**kwargs):
        scores=c.torch.einsum('blhe,bshe->bhls',queries,keys)*(self.original.scale or 1/math.sqrt(queries.shape[-1]))
        if self.original.mask_flag:
            assert attn_mask is not None
            scores=scores.masked_fill(attn_mask,-c.torch.inf)
        a=scores.softmax(-1);v=c.torch.einsum('bhls,bshd->blhd',a,values)
        return v.contiguous(),a if self.original.output_attention else None

def main():
    c.torch.set_num_threads(4);device=c.torch.device('cpu');task=c.json.loads(c.LOCK.read_text())['tasks'][0]
    sets,*_=c.get_data(task);b=next(iter(c.DataLoader(sets['train'],batch_size=3)))
    c.prior.seed(2024);native=c.NativeBMF(c.native_config()).eval();fold=copy.deepcopy(native).eval()
    kwargs=dict(cycle_curve_data=b['curves'][:,:,:3],curve_attn_mask=b['cycle_mask'],
        soc_input=b['curves'][:,:,3],soh_input=b['physical'][:,:,:1],cycle_level_features=b['physical'][:,:,1:],
        aging_condition_embedding=c.torch.zeros(3,1,1024))
    with c.torch.no_grad():
        cond=native.aging_condition_embed(c.torch.zeros(1,1,1024))[0,0]
        fold.learnable_queries.add_(native.aging_condition_query_linear(cond))
        fold.aging_condition_embed.weight.zero_();fold.aging_condition_embed.bias.zero_()
        fold.aging_condition_query_linear.weight.zero_();fold.aging_condition_query_linear.bias.zero_()
        for layer in fold.decoder.layers:
            for attn in (layer.self_attention,layer.cross_attention):
                delta=attn.query_projection(cond)
                attn.query_projection.bias.add_(delta)
                attn.inner_attention=NoConditionAttention(attn.inner_attention)
        p=native(**kwargs);q=fold(**kwargs);error=float((p-q).abs().max());assert error<2e-5
        z=native.soc_patch_encoder.patch_embedding(b['curves'].flatten(0,1)).transpose(1,2)
        norm=native.soc_patch_encoder.patch_norm
        scale_error=float((norm(2*z+1)-norm(z)).square().mean().sqrt())
        mu=z.mean(-1);sd=z.var(-1,unbiased=False).sqrt()
    record={'status':'PASS','scope':'first3 source-train inputs; CPU evaluation; no future labels',
        'constant_condition_max_forecast_difference_after_bias_folding':error,
        'condition_has_per_battery_information':False,
        'PatchNorm_scale_and_shift_RMS_difference':scale_error,
        'pre_norm_mu_std':float(mu.std()),'pre_norm_sigma_std':float(sd.std()),
        'claim':'constant-condition function can be reparameterized; not a negative result for varying real metadata',
        'statistics_information_predictive_value_proven':False}
    c.jwrite(c.OUT/'CONDITION_AND_NORM_CHECK.json',record);print(c.json.dumps(record))

if __name__=='__main__':main()
