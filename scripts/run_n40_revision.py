"""The only revision uses the same prediction fit engine and locked splits."""
import n40_common as common
import run_n40 as engine
from n40_corrected_diagnostics import corrected_diagnostics
from src.models.n40_adaptive_refinement.revision import TemperedDualRefinementDecoder
from types import SimpleNamespace


def build(cell,s,device):
    model,initial,shared=common.build({'E3R':'E3','E4R':'E4'}[cell],s,device)
    rng=common.torch.get_rng_state()
    crng=common.torch.cuda.get_rng_state_all() if device.type=='cuda' else None
    old=model.base.direct_head
    joint=SimpleNamespace(implicit=old.implicit,preview_embedding=old.preview_embedding,joint_blocks=old.joint_blocks)
    mlp=SimpleNamespace(correction=old.mlp)
    revised=TemperedDualRefinementDecoder(old.coarse,joint,mlp,old.dynamic).to(device)
    revised.load_state_dict(old.state_dict())
    model.base.direct_head=revised
    common.torch.set_rng_state(rng)
    if crng is not None:
        common.torch.cuda.set_rng_state_all(crng)
    return model,initial,shared


if __name__=='__main__':
    engine.LOCK=common.ROOT/'configs/N40_REVISION_LOCK.json'
    engine.build=build
    engine.decoder_diagnostics=corrected_diagnostics
    engine.main()
