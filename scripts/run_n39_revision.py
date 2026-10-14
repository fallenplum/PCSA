"""Train the single declared N39 decoder revision with the same fit engine."""
import n39_common as common
import run_n39 as engine
from src.models.n39_joint_decoder.revision import N39RevisionModel


def build(cell, s, device):
    baseline, initial, shared = common.build('D0', s, device)
    rng = common.torch.get_rng_state()
    crng = common.torch.cuda.get_rng_state_all() if device.type == 'cuda' else None
    common.torch.manual_seed(s + 3939)
    model = N39RevisionModel(cell, baseline.base).to(device)
    common.torch.set_rng_state(rng)
    if crng is not None:
        common.torch.cuda.set_rng_state_all(crng)
    return model, initial, shared


if __name__ == '__main__':
    engine.LOCK = common.ROOT / 'configs/N39_REVISION_LOCK.json'
    engine.build = build
    engine.main()
