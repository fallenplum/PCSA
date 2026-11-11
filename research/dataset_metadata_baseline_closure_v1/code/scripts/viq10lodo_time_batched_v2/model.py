"""Official batchwise period selection in training, individual deployment inference."""
from types import MethodType

from torch import nn

from . import common as c
from scripts.viq10lodo_source_adaptation.model import initialized_model as original_initialized_model
from scripts.viq10lodo_extension import timemixerpp
from scripts.signal_only_4lodo_epo.train import state_hash


def representations(self, raw, point_mask):
    if self.training:
        features = timemixerpp._record_features(raw, point_mask)
        return self._single_cell_representations(features)
    return self._time_v2_original_representations(raw, point_mask)


def initialized_model(unit):
    c.require(unit in c.units(), "REGISTERED_TIME_V2_UNIT_REQUIRED")
    model, metadata = original_initialized_model(unit)
    before = state_hash(model.state_dict())
    parameters = sum(parameter.numel() for parameter in model.parameters())
    c.require(not any(isinstance(module, nn.modules.batchnorm._BatchNorm) for module in model.modules()),
              "REGISTERED_TIMEMIXER_HAS_NO_BATCHNORM")
    model._time_v2_original_representations = model.representations
    model.representations = MethodType(representations, model)
    model.config = dict(model.config, micro_batch_size=8,
                        period_selection="training_microbatch_mean_evaluation_per_cell")
    c.require(state_hash(model.state_dict()) == before and before == metadata["initial_state_sha256"],
              "TIME_V2_UNTRAINED_PARAMETER_VALUES_CHANGED")
    metadata.update(execution_revision="TimeMixer_official_training_batch_period_v2",
        model_adapter_sha256=c.sha(__file__), parameters=parameters, new_parameters=0,
        training_period_routing="official_batch_mean_per_microbatch8", evaluation_period_routing="per_cell_batch1",
        batchnorm_modules=0, original_untrained_state_preserved=True)
    return model, metadata
