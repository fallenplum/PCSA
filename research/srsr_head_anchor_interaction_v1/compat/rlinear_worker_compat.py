"""Supply the existing FAIR driver's FP32 arm marker to original RLinear."""
from scripts.viq10lodo_srsr_head_anchor_v1.rlinear_model import RLinearVIQ

# This non-parameter marker selects the already-registered FP32 autocast path.
# It leaves state_dict, initialization, optimizer and numerical operators intact.
RLinearVIQ.fair_arm = 'B0-FAIR'

from scripts.viq10lodo_srsr_head_anchor_v1.worker import main

if __name__ == '__main__':
    main()
