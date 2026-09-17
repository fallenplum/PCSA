# TARGET_CORPUS_EQUIVALENCE

Canonical corpus is byte-identical to the prior baseline target corpus.


## na_ion_corpus.npz
- SHA256 canonical: `5c501d415f38ba5a09ba55f3471975f8ec5f67389c4870a3e4318fa157520764`
- SHA256 prior: `5c501d415f38ba5a09ba55f3471975f8ec5f67389c4870a3e4318fa157520764`
- Byte-identical: `True`
- Shapes: `{'split': [31], 'file_name': [31], 'cycle_curve_data': [31, 100, 4, 300], 'cycle_attn_mask': [31, 100], 'soh_input': [31, 100], 'cycle_features': [31, 100, 2], 'soh_trajectory': [31, 5000], 'trajectory_mask': [31, 5000], 'eol_index': [31], 'nominal_capacity': [31]}`

## zn_ion_corpus.npz
- SHA256 canonical: `1952966c27edde0f5e841f1beb723cb3f0c57145e79e9c214c89d76beee0a14b`
- SHA256 prior: `1952966c27edde0f5e841f1beb723cb3f0c57145e79e9c214c89d76beee0a14b`
- Byte-identical: `True`
- Shapes: `{'split': [94], 'file_name': [94], 'cycle_curve_data': [94, 100, 4, 300], 'cycle_attn_mask': [94, 100], 'soh_input': [94, 100], 'cycle_features': [94, 100, 2], 'soh_trajectory': [94, 5000], 'trajectory_mask': [94, 5000], 'eol_index': [94], 'nominal_capacity': [94]}`
