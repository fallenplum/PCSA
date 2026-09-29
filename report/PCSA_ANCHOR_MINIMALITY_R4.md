# PCSA Anchor Minimality R4

This report is validation-only and keeps the outer test sealed.

- simple anchor Gate A: `True`; summary: `{'n': 6, 'mean_pp': 0.17800907636074828, 'positive_cells': 6, 'fold_means': {'CALCE': 0.23676988848870173, 'MICH': 0.11924826423279485}}`
- battery-specific anchor Gate B: `True`; simple: `{'n': 6, 'mean_pp': 0.0898477467771956, 'positive_cells': 4, 'fold_means': {'CALCE': 0.21084026899387406, 'MICH': -0.031144775439482835}}`; dual: `{'n': 6, 'mean_pp': 0.20881583981130905, 'positive_cells': 6, 'fold_means': {'CALCE': 0.26259966875422425, 'MICH': 0.15503201086839388}}`
- learned residual beyond persistence Gate C: `True`; summary: `{'n': 6, 'mean_pp': 5.19600682475332, 'positive_cells': 6, 'fold_means': {'CALCE': 5.4044000615845205, 'MICH': 4.98761358792212}}`
- persistence indexing: `target[context:eol]` with one-based visible context; the visible SOH_K anchor is excluded from future targets.

Positive effects are defined as left MAPE minus right MAPE; positive values favor the right-hand anchored model.
