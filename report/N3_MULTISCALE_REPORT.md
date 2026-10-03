# N3 Multiscale Report

H2 uses the locked short, medium, and long residual branches with dilations `[1]`, `[2,4]`, and `[8,16]`, global softmax scale weights initialized at zero, LayerNorm, and one residual FFN. Mean development MAPE is **1.9247532089%**, compared with H0's **1.8273109931%**. The mean H0→H2 gain is **−0.097442 pp**, with one positive fold out of four, so Gate MS fails.

The learned scale weights remain near one third each across folds, and all branch residual norms are nonzero. This supports non-collapse of the implemented branches, but does not establish that any branch corresponds to an electrochemical process.
