# Reference Downstream Protocol

The standard downstream fine-tuning and evaluation protocol implemented in this repository follows, and is adapted from, the public GROVER implementation.

Reference paper:

Rong, Y., Bian, Y., Xu, T., Xie, W., Wei, Y., Huang, W., & Huang, J. (2020). Self-Supervised Graph Transformer on Large-Scale Molecular Data. Advances in Neural Information Processing Systems, 33.

Reference code repository:

https://github.com/tencent-ailab/grover

In code, configs, scripts, generated experiment paths, and tests, this repository uses neutral `standard` naming. The reference project name is documented here only to make the downstream protocol provenance clear, and is intentionally not used in code paths or config names.

The implemented protocol uses Bemis-Murcko scaffolds with `includeChirality=False`, split sizes `0.8 / 0.1 / 0.1`, five fold seeds `0, 1, 2, 3, 4`, regression RMSE, classification ROC-AUC from sigmoid probabilities, and per-task NaN filtering before multitask metric averaging.
