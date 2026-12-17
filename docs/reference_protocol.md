# Reference Downstream Protocol

The standard downstream fine-tuning and evaluation protocol implemented in this repository follows, and is adapted from, the public GROVER implementation.

Reference paper:

Rong, Y., Bian, Y., Xu, T., Xie, W., Wei, Y., Huang, W., & Huang, J. (2020). Self-Supervised Graph Transformer on Large-Scale Molecular Data. Advances in Neural Information Processing Systems, 33.

Reference code repository:

https://github.com/tencent-ailab/grover

This repository refers to the protocol as `standard` in code and configuration.

The implemented protocol uses Bemis-Murcko scaffolds with `includeChirality=False`, split sizes `0.8 / 0.1 / 0.1`, five fold seeds `0, 1, 2, 3, 4`, regression RMSE, classification ROC-AUC from sigmoid probabilities, and per-task NaN filtering before multitask metric averaging.
