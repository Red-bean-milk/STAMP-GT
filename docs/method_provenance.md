# Methodological Provenance

STAMP-GT is an independent implementation and extension of a hierarchical atom-fragment molecular pretraining framework. It is not the official implementation of the work listed below.

The original layer-wise fragment-based self-supervised pretraining idea is based on:

Wu, J., Ma, H., Guo, Z., Vo, T. V., & Leong, T. Y. (2026). Hierarchical Molecular Representation Learning via Fragment-Based Self-Supervised Embedding Prediction. arXiv:2602.20344. https://arxiv.org/abs/2602.20344

That paper introduces Graph Semantic Predictive Network (GraSPNet). This repository keeps neutral code naming and extends the general atom-fragment representation learning direction with Graph Transformer backbones, degree and shortest-path-distance structural encodings, learned mask tokens, atom-fragment cross-attention, and mean-readout downstream evaluation.
