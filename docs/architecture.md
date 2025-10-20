
# Architecture
- `models/ts_encoder.py`: Transformer encoder for metrics sequences with masking.
- `models/log_encoder.py`: Token/position encoder for logs (bag/sequence).
- `losses/contrastive.py`: InfoNCE contrastive for augmented views and cross-modal alignment.
- `trainers/selfsup.py`: Pretraining loop: masked modeling + contrastive.
- `trainers/embed_eval.py`: Build memory bank on normal samples; evaluate anomaly scores.
- `eval/metrics.py`: AUROC/AP/F1 + threshold selection.
- `data/synthetic.py`: Synthetic multi-signal generator (metrics + tokenized logs).

## Self-Supervised Objectives
1. **Masked Spatiotemporal Modeling (MSM)**: randomly mask patches in time-feature grid; reconstruct missing values.
2. **Contrastive (SimCLR)** on logs: two stochastic augmentations; maximize agreement.
3. **Cross-Modal Alignment**: pull together aligned (metrics, logs) from same timestep; push apart others.
