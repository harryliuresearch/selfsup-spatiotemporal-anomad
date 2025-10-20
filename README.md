
# selfsup-spatiotemporal-anomad

Self-Supervised Spatiotemporal Modeling for Anomaly Detection in Cloud-Native Environments (logs+metrics+traces; masked modeling + contrastive; Kubernetes-friendly).

## 🌟 Key Features
- **Self-supervised pretraining** for cloud telemetry (logs, metrics, traces):
  - **Masked spatiotemporal modeling (MSM)** for metrics sequences (masked reconstruction).
  - **Contrastive learning (SimCLR-style)** for log sequences with stochastic augmentations.
  - **Cross-modal alignment** (metrics ↔ logs) via InfoNCE for joint embeddings.
- **Anomaly detection** via:
  - Reconstruction error (masked modeling),
  - Embedding distance to normal memory bank,
  - Forecast deviation with lightweight temporal head.
- **Cloud-native integration**
  - Parsers for **Prometheus** metrics & **OTel** JSON logs (toy adapters).
  - Kubernetes manifests & Docker for quick experiments.
- **Reproducible experiments** (`configs/`, seeding) with **PyTorch**.
- **CI & tests**; **docs** for architecture, objectives, and evaluation.

## Quickstart
```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .
python scripts/run_selfsup_demo.py --config configs/demo.yaml
```
This runs: self-supervised pretraining on synthetic multi-signal data → builds a normal memory bank → evaluates AUROC/AP on injected anomalies.

## Layout
```
selfsup-spatiotemporal-anomad/
├── configs/
├── data/
│   ├── sample/
│   └── adapters/
├── docker/
├── docs/
├── notebooks/
├── scripts/
├── src/sscna/
│   ├── data/
│   ├── models/
│   ├── losses/
│   ├── trainers/
│   ├── eval/
│   └── utils/
├── tests/
└── .github/workflows/
```

## License
Apache-2.0
