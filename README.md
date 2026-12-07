# LSDN

Implementation materials for **Latent Representation-Aware Spatio-Temporal Dynamic Graph Convolutional Network for Traffic Forecasting**.

## Files

- `model.py`: the complete LSDN model, including the reconstruction branch, Adaptive Latent Feature Fusion, temporal embeddings, DGCN, and the prediction layer.
- `train.py`: data loading, normalization, joint training, validation, and checkpoint saving.
- `requirements.txt`: runtime dependencies.

The model is imported with `from model import LSDN`.
Backbone source attribution is retained in the `model.py` header and the manuscript references.

## Environment

Use Python 3.11 and the dependencies listed in `requirements.txt`.
Install a CUDA-compatible PyTorch build for GPU execution.

```bash
pip install -r requirements.txt
```

## Acknowledgment and Reference

The DGCN forecasting backbone is based on STIDGCN.
We acknowledge the original authors for their implementation.

Original implementation: https://github.com/Aoyu-Liu/STIDGCN
