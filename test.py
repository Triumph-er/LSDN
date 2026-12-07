


import argparse
import csv
import hashlib
import json
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile


import numpy as np
import torch
import torch.nn.functional as F


from model import LSDN


# Dataset loading and normalization.
DATA_ROOT = Path(__file__).resolve().parent / "data"
STEPS = 12
CHUNK = 64


@dataclass(frozen=True)
class DatasetSpec:
    nodes: int
    channels: int
    minutes: int

    @property
    def granularity(self):
        return 1440 // self.minutes


DATASETS = {
    "PEMS03": DatasetSpec(358, 32, 5),
    "PEMS04": DatasetSpec(307, 48, 5),
    "PEMS07": DatasetSpec(883, 128, 5),
    "PEMS08": DatasetSpec(170, 48, 5),
    "bike_drop": DatasetSpec(250, 32, 30),
    "bike_pick": DatasetSpec(250, 32, 30),
    "taxi_drop": DatasetSpec(266, 96, 30),
    "taxi_pick": DatasetSpec(266, 96, 30),
}


@dataclass(frozen=True)
class FlowScaler:
    mean: float
    std: float

    @classmethod
    def fit(cls, x_train):
        # Compute training-only statistics in chunks, including on memmaps.
        total = squared = 0.0
        count = 0
        for start in range(0, len(x_train), CHUNK):
            flow = np.asarray(x_train[start:start + CHUNK, ..., 0], dtype=np.float64)
            total += float(flow.sum())
            squared += float(np.square(flow).sum())
            count += flow.size
        mean = total / count
        variance = squared / count - mean * mean
        if not math.isfinite(variance) or variance <= 0:
            raise ValueError("Training target channel must have finite, positive variance")
        return cls(mean, math.sqrt(variance))

    def inverse(self, prediction):
        return prediction * self.std + self.mean


def _header(stream, shape_tail):
    version = np.lib.format.read_magic(stream)
    if version == (1, 0):
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
    elif version == (2, 0):
        shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
    else:
        raise ValueError(f"Unsupported NPY header: {version}")
    if not shape or shape[0] < 1 or shape[1:] != shape_tail or fortran or dtype.kind not in "iuf":
        raise ValueError(f"Unexpected numeric array layout: {shape}, dtype={dtype}, fortran={fortran}")
    return shape, dtype


def _chunks(stream, shape, dtype, rows):
    for start in range(0, rows, CHUNK):
        stop = min(start + CHUNK, rows)
        tile_shape = (stop - start, *shape[1:])
        nbytes = math.prod(tile_shape) * dtype.itemsize
        content = stream.read(nbytes)
        if len(content) != nbytes:
            raise ValueError("Truncated NPY member in dataset")
        yield start, stop, np.frombuffer(content, dtype=dtype).reshape(tile_shape).astype(np.float32)


def _fill(output, stream, shape, dtype, rows, key):
    for start, stop, chunk in _chunks(stream, shape, dtype, rows):
        if not np.isfinite(chunk).all():
            raise ValueError(f"Nonfinite values in {key}; expected already preprocessed data")
        if key == "x":
            time, week = chunk[..., 1], chunk[..., 2]
            if (time < 0).any() or (time >= 1).any():
                raise ValueError("Time-of-day input must be in [0, 1)")
            if (week < 0).any() or (week > 6).any() or (week != np.floor(week)).any():
                raise ValueError("Day-of-week input must be integer-valued in [0, 6]")
        output[start:stop] = chunk


def load_split(path, spec, *, limit=None, cache=None):
    """A prefix demo stays in RAM. Full splits use a hash-keyed disk cache."""
    arrays = []
    with ZipFile(path) as archive:
        for key, features in (("x", 3), ("y", 1)):
            with archive.open(key + ".npy") as stream:
                shape, dtype = _header(stream, (STEPS, spec.nodes, features))
                if limit is not None:
                    rows = min(limit, shape[0])
                    array = np.empty((rows, *shape[1:]), dtype=np.float32)
                    _fill(array, stream, shape, dtype, rows, key)
                else:
                    if cache is None:
                        raise ValueError("A cache directory is required for full-data runs")
                    cache.mkdir(parents=True, exist_ok=True)
                    dest = cache / f"{key}.npy"
                    if not dest.is_file():
                        with TemporaryDirectory(dir=cache) as temp:
                            staging = Path(temp) / dest.name
                            array = np.lib.format.open_memmap(staging, mode="w+", dtype=np.float32, shape=shape)
                            _fill(array, stream, shape, dtype, shape[0], key)
                            array.flush()
                            del array
                            try:
                                os.replace(staging, dest)
                            except PermissionError:
                                if not dest.is_file():
                                    raise
                    array = np.load(dest, mmap_mode="r", allow_pickle=False)
                    if array.shape != shape or array.dtype != np.float32:
                        raise ValueError(f"Unexpected cache format: {dest}")
                arrays.append(array)
    if len(arrays[0]) != len(arrays[1]):
        raise ValueError(f"Mismatched input and target sample counts: {path}")
    return tuple(arrays)


def batches(split, batch_size, scaler, device, rng=None):
    x, y = split
    order = np.arange(len(x)) if rng is None else rng.permutation(len(x))
    for start in range(0, len(order), batch_size):
        indices = order[start:start + batch_size]
        xb = x[indices]
        xb[..., 0] = (xb[..., 0] - scaler.mean) / scaler.std
        inp = torch.from_numpy(xb).permute(0, 3, 2, 1).contiguous().to(device)
        target = torch.from_numpy(y[indices, ..., 0]).to(device)
        yield inp, target  # [B, C, N, T], [B, H, N]


# Shared model runtime and evaluation.
def setup(device_name, seed, cpu_threads):
    if device_name == "auto":
        device_name = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Choose cpu, cuda:N, or auto")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in the installed PyTorch environment")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(cpu_threads)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    return device


def build_model(device, spec, channels, dropout):
    return LSDN(device, 3, spec.nodes, channels, spec.granularity, dropout).to(device)


def forward(model, inputs, return_ae=False):
    out = model(inputs, return_ae_outputs=return_ae)
    if return_ae:
        prediction, reconstruction, _ = out
        return prediction.squeeze(-1), reconstruction
    return out.squeeze(-1)


@torch.inference_mode()
def evaluate(model, split, batch_size, scaler, device, minutes):
    model.eval()
    counts = np.zeros(STEPS, dtype=np.int64)
    abs_sum, square_sum, percent_sum = np.zeros((3, STEPS), dtype=np.float64)
    for inputs, target in batches(split, batch_size, scaler, device):
        pred = scaler.inverse(forward(model, inputs))
        if pred.shape != target.shape or not torch.isfinite(pred).all().item():
            raise ValueError("Nonfinite prediction or prediction/target shape mismatch")
        valid = target > 0
        error = pred - target
        counts += valid.sum(dim=(0, 2)).cpu().numpy()
        abs_sum += error.abs().masked_fill(~valid, 0).sum(dim=(0, 2), dtype=torch.float64).cpu().numpy()
        square_sum += error.square().masked_fill(~valid, 0).sum(dim=(0, 2), dtype=torch.float64).cpu().numpy()
        pct = error.abs() / target.masked_fill(~valid, 1)
        percent_sum += pct.masked_fill(~valid, 0).sum(dim=(0, 2), dtype=torch.float64).cpu().numpy()
    if np.any(counts == 0):
        raise ValueError("A prediction horizon has no positive target values")
    by_step = [
        {"step": i + 1, "minutes": (i + 1) * minutes, "valid_targets": int(counts[i]),
         "mae": float(abs_sum[i] / counts[i]),
         "rmse": float(np.sqrt(square_sum[i] / counts[i])),
         "mape_percent": float(100.0 * percent_sum[i] / counts[i])}
        for i in range(STEPS)
    ]
    mean = {key: float(np.mean([row[key] for row in by_step]))
            for key in ("mae", "rmse", "mape_percent")}
    return {"samples": len(split[0]), "mean_over_horizons": mean, "by_horizon": by_step}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_out(path, payload):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, allow_nan=False)
        f.write("\n")


# Training entry point.
def reconstruction_weight(epoch, initial, decay_epochs):
    if epoch >= decay_epochs:
        return 0.0
    return 0.5 * initial * (1 + math.cos(math.pi * epoch / decay_epochs))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=DATASETS, default="PEMS08")
    p.add_argument("--data-dir", type=Path)
    p.add_argument("--cache-dir", type=Path, default=Path(".lsdn_cache"))
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--device", default="auto")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--channels", type=int, help="Defaults to the dataset-specific hidden width")
    p.add_argument("--dropout", type=float, default=0.7)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--lambda0", type=float, default=2500.0)
    p.add_argument("--decay-epochs", type=int, default=100)
    p.add_argument("--patience", type=int, default=100)
    p.add_argument("--seed", type=int, default=6666)
    p.add_argument("--cpu-threads", type=int, default=4)
    p.add_argument("--demo", action="store_true", help="One epoch on small real-data subsets")
    a = p.parse_args()
    spec = DATASETS[a.dataset]
    a.data_dir = a.data_dir or DATA_ROOT / a.dataset
    a.output_dir = a.output_dir or Path("runs") / (a.dataset + ("_demo" if a.demo else ""))
    a.channels = spec.channels if a.channels is None else a.channels
    if min(a.epochs, a.channels, a.decay_epochs, a.patience, a.cpu_threads) < 1 or a.batch_size < 2:
        p.error("Positive integers required; batch size must be at least 2")
    if not 0 <= a.dropout < 1 or not a.lr > 0 or not a.weight_decay >= 0 or not a.lambda0 >= 0:
        p.error("Invalid learning rate, dropout, weight decay, or reconstruction weight")
    if a.output_dir.exists():
        p.error(f"Output already exists: {a.output_dir}. Choose a new --output-dir.")
    if a.demo:
        a.epochs = 1
        a.batch_size = 2
    device = setup(a.device, a.seed, a.cpu_threads)
    data_paths = {split: a.data_dir / f"{split}.npz" for split in ("train", "val")}
    provenance = {split: sha256(path) for split, path in data_paths.items()}
    train, val = (load_split(data_paths[split], spec,
                             limit=limit if a.demo else None,
                             cache=a.cache_dir / provenance[split])
                  for split, limit in (("train", 4), ("val", 3)))
    scaler = FlowScaler.fit(train[0])
    opt_args = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    metadata = {"dataset": a.dataset, "config": opt_args, "data_sha256": provenance,
                "normalization": {"mean": scaler.mean, "std": scaler.std},
                "torch_version": str(torch.__version__), "actual_device": str(device),
                "train_samples": len(train[0]), "val_samples": len(val[0])}
    a.output_dir.mkdir(parents=True, exist_ok=False)
    json_out(a.output_dir / "run_config.json", metadata)
    print(f"{a.dataset} | device={device} | train={len(train[0])} val={len(val[0])} | demo={a.demo}", flush=True)

    model = build_model(device, spec, a.channels, a.dropout)
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=a.epochs, eta_min=1e-6)
    rng = np.random.default_rng(a.seed)
    best_rmse, stale = math.inf, 0
    fields = ("epoch", "lr", "lambda", "forecast_loss", "reconstruction_loss", "total_loss",
              "val_mae", "val_rmse", "val_mape_percent")
    with (a.output_dir / "training_log.csv").open("x", newline="", encoding="utf-8") as f:
        log = csv.DictWriter(f, fieldnames=fields)
        log.writeheader()
        for epoch in range(1, a.epochs + 1):
            model.train()
            weight = reconstruction_weight(epoch, a.lambda0, a.decay_epochs)
            loss_sum = torch.zeros(3, device=device)
            for inputs, target in batches(train, a.batch_size, scaler, device, rng):
                optimizer.zero_grad(set_to_none=True)
                prediction, reconstruction = forward(model, inputs, return_ae=True)
                if prediction.shape != target.shape or reconstruction.shape != inputs[:, 0].shape:
                    raise ValueError("Model output does not match the target shape")
                # Match the supplied joint-training diagnostics: prediction on
                # the original traffic scale, reconstruction on normalized flow.
                forecast_loss = F.smooth_l1_loss(scaler.inverse(prediction), target, beta=5.0)
                rec_loss = F.smooth_l1_loss(reconstruction, inputs[:, 0], beta=1.0)
                loss = forecast_loss + weight * rec_loss
                if not torch.isfinite(loss).item():
                    raise FloatingPointError("Nonfinite training loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
                optimizer.step()
                loss_sum += torch.stack((forecast_loss.detach(), rec_loss.detach(), loss.detach())) * len(inputs)

            val_metrics = evaluate(model, val, a.batch_size, scaler, device, spec.minutes)["mean_over_horizons"]
            lp, lr, total = (loss_sum / len(train[0])).cpu().tolist()
            row = {"epoch": epoch, "lr": optimizer.param_groups[0]["lr"], "lambda": weight,
                   "forecast_loss": lp, "reconstruction_loss": lr, "total_loss": total,
                   **{f"val_{k}": v for k, v in val_metrics.items()}}
            log.writerow(row)
            f.flush()
            print(f"epoch={epoch:03d} train_loss={total:.5f} val_rmse={val_metrics['rmse']:.5f}", flush=True)
            if val_metrics["rmse"] < best_rmse:
                best_rmse, stale = val_metrics["rmse"], 0
                checkpoint = {"format_version": 1, "metadata": metadata, "epoch": epoch,
                              "validation": val_metrics, "model_state_dict": model.state_dict()}
                final = a.output_dir / "best_model.pt"
                temp = a.output_dir / "best_model.tmp"
                torch.save(checkpoint, temp)
                temp.replace(final)
            else:
                stale += 1
            scheduler.step()
            if stale >= a.patience:
                break
    print(f"Checkpoint: {a.output_dir / 'best_model.pt'}", flush=True)


if __name__ == "__main__":
    main()
