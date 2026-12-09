#!/usr/bin/env python3
"""Train gene-specific CNNs on binned H3K27ac and compute Integrated Gradients.

For every gene, two architectures (contracting, expanding) are trained with up
to 30 seeds each until 5 valid models (non-constant test predictions) per
architecture are obtained. Of all valid models the one with the lowest
validation loss (best epoch) is kept, and Integrated Gradients (Captum, all-zero baseline,
50 steps) are computed for every sample.

Input per gene: <activity-dir>/<gene>_w1MB_100bs_BinnedActivity.txt.gz
  whitespace-separated, rows = samples, columns = 10,000 bins followed by the
  expression column(s). Only 'Expression' is the target; all columns whose
  name starts with 'Expression' are removed from the features.
  Features and target are transformed as log2(x + 1).

Training: 80/20 random train/validation split of the training samples (seed
dependent), Adam (lr 1e-3), MSE loss on min-max scaled expression, batch size
256, up to 1000 epochs, early stopping (patience 10, min delta 1e-6) with
restoration of the best weights.

Output:
  <out>/runs/<gene>_runs.csv                         every valid model (val loss, test metrics)
  <out>/<gene>/<gene>_best_model.pth                 selected model
  <out>/<gene>/<gene>_test_predictions.csv           observed vs predicted (log2 scale)
  <out>/<gene>/<gene>_full_explainability_R.csv      IG matrix, samples x bins
  <out>/<gene>/<gene>_summary.json

Example:
  python 01_train_cnn.py --genes genes.txt --activity-dir binned_activity/ \
      --train-ids partition0_train.csv --test-ids partition0_test.csv --out cnn_results
"""
import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from captum.attr import IntegratedGradients
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import MinMaxScaler


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False
    os.environ["PYTHONHASHSEED"] = str(seed)


class ContractingCNN(nn.Module):
    """Five convolutional layers with decreasing kernel size (100 -> 10)."""

    def __init__(self, input_size=10000):
        super().__init__()
        self.batch_norm = nn.BatchNorm1d(1)
        self.conv1 = nn.Conv1d(1, 10, kernel_size=100, stride=5)
        self.sigmoid1 = nn.Sigmoid()
        self.conv2 = nn.Conv1d(10, 1, kernel_size=100, stride=1)
        self.relu2 = nn.ReLU()
        self.leaky_relu2 = nn.LeakyReLU(0.1)
        self.conv3 = nn.Conv1d(1, 5, kernel_size=50, stride=1)
        self.relu3 = nn.ReLU()
        self.leaky_relu3 = nn.LeakyReLU(0.1)
        self.conv_extra = nn.Conv1d(5, 5, kernel_size=10, stride=1)
        self.relu_extra = nn.ReLU()
        self.leaky_relu_extra = nn.LeakyReLU(0.1)
        self.conv4 = nn.Conv1d(5, 1, kernel_size=10, stride=1)
        self.relu4 = nn.ReLU()
        with torch.no_grad():
            flat = self.conv_stack(torch.zeros(1, 1, input_size)).numel()
        self.flatten = nn.Flatten()
        self.linear1 = nn.Linear(flat, 5)
        self.relu5 = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
        self.linear2 = nn.Linear(5, 1)
        self.sigmoid_out = nn.Sigmoid()

    def conv_stack(self, x):
        x = self.sigmoid1(self.conv1(self.batch_norm(x)))
        x = self.leaky_relu2(self.relu2(self.conv2(x)))
        x = self.leaky_relu3(self.relu3(self.conv3(x)))
        x = self.leaky_relu_extra(self.relu_extra(self.conv_extra(x)))
        return self.relu4(self.conv4(x))

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        x = self.flatten(self.conv_stack(x))
        x = self.dropout(self.relu5(self.linear1(x)))
        return self.sigmoid_out(self.linear2(x))


class ExpandingCNN(nn.Module):
    """Four convolutional layers with increasing kernel size (10 -> 100)."""

    def __init__(self, input_size=10000):
        super().__init__()
        self.batch_norm = nn.BatchNorm1d(1)
        self.conv1 = nn.Conv1d(1, 20, kernel_size=10, stride=5)
        self.sigmoid1 = nn.Sigmoid()
        self.conv2 = nn.Conv1d(20, 10, kernel_size=10, stride=2)
        self.relu2 = nn.ReLU()
        self.conv3 = nn.Conv1d(10, 5, kernel_size=50, stride=2)
        self.relu3 = nn.ReLU()
        self.conv4 = nn.Conv1d(5, 5, kernel_size=100, stride=2)
        self.relu4 = nn.ReLU()
        with torch.no_grad():
            flat = self.conv_stack(torch.zeros(1, 1, input_size)).numel()
        self.flatten = nn.Flatten()
        self.linear1 = nn.Linear(flat, 5)
        self.relu5 = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
        self.linear2 = nn.Linear(5, 1)
        self.sigmoid_out = nn.Sigmoid()

    def conv_stack(self, x):
        x = self.sigmoid1(self.conv1(self.batch_norm(x)))
        x = self.relu2(self.conv2(x))
        x = self.relu3(self.conv3(x))
        return self.relu4(self.conv4(x))

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        x = self.flatten(self.conv_stack(x))
        x = self.dropout(self.relu5(self.linear1(x)))
        return self.sigmoid_out(self.linear2(x))


ARCHITECTURES = {"ContractingCNN": ContractingCNN, "ExpandingCNN": ExpandingCNN}


class EarlyStopping:
    def __init__(self, patience=10, min_delta=1e-6):
        self.patience, self.min_delta = patience, min_delta
        self.best_loss, self.best_weights, self.counter, self.stop = None, None, 0, False

    def __call__(self, val_loss, model):
        if self.best_loss is None or val_loss < self.best_loss - self.min_delta:
            self.best_loss, self.counter = val_loss, 0
            self.best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.stop = True
                model.load_state_dict(self.best_weights)


def batches(X, y, idx, batch_size, shuffle, generator=None):
    if shuffle:
        idx = idx[torch.randperm(len(idx), generator=generator).to(idx.device)]
    for i in range(0, len(idx), batch_size):
        b = idx[i:i + batch_size]
        yield X[b], y[b]


def train(model, X, y, train_idx, val_idx, epochs, batch_size, patience, lr, generator):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    stopper = EarlyStopping(patience)
    history = {"train_loss": [], "val_loss": []}
    for _ in range(epochs):
        model.train()
        losses = []
        for xb, yb in batches(X, y, train_idx, batch_size, True, generator):
            opt.zero_grad()
            loss = loss_fn(model(xb).flatten(), yb.squeeze(-1))
            loss.backward()
            opt.step()
            losses.append(loss.item())
        model.eval()
        with torch.no_grad():
            val = [loss_fn(model(xb).flatten(), yb.squeeze(-1)).item()
                   for xb, yb in batches(X, y, val_idx, batch_size, False)]
        history["train_loss"].append(float(np.mean(losses)))
        history["val_loss"].append(float(np.mean(val)))
        stopper(history["val_loss"][-1], model)
        if stopper.stop:
            break
    return model, history


def predict(model, X, batch_size=256):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(X[i:i + batch_size]).flatten().cpu() for i in range(0, len(X), batch_size)]).numpy()


def integrated_gradients(model, X, device, batch_size=256, n_steps=50):
    model.eval()
    ig = IntegratedGradients(model)
    out = []
    for i in range(0, len(X), batch_size):
        xb = X[i:i + batch_size].to(device).unsqueeze(1).requires_grad_(True)
        out.append(ig.attribute(xb, n_steps=n_steps).squeeze(1).detach().cpu().numpy())
    return np.vstack(out)


def read_ids(path):
    return pd.read_csv(path, usecols=[0]).iloc[:, 0].astype(str).str.strip().tolist()


def run_gene(gene, a, device):
    path = a.activity_dir / a.pattern.format(gene=gene)
    df = pd.read_csv(path, sep=r"\s+", header=0, index_col=0)
    df.index = df.index.astype(str).str.strip()
    df = np.log2(df.astype(np.float32) + 1.0)
    target = df["Expression"]
    X = df.drop(columns=[c for c in df.columns if str(c).startswith("Expression")])
    bins = X.columns.tolist()

    train_ids, test_ids = read_ids(a.train_ids), read_ids(a.test_ids)
    scaler = MinMaxScaler()
    y_train = scaler.fit_transform(target.loc[train_ids].to_frame()).astype(np.float32)
    X_train = torch.tensor(X.loc[train_ids].values, dtype=torch.float32, device=device)
    y_train = torch.tensor(y_train, device=device)
    X_test = torch.tensor(X.loc[test_ids].values, dtype=torch.float32, device=device)
    obs = target.loc[test_ids].to_numpy()

    runs, best = [], {"val_loss": np.inf}
    for arch, cls in ARCHITECTURES.items():
        n_valid, seed = 0, 0
        while n_valid < a.models_per_arch and seed < a.max_seeds:
            set_seed(seed)
            gen = torch.Generator().manual_seed(seed)
            perm = torch.randperm(len(X_train), generator=gen)
            n_val = int(len(X_train) * a.val_fraction)
            train_idx, val_idx = perm[:len(X_train) - n_val].to(device), perm[len(X_train) - n_val:].to(device)

            model = cls(input_size=len(bins)).to(device)
            model, hist = train(model, X_train, y_train, train_idx, val_idx, a.epochs, a.batch_size,
                                a.patience, a.lr, gen)
            val_loss = min(hist["val_loss"])  # best epoch (the weights are restored to that epoch)
            pred = scaler.inverse_transform(predict(model, X_test).reshape(-1, 1)).ravel()
            seed += 1
            if np.isnan(pred).any() or np.std(pred) == 0 or np.std(obs) == 0:
                continue  # constant or undefined prediction: not a valid model
            with np.errstate(all="ignore"):
                r = float(np.corrcoef(pred, obs)[0, 1])
            if not np.isfinite(r):
                continue
            n_valid += 1
            mse = float(mean_squared_error(obs, pred))
            runs.append({"gene": gene, "architecture": arch, "seed": seed - 1, "val_loss": val_loss,
                         "test_correlation": r, "test_mse": mse, "n_epochs": len(hist["val_loss"])})
            if val_loss < best["val_loss"]:
                best = {"val_loss": val_loss, "architecture": arch, "seed": seed - 1, "history": hist,
                        "state_dict": {k: v.cpu().clone() for k, v in model.state_dict().items()},
                        "pred": pred, "obs": obs, "r": r, "mse": mse}

    (a.out / "runs").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(runs).to_csv(a.out / "runs" / f"{gene}_runs.csv", index=False)
    if not np.isfinite(best["val_loss"]):
        print(f"[{gene}] no valid model", flush=True)
        return

    gdir = a.out / gene
    gdir.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": best["state_dict"],
                "model_config": {"architecture": best["architecture"], "input_size": len(bins), "seed": best["seed"]},
                "scaler_y": scaler, "region_names": bins, "training_history": best["history"]},
               gdir / f"{gene}_best_model.pth")
    pd.DataFrame({"sample": test_ids, "observed": best["obs"], "predicted": best["pred"]}).to_csv(
        gdir / f"{gene}_test_predictions.csv", index=False)

    model = ARCHITECTURES[best["architecture"]](input_size=len(bins)).to(device)
    model.load_state_dict(best["state_dict"])
    attr = integrated_gradients(model, torch.tensor(X.values, dtype=torch.float32), device, n_steps=a.ig_steps)
    pd.DataFrame(attr, index=X.index, columns=bins).to_csv(gdir / f"{gene}_full_explainability_R.csv")

    with open(gdir / f"{gene}_summary.json", "w") as f:
        json.dump({"gene": gene, "architecture": best["architecture"], "seed": best["seed"],
                   "val_loss": best["val_loss"], "test_correlation": best["r"], "test_mse": best["mse"],
                   "n_samples": len(X), "n_bins": len(bins)}, f, indent=2)
    print(f"[{gene}] {best['architecture']} seed {best['seed']}: r = {best['r']:.3f}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--genes", type=Path, required=True, help="gene IDs, one per line")
    p.add_argument("--activity-dir", type=Path, required=True)
    p.add_argument("--pattern", default="{gene}_w1MB_100bs_BinnedActivity.txt.gz")
    p.add_argument("--train-ids", type=Path, required=True, help="CSV, first column = training sample IDs")
    p.add_argument("--test-ids", type=Path, required=True, help="CSV, first column = test sample IDs")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--models-per-arch", type=int, default=5)
    p.add_argument("--max-seeds", type=int, default=30)
    p.add_argument("--val-fraction", type=float, default=0.2)
    p.add_argument("--epochs", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--ig-steps", type=int, default=50)
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    genes = [l.split()[0] for l in open(a.genes) if l.strip()]
    print(f"{len(genes)} genes, device {device}", flush=True)
    for g in genes:
        if not a.overwrite and (a.out / g / f"{g}_full_explainability_R.csv").exists():
            continue
        try:
            run_gene(g, a, device)
        except Exception as e:
            print(f"[{g}] failed: {e}", flush=True)


if __name__ == "__main__":
    main()
