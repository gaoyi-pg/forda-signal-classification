"""Reproduce FordA time/frequency and Transformer baselines on a fixed split."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import sklearn
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

SPLIT_SEED = 42
TRAIN_COUNT = 2880


def data_file(directory, split):
    for extension in ("tsv", "txt"):
        candidate = directory / f"FordA_{split}.{extension}"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Expected FordA_{split}.tsv or FordA_{split}.txt in {directory}")


def load_forda(path, expected):
    table = np.loadtxt(path, dtype=np.float32)
    if table.shape != (expected, 501) or not np.isin(table[:, 0], [-1, 1]).all():
        raise ValueError(f"Unexpected FordA table: {path}, {table.shape}")
    return table[:, 1:], (table[:, 0] == 1).astype(np.int64)


def time_features(x):
    adjacent = x[:, :-1] * x[:, 1:]
    return np.column_stack(
        (
            np.ptp(x, axis=1),
            np.abs(np.diff(x, axis=1)).mean(axis=1),
            (adjacent < 0).mean(axis=1),
            adjacent.mean(axis=1),
        )
    )


def frequency_features(x):
    centered = x - x.mean(axis=1, keepdims=True)
    power = np.abs(np.fft.rfft(centered * np.hanning(x.shape[1]), axis=1))[:, 1:] ** 2
    expected_energy = power.sum(axis=1, keepdims=True)
    relative_energy = power / np.maximum(expected_energy, np.finfo(power.dtype).tiny)
    bands = np.array_split(relative_energy, 10, axis=1)
    return np.column_stack([band.sum(axis=1) for band in bands])


def scores(y, prediction):
    return {
        "correct": int(np.count_nonzero(y == prediction)),
        "total": len(y),
        "accuracy": accuracy_score(y, prediction),
        "macro_f1": f1_score(y, prediction, average="macro"),
        "confusion_matrix": confusion_matrix(y, prediction, labels=[0, 1]).tolist(),
    }


def fit_forests(x, y, train, valid):
    features = time_features(x)
    extended = np.column_stack((features, frequency_features(x)))
    params = {"n_estimators": 200, "max_depth": None, "random_state": 22, "n_jobs": 3}
    forests = {}
    for name, matrix in (("time_only", features), ("time_plus_fft", extended)):
        model = RandomForestClassifier(**params)
        model.fit(matrix[train], y[train])
        metric = scores(y[valid], model.predict(matrix[valid]))
        print(name, "validation", metric, flush=True)
        forests[name] = (model, metric)
    return forests, params


class SignalTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        width = 32
        self.project = nn.Conv1d(1, width, kernel_size=20, stride=10, padding=5)
        self.position = nn.Parameter(torch.zeros(1, 50, width))
        layer = nn.TransformerEncoderLayer(
            d_model=width, nhead=4, dim_feedforward=64, dropout=0.1,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2))

    def forward(self, waveform):
        tokens = self.project(waveform[:, None, :]).transpose(1, 2)
        encoded = self.encoder(tokens + self.position)
        return self.head(encoded.mean(dim=1))


@torch.no_grad()
def predict(model, loader):
    model.eval()
    logits = [model(waveform).argmax(dim=1) for waveform, _ in loader]
    return torch.cat(logits).numpy()


def loader(x, y, batch_size, shuffle=False):
    data = TensorDataset(torch.from_numpy(x.copy()), torch.from_numpy(y.copy()))
    return DataLoader(
        data, batch_size=batch_size, shuffle=shuffle, num_workers=0,
        generator=torch.Generator().manual_seed(SPLIT_SEED) if shuffle else None,
    )


def train_transformer(x, y, train, valid, output):
    torch.manual_seed(SPLIT_SEED)
    model = SignalTransformer()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss()
    training = loader(x[train], y[train], 64, shuffle=True)
    validation = loader(x[valid], y[valid], 128)
    best = None
    history = []
    for epoch in range(1, 19):
        model.train()
        for waveform, target in training:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(waveform), target)
            loss.backward()
            optimizer.step()
        metric = scores(y[valid], predict(model, validation))
        history.append(metric["accuracy"])
        if best is None or metric["accuracy"] > best["validation"]["accuracy"]:
            best = {"epoch": epoch, "validation": metric}
            torch.save(model.state_dict(), output)
        print(f"transformer epoch {epoch:02d}: val accuracy {metric['accuracy']:.6f}", flush=True)
    model.load_state_dict(torch.load(output, map_location="cpu", weights_only=True))
    best["params"] = sum(p.numel() for p in model.parameters())
    best["history"] = history
    return model, best


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    config_path = output / "metrics.json"
    checkpoint = output / "transformer_state.pt"
    if config_path.exists() or checkpoint.exists():
        parser.error("Use a fresh output directory to retain earlier results.")

    start = time.monotonic()
    torch.set_num_threads(4)
    development_file = data_file(args.data_dir, "TRAIN")
    x, y = load_forda(development_file, 3601)
    order = torch.randperm(len(y), generator=torch.Generator().manual_seed(SPLIT_SEED)).numpy()
    train, valid = order[:TRAIN_COUNT], order[TRAIN_COUNT:]
    forests, forest_config = fit_forests(x, y, train, valid)
    transformer, transformer_metrics = train_transformer(x, y, train, valid, checkpoint)

    # The test file is read only once all models and their parameters are frozen.
    test_file = data_file(args.data_dir, "TEST")
    x_test, y_test = load_forda(test_file, 1320)
    t = time_features(x_test)
    test_inputs = {"time_only": t, "time_plus_fft": np.column_stack((t, frequency_features(x_test)))}
    metrics = {
        "training_size": len(train),
        "validation_size": len(valid),
        "test_size": len(y_test),
        "split_seed": SPLIT_SEED,
        "sklearn": sklearn.__version__,
        "numpy": np.__version__,
        "torch": torch.__version__,
        "data_sha256": {"train": sha256(development_file), "test": sha256(test_file)},
        "forest_config": forest_config,
        "fft_features": "10 relative frequency band energies, mean removal, Hann window; DC excluded",
        "forests": {},
        "transformer": transformer_metrics,
    }
    for name, (model, validation) in forests.items():
        metrics["forests"][name] = {
            "validation": validation,
            "official_test": scores(y_test, model.predict(test_inputs[name])),
        }
    metrics["transformer"]["official_test"] = scores(y_test, predict(transformer, loader(x_test, y_test, 128)))
    metrics["transformer"]["checkpoint_sha256"] = sha256(checkpoint)
    metrics["runtime_seconds"] = round(time.monotonic() - start, 2)
    with config_path.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(metrics, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
