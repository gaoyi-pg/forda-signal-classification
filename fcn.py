"""Train the original three-block FCN or replay either neural checkpoint on FordA."""

import argparse
from pathlib import Path

import torch
from torch import nn

from compare_forda import (
    SPLIT_SEED, TRAIN_COUNT, SignalTransformer, data_file, load_forda, loader, predict, scores,
)

WEIGHTS = Path(__file__).resolve().parent / "weights"


class FCN(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        for channels in (1, 64, 64):
            layers.extend([
                nn.Conv1d(channels, 64, kernel_size=3, padding=1),
                nn.BatchNorm1d(64),
                nn.ReLU(),
            ])
        self.network = nn.Sequential(
            *layers, nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(64, 2)
        )

    def forward(self, waveform):
        return self.network(waveform.unsqueeze(1))


def fit(data_dir, checkpoint):
    if checkpoint.exists():
        raise FileExistsError(f"Choose an unused checkpoint path: {checkpoint}")
    x, y = load_forda(data_file(data_dir, "TRAIN"), 3601)
    order = torch.randperm(len(y), generator=torch.Generator().manual_seed(SPLIT_SEED)).numpy()
    train, valid = order[:TRAIN_COUNT], order[TRAIN_COUNT:]
    training = loader(x[train], y[train], 8, shuffle=True)
    validation = loader(x[valid], y[valid], 16)
    model = FCN()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    checkpoint.parent.mkdir(exist_ok=True, parents=True)
    best_loss, stale = float("inf"), 0
    for epoch in range(1, 101):
        model.train()
        for waveforms, targets in training:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(waveforms), targets)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            loss = sum(criterion(model(a), b).item() * len(b) for a, b in validation) / len(valid)
        print(f"epoch {epoch:02d}, validation loss {loss:.5f}", flush=True)
        if loss < best_loss - 0.001:
            best_loss, stale = loss, 0
            torch.save(model.state_dict(), checkpoint)
        else:
            stale += 1
            if stale >= 10:
                break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--train-to", type=Path, help="Train an FCN and save its best weights here.")
    args = parser.parse_args()
    torch.manual_seed(SPLIT_SEED)
    torch.set_num_threads(4)
    if args.train_to:
        fit(args.data_dir, args.train_to)
        models = [(FCN(), args.train_to)]
    else:
        models = [(FCN(), WEIGHTS / "fcn.pt"), (SignalTransformer(), WEIGHTS / "transformer.pt")]
    x, y = load_forda(data_file(args.data_dir, "TEST"), 1320)
    batches = loader(x, y, 128)
    for model, path in models:
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        print(path.name, scores(y, predict(model, batches)))


if __name__ == "__main__":
    main()
