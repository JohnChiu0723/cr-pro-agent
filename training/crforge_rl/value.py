"""Train a win/draw/loss value head on base games, not on forked rollouts."""

import argparse
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


FEATURE_DIM = 24
CHECKPOINT_VERSION = 1
ROOT = Path(__file__).resolve().parents[2]


class ValueNet(nn.Module):
    """Predict a scalar per feature row, with train-set normalization built in."""

    def __init__(self):
        super().__init__()
        self.register_buffer("feature_mean", torch.zeros(FEATURE_DIM))
        self.register_buffer("feature_scale", torch.ones(FEATURE_DIM))
        self.net = nn.Sequential(
            nn.Linear(FEATURE_DIM, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1),
        )

    def forward(self, features):
        x = (features.float() - self.feature_mean) / self.feature_scale
        return self.net(x).squeeze(-1)


def iter_shards(data_dirs):
    """Yield each unique finalized shard as (resolved Path, CPU-loaded dict)."""
    sources = set()
    for directory in data_dirs:
        directory = Path(directory).resolve()
        if not directory.is_dir():
            raise ValueError(f"not a shard directory: {directory}")
        sources.update(p.resolve() for p in directory.glob("worker-*.pt") if p.is_file())
    for source in sorted(sources):
        data = torch.load(source, map_location="cpu", weights_only=True)
        if not isinstance(data, dict):
            raise ValueError(f"expected a shard dict: {source}")
        yield source, data


def _rows(games):
    features, targets = [], []
    for game in games:
        x = torch.as_tensor(game["features"], dtype=torch.float32, device="cpu").detach()
        y = torch.as_tensor(game["result"], dtype=torch.float32, device="cpu").detach()
        if x.ndim != 3 or x.shape[0] != 2 or x.shape[1] == 0 or x.shape[2] != FEATURE_DIM:
            raise ValueError(f"expected nonempty base game features [2, T, {FEATURE_DIM}]")
        if y.shape != (2,) or not torch.isin(y, y.new_tensor([-1., 0., 1.])).all():
            raise ValueError("expected two seat results in {-1, 0, 1}")
        if game.get("opponent_style", "self") != "self":
            # The styled seat shows how the style scores, not how our policy does.
            x, y = x[game["seat"]:game["seat"] + 1], y[game["seat"]:game["seat"] + 1]
        features.append(x.reshape(-1, FEATURE_DIM))
        targets.append(y.repeat_interleave(x.shape[1]))
    x, y = torch.cat(features), torch.cat(targets)
    if not torch.isfinite(x).all():
        raise ValueError("non-finite features in valid base games")
    return x, y


def fit_value(base_games, *, device="cpu", seed=0, max_epochs=60, patience=8,
              batch_size=1024, lr=1e-3, weight_decay=1e-2):
    """Return the eval-mode model with lowest MSE on a seeded 10% game holdout.

    Each input record is a single game from a unique source occurrence. Invalid
    or unfinished games are excluded; every snapshot of either seat inherits
    that seat's terminal outcome and stays on the same side of the split.
    """
    if min(max_epochs, patience, batch_size) < 1:
        raise ValueError("max_epochs, patience and batch_size must be positive")
    games = [game for game in base_games if game["valid"]]
    if len(games) < 2:
        raise ValueError("need at least two valid base games to fit and validate")

    rng = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(games), generator=rng).tolist()
    val_count = max(1, math.ceil(len(games) / 10))
    train_ids, val_ids = order[val_count:], order[:val_count]
    print(f"value split train_games={len(train_ids)} val_games={len(val_ids)} device={device}",
          flush=True)
    train_x, train_y = _rows(games[i] for i in train_ids)
    val_x, val_y = _rows(games[i] for i in val_ids)

    # Initialize the CPU model reproducibly without perturbing caller RNGs.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = ValueNet()
    scale, mean = torch.std_mean(train_x, dim=0, unbiased=False)
    model.feature_mean.copy_(mean)
    model.feature_scale.copy_(torch.where(scale > 1e-6, scale, 1.))
    model.to(device)
    train_x, train_y = train_x.to(device), train_y.to(device)
    val_x, val_y = val_x.to(device), val_y.to(device)
    print(f"value rows train_rows={len(train_x)} val_rows={len(val_x)}", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    @torch.no_grad()
    def predict_validation():
        model.eval()
        return torch.cat([model(batch) for batch in val_x.split(batch_size)])

    best_mse, best_epoch, best_weights = math.inf, 0, None
    for epoch in range(1, max_epochs + 1):
        model.train()
        for indices in torch.randperm(len(train_x), generator=rng).split(batch_size):
            indices = indices.to(device)
            optimizer.zero_grad(set_to_none=True)
            F.mse_loss(model(train_x[indices]), train_y[indices]).backward()
            optimizer.step()
        val_mse = F.mse_loss(predict_validation(), val_y).item()
        if not math.isfinite(val_mse):
            raise FloatingPointError("non-finite value validation MSE")
        print(f"value epoch={epoch} val_mse={val_mse:.6f}", flush=True)
        if val_mse < best_mse:
            best_mse, best_epoch = val_mse, epoch
            best_weights = {key: tensor.detach().clone() for key, tensor in model.state_dict().items()}
        elif epoch - best_epoch >= patience:
            print(f"value early_stop epoch={epoch} best_epoch={best_epoch}", flush=True)
            break

    model.load_state_dict(best_weights)
    residual = val_y - predict_validation()
    target_var = val_y.var(unbiased=False).item()
    ev = 1 - residual.var(unbiased=False).item() / target_var if target_var else math.nan
    print(f"value best_epoch={best_epoch} val_mse={best_mse:.6f} "
          f"val_explained_variance={ev:.6f}", flush=True)
    return model


def _output_path(path):
    path = Path(path).resolve()
    if path.is_relative_to((ROOT / "models").resolve()):
        raise ValueError("refusing to write an experimental value checkpoint under models/")
    return path


def save_value(model, path):
    """Save model weights and normalization buffers in a weights-only checkpoint."""
    path = _output_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {key: tensor.detach().cpu() for key, tensor in model.state_dict().items()}
    torch.save({"version": CHECKPOINT_VERSION, "state_dict": state}, path)


def load_value(path, device="cpu"):
    """Load an eval-mode callable that takes unnormalized 24-D feature rows."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("version") != CHECKPOINT_VERSION:
        raise ValueError(f"unsupported value checkpoint version: {checkpoint.get('version')}")
    model = ValueNet()
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", nargs="+", type=Path, required=True, metavar="DIR")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=8)
    args = parser.parse_args(argv)

    try:
        out = _output_path(args.out)
        games = []
        for source, shard in iter_shards(args.data):
            shard_games = shard["base_games"]
            print(f"value source={source} base_games={len(shard_games)}", flush=True)
            games.extend(shard_games)
        model = fit_value(games, device=args.device, seed=args.seed,
                          max_epochs=args.max_epochs, patience=args.patience)
        save_value(model, out)
    except ValueError as error:
        parser.error(str(error))
    print(f"value saved={out}", flush=True)


if __name__ == "__main__":
    main()
