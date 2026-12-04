"""RQ2 LSTM autoencoder: python lstm_autoencoder.py <inputs.npz> <results.json>"""
import json
import sys

import numpy as np
import torch
import torch.nn as nn

torch.manual_seed(0)
np.random.seed(0)
data = np.load(sys.argv[1])
seq, static, y = data["seq"], data["static"], data["y"]
fit, val = data["fit"], data["val"]   # training trips, split into fitting and validation rows

# Standardise with fitting-row statistics only; missing values become 0, i.e. the mean
mu, sd = np.nanmean(seq[fit], axis=(0, 1)), np.nanstd(seq[fit], axis=(0, 1))
s_mu, s_sd = np.nanmean(static[fit], axis=0), np.nanstd(static[fit], axis=0)
as_tensor = lambda a: torch.tensor(np.nan_to_num(a), dtype=torch.float32)
X, S, Y = as_tensor((seq - mu) / sd), as_tensor((static - s_mu) / s_sd), torch.tensor(y, dtype=torch.float32)


class LSTMAutoencoder(nn.Module):
    def __init__(self, n_signals, n_static, code_size, hidden=32):
        super().__init__()
        self.encoder = nn.LSTM(n_signals, hidden, batch_first=True)
        self.to_code = nn.Linear(hidden, code_size)
        self.decoder = nn.LSTM(code_size, hidden, batch_first=True)
        self.to_signals = nn.Linear(hidden, n_signals)
        self.head = nn.Sequential(nn.Linear(code_size + n_static, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x, s):
        _, (h, _) = self.encoder(x)
        code = self.to_code(h[-1])                                   # 5 minutes -> small code
        rebuilt = self.to_signals(self.decoder(code.unsqueeze(1).repeat(1, x.shape[1], 1))[0])
        return self.head(torch.cat([code, s], dim=1)).squeeze(1), rebuilt


def train(code_size, recon_weight, epochs=40, patience=8):
    torch.manual_seed(0)
    model = LSTMAutoencoder(X.shape[2], S.shape[1], code_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    shuffler = np.random.default_rng(0)   # same batches for every run, so results are reproducible
    fit_idx, history, best = np.flatnonzero(fit), [], (np.inf, None, 0)
    for epoch in range(1, epochs + 1):
        model.train()
        for batch in torch.from_numpy(shuffler.permutation(fit_idx)).split(128):
            pred, rebuilt = model(X[batch], S[batch])
            loss = nn.functional.l1_loss(pred, Y[batch]) + recon_weight * nn.functional.mse_loss(rebuilt, X[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            pred = model(X, S)[0].numpy()
        history.append({"epoch": epoch, "train_mae": float(np.abs(pred[fit] - y[fit]).mean()),
                        "val_mae": float(np.abs(pred[val] - y[val]).mean())})
        if history[-1]["val_mae"] < best[0]:
            best = (history[-1]["val_mae"], {k: v.clone() for k, v in model.state_dict().items()}, epoch)
        elif epoch - best[2] >= patience:   # early stopping
            break
    model.load_state_dict(best[1])
    return model, best, history


grid = []
for code_size in [4, 8, 16]:
    for recon_weight in [0.0, 0.2, 0.5, 1.0]:   # 0.0 = plain LSTM (no decoder), kept only for comparison
        _, best, history = train(code_size, recon_weight)
        grid.append({"code_size": code_size, "recon_weight": recon_weight, "best_epoch": best[2], "val_mae": best[0]})
        print(grid[-1], flush=True)

chosen = min((g for g in grid if g["recon_weight"] > 0), key=lambda g: g["val_mae"])
model, best, history = train(chosen["code_size"], chosen["recon_weight"])
with torch.no_grad():
    predictions = model(X, S)[0].numpy()
json.dump({"grid": grid, "chosen": chosen, "history": history, "pred": predictions.tolist()}, open(sys.argv[2], "w"))
