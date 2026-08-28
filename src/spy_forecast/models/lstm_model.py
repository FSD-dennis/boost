from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from spy_forecast.config import LSTMConfig


class LSTMRegressor(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, num_layers: int, dropout: float) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        last = out[:, -1, :]
        return self.head(last).squeeze(-1)


@dataclass
class LSTMTrainResult:
    best_val_loss: float


class LSTMModel:
    def __init__(self, cfg: LSTMConfig, input_size: int) -> None:
        self.cfg = cfg
        self.net = LSTMRegressor(
            input_size=input_size,
            hidden_size=cfg.hidden_size,
            num_layers=cfg.num_layers,
            dropout=cfg.dropout,
        )
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net.to(self.device)

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
    ) -> LSTMTrainResult:
        train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
        val_ds = TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val))

        train_loader = DataLoader(train_ds, batch_size=self.cfg.batch_size, shuffle=False)
        val_loader = DataLoader(val_ds, batch_size=self.cfg.batch_size, shuffle=False)

        optimizer = torch.optim.Adam(self.net.parameters(), lr=self.cfg.learning_rate)
        loss_fn = nn.MSELoss()

        best_val = float("inf")
        patience_count = 0
        best_state = None

        for _epoch in range(self.cfg.epochs):
            self.net.train()
            for xb, yb in train_loader:
                xb = xb.to(self.device)
                yb = yb.to(self.device)

                optimizer.zero_grad()
                pred = self.net(xb)
                loss = loss_fn(pred, yb)
                loss.backward()
                optimizer.step()

            self.net.eval()
            val_losses = []
            with torch.no_grad():
                for xb, yb in val_loader:
                    xb = xb.to(self.device)
                    yb = yb.to(self.device)
                    pred = self.net(xb)
                    val_losses.append(loss_fn(pred, yb).item())

            val_loss = float(np.mean(val_losses))
            if val_loss < best_val:
                best_val = val_loss
                patience_count = 0
                best_state = {k: v.cpu().clone() for k, v in self.net.state_dict().items()}
            else:
                patience_count += 1
                if patience_count >= self.cfg.patience:
                    break

        if best_state is not None:
            self.net.load_state_dict(best_state)

        return LSTMTrainResult(best_val_loss=best_val)

    def predict(self, X: np.ndarray) -> np.ndarray:
        self.net.eval()
        with torch.no_grad():
            xb = torch.from_numpy(X).to(self.device)
            pred = self.net(xb).cpu().numpy()
        return pred
