"""The M3 model: an MLP over [Morgan fingerprint | ESM-2 embedding] -> pKd.

A multi-layer perceptron is the simplest neural network worth the name: the
input vector is multiplied by a matrix, passed through a non-linearity, and
repeated, until a final layer produces one number. It can represent
interactions between drug features and protein features that the M2 baselines
structurally cannot - nearest-neighbour can only copy from similar pairs, and
the entity means cannot express "this drug binds THIS protein tightly" at all.

Design choices and why:

  * The two feature blocks are standardised separately before concatenation.
    Fingerprint bits are 0/1 and ESM-2 dimensions are unbounded reals; without
    scaling the protein block dominates the first layer purely by magnitude.
    Statistics come from the TRAINING split only - computing them over the
    whole dataset would leak test information into training.
  * Early stopping on validation RMSE, restoring the best weights. The stopping
    point is a hyperparameter like any other, and it must not be chosen on test.
  * Adam, because it needs less learning-rate tuning than plain SGD, which
    matters when the tuning budget is one split's validation set.
  * No GPU anywhere, by constraint. Sizes are chosen so a run takes seconds.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class TrainingResult:
    """What happened during one fit, so the log can report it rather than guess."""

    best_epoch: int
    best_valid_rmse: float
    epochs_run: int
    stopped_early: bool
    history: list[float] = field(default_factory=list)


@dataclass
class MLPRegressor:
    """An MLP on concatenated drug and protein features.

    hidden: layer widths. dropout: fraction of units zeroed during training, a
    standard guard against memorising the training set.
    """

    hidden: tuple[int, ...] = (256, 64)
    dropout: float = 0.1
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    batch_size: int = 256
    max_epochs: int = 100
    patience: int = 8
    seed: int = 0

    def __post_init__(self) -> None:
        self.result_: TrainingResult | None = None
        self._model = None
        self._mu = None
        self._sigma = None

    # -- feature scaling ----------------------------------------------------

    def _fit_scaler(self, x: np.ndarray, drug_dim: int) -> None:
        """Standardise the two blocks separately, using training rows only."""
        self._drug_dim = drug_dim
        mu = x.mean(axis=0)
        sigma = x.std(axis=0)
        sigma[sigma < 1e-6] = 1.0  # constant columns carry no information
        self._mu, self._sigma = mu, sigma

    def _scale(self, x: np.ndarray) -> np.ndarray:
        return (x - self._mu) / self._sigma

    # -- training -----------------------------------------------------------

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_valid: np.ndarray,
        y_valid: np.ndarray,
        drug_dim: int,
    ) -> "MLPRegressor":
        import torch
        from torch import nn

        if len(x_train) == 0 or len(x_valid) == 0:
            raise ValueError("fit needs a non-empty training and validation set")

        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        self._fit_scaler(x_train, drug_dim)
        xt = torch.from_numpy(self._scale(x_train).astype(np.float32))
        yt = torch.from_numpy(y_train.astype(np.float32)).unsqueeze(1)
        xv = torch.from_numpy(self._scale(x_valid).astype(np.float32))
        yv = torch.from_numpy(y_valid.astype(np.float32)).unsqueeze(1)

        layers: list[nn.Module] = []
        width = xt.shape[1]
        for size in self.hidden:
            layers += [nn.Linear(width, size), nn.ReLU(), nn.Dropout(self.dropout)]
            width = size
        layers.append(nn.Linear(width, 1))
        model = nn.Sequential(*layers)

        optimiser = torch.optim.Adam(
            model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
        )
        loss_fn = nn.MSELoss()
        generator = torch.Generator().manual_seed(self.seed)

        best_rmse, best_state, best_epoch, bad_epochs = float("inf"), None, 0, 0
        history: list[float] = []
        epoch = 0
        for epoch in range(1, self.max_epochs + 1):
            model.train()
            order = torch.randperm(len(xt), generator=generator)
            for start in range(0, len(xt), self.batch_size):
                idx = order[start : start + self.batch_size]
                optimiser.zero_grad()
                loss = loss_fn(model(xt[idx]), yt[idx])
                loss.backward()
                optimiser.step()

            model.eval()
            with torch.no_grad():
                rmse = float(torch.sqrt(loss_fn(model(xv), yv)))
            history.append(rmse)

            if rmse < best_rmse - 1e-5:
                best_rmse, best_epoch, bad_epochs = rmse, epoch, 0
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                bad_epochs += 1
                if bad_epochs >= self.patience:
                    break

        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        self._model = model
        self.result_ = TrainingResult(
            best_epoch=best_epoch,
            best_valid_rmse=best_rmse,
            epochs_run=epoch,
            stopped_early=epoch < self.max_epochs,
            history=history,
        )
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        import torch

        if self._model is None:
            raise RuntimeError("fit() must be called before predict()")
        with torch.no_grad():
            out = self._model(torch.from_numpy(self._scale(x).astype(np.float32)))
        return out.squeeze(1).numpy().astype(float)
