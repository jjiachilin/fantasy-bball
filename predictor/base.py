"""The interface every prediction method implements, so one evaluation script
(evaluation/backtest.py) can score all of them the same way."""

import numpy as np


class Predictor:
    """Predicts each player's fantasy points for each of his upcoming games.

    Walk-forward evaluation calls, for every test season in order:
        fit(data, season)        # train on seasons before `season` only
        predict(data, season)    # per-game points, aligned with data.season_rows(season)
    `data` is a predictor.features.Dataset. Methods that don't learn (the hand-built
    formulas) ignore fit().
    """

    name: str = ""
    trainable: bool = False

    def fit(self, data, season: str) -> None:
        """Train on data.seasons before `season`."""

    def predict(self, data, season: str) -> np.ndarray:
        raise NotImplementedError

    def formula_bases(self) -> list[str]:
        """Hand-built formulas this predictor reads (computed in one shared pass)."""
        return []

    def save_live(self, data) -> None:
        """Train on every season in `data` and save the model the live optimizer loads."""
        raise NotImplementedError(f"{self.name} has no live model to train")


class MeanPredictor(Predictor):
    """Average of other predictors' per-game predictions: "mean(A; B)"."""

    def __init__(self, name: str, parts: list[Predictor]):
        self.name, self.parts = name, parts
        self.trainable = any(p.trainable for p in parts)

    def fit(self, data, season: str) -> None:
        for p in self.parts:
            p.fit(data, season)

    def predict(self, data, season: str) -> np.ndarray:
        return np.mean([p.predict(data, season) for p in self.parts], axis=0)

    def formula_bases(self) -> list[str]:
        return [b for p in self.parts for b in p.formula_bases()]
