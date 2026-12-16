"""LightGBM model of per-game fantasy points, on the daily rows in predictor/features.py.

Two modes:
  direct    LightGBM predicts points from the features (the best formula is one feature).
  residual  LightGBM starts from the best formula's prediction and learns corrections.

Each test season's model is trained only on earlier seasons (back to TRAIN_START), with
the last training season held out to pick the number of trees. Evaluate it with
evaluation/backtest.py (method "lgbm" or "lgbm residual"); train the live model with
`python -m training.train_live --method lgbm`. LiveGBM serves it to optimize_lineup.py.
"""

from datetime import date
import json
import math

import lightgbm as lgb
import numpy as np
import pandas as pd

from predictor.base import Predictor
from predictor.features import KEY_COLS, TRAIN_START
from predictor.formulas import GameLog
from predictor.live import LiveFeatures
from sources.fantasy_points import DEFAULT_SYSTEM
from sources.nba import CHECKPOINT_DIR

PARAMS = {
    "objective": "regression",
    "learning_rate": 0.03,
    "num_leaves": 31,
    "min_data_in_leaf": 200,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "verbose": -1,
    "seed": 0,
}
MAX_ROUNDS = 3000
EARLY_STOPPING = 100

# Season-level features let the model learn "this season scores high/low", which
# doesn't carry over (2023-24 over-predicted by ~+2.7 pts/week with them in).
SEASON_LEVEL_FEATURES = ["league_ppm", "week_of_season"]


def feature_columns(df: pd.DataFrame, drop: list[str]) -> list[str]:
    return [c for c in df.columns if c not in KEY_COLS and c not in drop]


def fit_model(train: pd.DataFrame, mode: str, feats: list[str]) -> lgb.Booster:
    """Pick the number of trees by early stopping on the last season in `train`, then
    refit on all of `train`."""
    val_season = train["season"].max()
    fit, val = train[train["season"] < val_season], train[train["season"] == val_season]

    def dataset(part, ref=None):
        init = part["baseline"].to_numpy() if mode == "residual" else None
        return lgb.Dataset(part[feats], part["points"], init_score=init, reference=ref)

    dfit = dataset(fit)
    model = lgb.train(
        PARAMS, dfit, MAX_ROUNDS, valid_sets=[dataset(val, dfit)],
        callbacks=[lgb.early_stopping(EARLY_STOPPING, verbose=False)],
    )
    # Refit on every training season, including the validation one.
    return lgb.train(PARAMS, dataset(train), model.best_iteration)



def live_model_path(scoring: str):
    return CHECKPOINT_DIR / f"gbm_live_{scoring}.txt"


class LGBMPredictor(Predictor):
    trainable = True

    def __init__(self, name: str, mode: str = "direct", drop: list[str] | None = None):
        self.name, self.mode = name, mode
        self.drop = SEASON_LEVEL_FEATURES if drop is None else drop
        self.model = None

    @classmethod
    def from_name(cls, name: str) -> "LGBMPredictor":
        opts = name.split()[1:]
        if opts not in ([], ["direct"], ["residual"]):
            raise ValueError(f"Unknown LightGBM variant '{name}': use 'lgbm' or 'lgbm residual'")
        return cls(name, opts[0] if opts else "direct")

    def _train(self, data, rows: pd.DataFrame) -> lgb.Booster:
        self.feats = feature_columns(data.rows, self.drop)
        return fit_model(rows, self.mode, self.feats)

    def fit(self, data, season: str) -> None:
        rows = data.rows[(data.rows["season"] < season) & (data.rows["season"] >= TRAIN_START)]
        self.model = self._train(data, rows)
        print(f"  {self.name}: trained on {rows['season'].min()}..{rows['season'].max()}, "
              f"{self.model.current_iteration()} trees", flush=True)

    def predict(self, data, season: str) -> np.ndarray:
        test = data.season_rows(season)
        pred = self.model.predict(test[self.feats])
        if self.mode == "residual":
            pred = pred + test["baseline"].to_numpy()
        return pred

    def save_live(self, data) -> None:
        """Same recipe as the walk-forward models, on every season in `data`."""
        df = data.rows
        model = self._train(data, df)
        path = live_model_path(data.scoring)
        model.save_model(str(path))
        meta = {"mode": self.mode, "scoring": data.scoring,
                "seasons": [df["season"].min(), df["season"].max()],
                "trees": model.current_iteration(), "dropped": self.drop}
        path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
        print(f"Saved live model ({meta['trees']} trees, trained {meta['seasons'][0]}.."
              f"{meta['seasons'][1]}) to {path}")


class LiveGBM(LiveFeatures):
    """Per-game LightGBM predictions for ESPN players over the matchup window."""

    def __init__(self, espn_year: int, today: date | None = None, scoring: str = DEFAULT_SYSTEM):
        path = live_model_path(scoring)
        if not path.exists():
            raise FileNotFoundError(
                f"{path.name} not found; train it with `python -m training.train_live --method lgbm`."
            )
        self.model = lgb.Booster(model_file=str(path))
        meta_path = path.with_suffix(".json")
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        self.mode = meta.get("mode", "direct")
        self.features = self.model.feature_name()
        super().__init__(espn_year, today, scoring)

    def predict(
        self, raw_players: list, espn_logs: dict[int, GameLog], dates: list[date]
    ) -> dict[int, dict[date, float]]:
        """ESPN player id -> {date: predicted fantasy points} for each game in `dates`."""
        rows, keys, scale_inputs = self.build_rows(raw_players, espn_logs, dates)
        if not rows:
            return {}
        frame = pd.DataFrame(rows)
        for col in self.features:
            if col not in frame:
                frame[col] = math.nan
        preds = self.model.predict(frame[self.features].astype(float))
        if self.mode == "residual":
            preds = preds + [k["baseline"] for k in keys]
        return self.finish(keys, preds, scale_inputs)
