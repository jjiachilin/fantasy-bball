"""Prediction methods, all behind one interface (predictor.base.Predictor) and looked up
by name with get_predictor(name):

- formulas.py     hand-built formulas ("ewma min h=5 prior=last season k=250", ...) and
                  their per-game adjustments (" +opp", " +b2b", " +tm ...", " +vegas ...")
- lgbm.py         LightGBM on the daily feature rows ("lgbm", "lgbm residual")
- transformer.py  game-history transformer with rotation and matchup encoders
                  ("transformer", "transformer tm-positions", "transformer seeds=0,1", ...)
- "mean(A; B)"    average of two or more of the above

features.py builds the daily rows every method is evaluated on (evaluation/backtest.py)
and the learned models train on; live.py builds the same inputs for today's games.
Heavy libraries (lightgbm, torch) are imported only when their method is asked for.
"""

from predictor.base import MeanPredictor, Predictor

DEFAULT_PREDICTOR = "transformer"  # what optimize_lineup.py uses
LIVE_PREDICTORS = ["transformer", "lgbm"]  # methods with a trained live model


def get_predictor(name: str, cache: dict | None = None) -> Predictor:
    """Look up a method by name. Pass `cache` to share instances (and their training)
    between, e.g., "lgbm" and "mean(transformer; lgbm)"."""
    name = " ".join(name.split())
    if cache is not None and name in cache:
        return cache[name]
    if name.startswith("mean(") and name.endswith(")"):
        parts = [get_predictor(p, cache) for p in name[5:-1].split(";")]
        pred: Predictor = MeanPredictor(name, parts)
    elif name.split()[0] == "lgbm":
        from predictor.lgbm import LGBMPredictor

        pred = LGBMPredictor.from_name(name)
    elif name.split()[0] == "transformer":
        from predictor.transformer import TransformerPredictor

        pred = TransformerPredictor.from_name(name)
    else:
        from predictor.formulas import FormulaPredictor

        pred = FormulaPredictor.from_name(name)
    if cache is not None:
        cache[name] = pred
    return pred


def load_live(kind: str, espn_year: int):
    """The live per-game predictor for optimize_lineup.py: "transformer" or "lgbm"."""
    if kind == "lgbm":
        from predictor.lgbm import LiveGBM

        return LiveGBM(espn_year)
    if kind == "transformer":
        from predictor.transformer import LiveTransformer

        return LiveTransformer(espn_year)
    raise ValueError(f"No live model for '{kind}'. Available: {', '.join(LIVE_PREDICTORS)}")
