"""Train a method on every complete season and save it for optimize_lineup.py.

    python -m training.train_live --method transformer    # data/checkpoints/nn_live_<scoring>.pt
    python -m training.train_live --method lgbm           # data/checkpoints/gbm_live_<scoring>.txt

The method name takes the same options as in evaluation/backtest.py (for example
"transformer seeds=0,1,2"); choose the design there first.
"""

import argparse

from predictor import LIVE_PREDICTORS, get_predictor
from predictor.features import Dataset
from sources.fantasy_points import DEFAULT_SYSTEM, SYSTEMS

LAST_COMPLETE_SEASON = "2025-26"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--method", default="transformer",
                        help=f"One of {', '.join(LIVE_PREDICTORS)}, with options.")
    parser.add_argument("--scoring", default=DEFAULT_SYSTEM, choices=sorted(SYSTEMS))
    parser.add_argument("--last-season", default=LAST_COMPLETE_SEASON)
    parser.add_argument("--rebuild", action="store_true", help="Recompute the cached rows.")
    parser.add_argument("--device", default="cpu", choices=["cpu", "auto", "cuda"],
                        help="Training device (transformer only): cpu (default), auto (GPU when "
                             "available), or cuda (GPU required).")
    args = parser.parse_args()
    if args.method.split()[0] not in LIVE_PREDICTORS:
        parser.error(f"--method must be one of {', '.join(LIVE_PREDICTORS)}")
    if args.method.split()[0] == "transformer":
        from predictor.transformer import set_device
        set_device(args.device)
    predictor = get_predictor(args.method)
    predictor.save_live(Dataset(args.last_season, args.scoring, rebuild=args.rebuild))


if __name__ == "__main__":
    main()
