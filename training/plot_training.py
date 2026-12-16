"""Plot transformer training progress from one or more logs (data/nn_dev_*.txt).

Each log is one variant, trained with per-epoch validation ("monitor"), e.g.
    python -m evaluation.backtest --seasons 2022-23 --methods "transformer monitor" > data/nn_dev_X.txt
Safe to run while training is still going: it plots whatever epochs are logged so far,
averaging each epoch over the seeds that have reached it.

    python -m training.plot_training
    python -m training.plot_training --logs data/nn_dev_default.txt data/nn_dev_direct.txt
"""

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Reference palette (dataviz skill), light mode; categorical slots in fixed order.
SURFACE, TEXT, TEXT_2, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]

VARIANT = re.compile(r"^Variant: (.+?)\s+seeds")
RUN = re.compile(r"^Run .*, seed (\d+):")
EPOCH = re.compile(
    r"epoch (\d+): train RMSE ([\d.]+)\s+val RMSE ([\d.]+) \(baseline ([\d.]+)\)"
    r"\s+val week MAE ([\d.]+) \(baseline ([\d.]+)\)"
)


def parse(path: Path) -> tuple[str, dict[int, list[dict]], bool]:
    """(variant label, {seed: [epoch dicts]}, finished)."""
    label, seeds, seed = path.stem, {}, None
    text = path.read_text(errors="replace")
    for line in text.splitlines():
        if m := VARIANT.search(line):
            label = m.group(1)
        elif m := RUN.search(line):
            seed = int(m.group(1))
            seeds[seed] = []
        elif seed is not None and (m := EPOCH.search(line)):
            train, val, base, week, base_week = map(float, m.group(2, 3, 4, 5, 6))
            seeds[seed].append({"train": train, "rmse": val - base, "week": week - base_week})
    return label, seeds, "Dev summary" in text


def mean_curve(seeds: dict[int, list[dict]], key: str) -> list[float]:
    n = max((len(h) for h in seeds.values()), default=0)
    out = []
    for e in range(n):
        vals = [h[e][key] for h in seeds.values() if len(h) > e]
        out.append(sum(vals) / len(vals))
    return out


def style(ax, title: str, ylabel: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", fontsize=11, color=TEXT, pad=10)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9, length=0)
    ax.set_xlabel("fine-tuning epoch", color=TEXT_2, fontsize=9)
    ax.set_ylabel(ylabel, color=TEXT_2, fontsize=9)


def zero_line(ax, text: str) -> None:
    ax.axhline(0, color=TEXT_2, linewidth=1.5, linestyle=(0, (6, 4)), zorder=1)
    ax.annotate(text, (0, 0), xycoords=("axes fraction", "data"), xytext=(4, 4),
                textcoords="offset points", fontsize=8, color=TEXT_2)


def plot(variants, out: Path) -> None:
    panels = [
        ("week", "Validation rest-of-week MAE vs best formula",
         "MAE difference (pts per player-week)", True),
        ("rmse", "Validation per-game RMSE vs best formula", "RMSE difference (pts)", True),
        ("train", "Training per-game RMSE", "RMSE (pts)", False),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), facecolor=SURFACE)
    n_max = 1
    for ax, (key, title, ylabel, relative) in zip(axes, panels):
        style(ax, title, ylabel)
        if relative:
            zero_line(ax, "best formula (below = better)")
        for i, (label, seeds, _) in enumerate(variants):
            ys = mean_curve(seeds, key)
            if not ys:
                continue
            xs = list(range(1, len(ys) + 1))
            n_max = max(n_max, len(ys))
            ax.plot(xs, ys, color=SERIES[i % len(SERIES)], linewidth=2, marker="o",
                    markersize=6, markeredgecolor=SURFACE, markeredgewidth=1.5,
                    solid_capstyle="round", label=f"{label} ({len(seeds)} seed(s))")
    for ax in axes:
        ax.set_xticks(range(1, n_max + 1))
        ax.set_xlim(0.7, n_max + 0.3)
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=min(len(handles), 4), frameon=False,
                   fontsize=9, labelcolor=TEXT, bbox_to_anchor=(0.5, 0.0))
    done = sum(v[2] for v in variants)
    fig.suptitle(f"Transformer dev stage: train 2015-16..2021-22, validate 2022-23  -  "
                 f"{done}/{len(variants)} variant(s) finished", x=0.01, ha="left",
                 fontsize=13, color=TEXT)
    fig.tight_layout(rect=(0, 0.1, 1, 0.94))
    fig.savefig(out, dpi=110, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--logs", nargs="+", default=None,
                        help="Dev logs, one per variant (default: data/nn_dev_*.txt by name).")
    parser.add_argument("--out", default="data/training_progress.png")
    args = parser.parse_args()
    paths = [Path(p) for p in args.logs] if args.logs else sorted(Path("data").glob("nn_dev_*.txt"))
    variants = [parse(p) for p in paths]
    plot(variants, Path(args.out))
    for label, seeds, done in variants:
        week = mean_curve(seeds, "week")
        best = f"best week MAE diff {min(week):+.3f} at epoch {week.index(min(week)) + 1}" if week else "no epochs yet"
        print(f"{label:35s} {'done' if done else 'running':8s} {best}")


if __name__ == "__main__":
    main()
