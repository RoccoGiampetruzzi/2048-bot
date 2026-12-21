"""Academic-style benchmark visualization comparing MCTS and N-Tuple Network agents."""

import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def load_benchmark_entries(data_dir: Path = Path("benchmark_data")) -> list[dict]:
    """Load MCTS and N-Tuple benchmark arrays from benchmark_data/mcts and benchmark_data/ntuple."""
    entries = []

    mcts_root = data_dir / "mcts"
    if mcts_root.exists():
        mcts_dirs = sorted(
            [d for d in mcts_root.iterdir() if d.is_dir() and (d / "results_MCTS.npy").exists()],
            key=lambda p: tuple(int(x) for x in p.name.split("_")),
        )
        for d in mcts_dirs:
            iters, depth = d.name.split("_")
            entries.append(
                {
                    "family": "MCTS",
                    "label": f"MCTS ({iters}x{depth})",
                    "scores": np.load(d / "results_MCTS.npy"),
                    "runtimes": np.load(d / "runtimes_MCTS.npy"),
                    "max_exp": np.load(d / "max_MCTS.npy"),
                }
            )

    ntuple_root = data_dir / "ntuple"
    if ntuple_root.exists():
        ntuple_dirs = sorted(
            [d for d in ntuple_root.iterdir() if d.is_dir() and (d / "results_NTuple.npy").exists()],
            key=lambda p: int("".join(ch for ch in p.name if ch.isdigit()) or 0),
        )
        for d in ntuple_dirs:
            entries.append(
                {
                    "family": "N-Tuple",
                    "label": f"N-Tuple ({d.name})",
                    "scores": np.load(d / "results_NTuple.npy"),
                    "runtimes": np.load(d / "runtimes_NTuple.npy"),
                    "max_exp": np.load(d / "max_NTuple.npy"),
                }
            )

    return entries


def _style_axis(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.45)
    ax.set_axisbelow(True)


def plot_benchmarks(data_dir: Path = Path("benchmark_data"), save_path: Path | None = None) -> None:
    """Generate a 3-panel publication-style comparison figure."""
    entries = load_benchmark_entries(data_dir)
    if not entries:
        print(f"No benchmark data found in {data_dir}")
        return

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
        }
    )

    labels = [e["label"] for e in entries]
    mean_scores = np.array([np.mean(e["scores"]) for e in entries])
    std_scores = np.array([np.std(e["scores"]) for e in entries])
    mean_times = np.array([np.mean(e["runtimes"]) for e in entries])
    palette = {"MCTS": "#3B6998", "N-Tuple": "#2A9D8F"}
    colors = [palette[e["family"]] for e in entries]

    fig = plt.figure(figsize=(15, 9), dpi=130)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], hspace=0.48, wspace=0.25)

    # Panel A: Mean Score +/- Std Dev (horizontal bars)
    ax1 = fig.add_subplot(gs[0, 0])
    y_pos = np.arange(len(labels))
    ax1.barh(
        y_pos,
        mean_scores,
        xerr=std_scores,
        color=colors,
        edgecolor="#222222",
        linewidth=0.6,
        capsize=3,
        error_kw={"ecolor": "#444444", "elinewidth": 1.0},
    )
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels)
    ax1.invert_yaxis()
    ax1.set_xlabel("Final Game Score (Mean ± SD)")
    ax1.set_title("(a) Mean Performance Across 50 Games")
    _style_axis(ax1)
    for y, val, sd in zip(y_pos, mean_scores, std_scores):
        ax1.text(val + sd + 350, y, f"{val:,.0f}", va="center", fontsize=8.5, color="#222222")
    ax1.set_xlim(0, max(mean_scores + std_scores) * 1.18)

    # Panel B: Score vs. Runtime Trade-off (log-scale x)
    ax2 = fig.add_subplot(gs[0, 1])
    for fam, marker in [("MCTS", "o"), ("N-Tuple", "D")]:
        fam_idx = [i for i, e in enumerate(entries) if e["family"] == fam]
        if not fam_idx:
            continue
        ax2.scatter(
            mean_times[fam_idx],
            mean_scores[fam_idx],
            s=85,
            c=palette[fam],
            marker=marker,
            edgecolors="#222222",
            linewidth=0.8,
            label=fam,
            zorder=3,
        )
    offsets = {
        "(20x5)": (-36, -12),
        "(20x10)": (-18, 8),
        "(50x5)": (6, 6),
        "(50x10)": (-18, -13),
        "(100x5)": (6, 6),
    }
    for i, lbl in enumerate(labels):
        short = lbl.replace("MCTS ", "").replace("N-Tuple ", "")
        xytext = offsets.get(short, (6, 4))
        ax2.annotate(
            short,
            (mean_times[i], mean_scores[i]),
            textcoords="offset points",
            xytext=xytext,
            fontsize=8,
            color="#333333",
        )
    ax2.set_xscale("log")
    ax2.set_xlabel("Mean Runtime per Game [s] (log scale)")
    ax2.set_ylabel("Mean Final Score")
    ax2.set_title("(b) Accuracy–Latency Trade-off")
    ax2.legend(frameon=True, facecolor="white", edgecolor="#CCCCCC")
    _style_axis(ax2)

    # Panel C: Max Tile Reached Distribution (100% stacked bar)
    ax3 = fig.add_subplot(gs[1, :])
    tile_bins = [
        ("<= 256", lambda exp: exp <= 8, "#CBD5E1"),
        ("512", lambda exp: exp == 9, "#93C5FD"),
        ("1024", lambda exp: exp == 10, "#3B82F6"),
        ("2048+", lambda exp: exp >= 11, "#F59E0B"),
    ]
    x_pos = np.arange(len(labels))
    bottom = np.zeros(len(labels))
    for bin_label, pred, color in tile_bins:
        pcts = np.array([100.0 * np.mean(pred(e["max_exp"])) for e in entries])
        ax3.bar(
            x_pos,
            pcts,
            bottom=bottom,
            width=0.62,
            color=color,
            edgecolor="#222222",
            linewidth=0.5,
            label=bin_label,
        )
        for x, p, b in zip(x_pos, pcts, bottom):
            if p >= 8:
                ax3.text(x, b + p / 2, f"{p:.0f}%", ha="center", va="center", fontsize=8, color="#111111")
        bottom += pcts

    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(labels, rotation=20, ha="right")
    ax3.set_ylabel("Percentage of Games (%)")
    ax3.set_ylim(0, 102)
    ax3.set_title("(c) Maximum Tile Reached Distribution", pad=44)
    ax3.legend(
        title="Max Tile",
        ncol=4,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
    )
    _style_axis(ax3)

    fig.suptitle(
        "2048-Bot Benchmark Comparison: Expectimax MCTS vs. N-Tuple TD Learning",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
        print(f"Saved figure to {save_path}")
    else:
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot 2048-Bot benchmark comparison.")
    parser.add_argument("--data-dir", type=Path, default=Path("benchmark_data"))
    parser.add_argument("--save", type=Path, default=None, help="Optional path to save the figure.")
    args = parser.parse_args()
    plot_benchmarks(data_dir=args.data_dir, save_path=args.save)
