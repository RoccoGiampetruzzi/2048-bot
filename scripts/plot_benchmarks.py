"""Visualize MCTS benchmark results stored in benchmark_data/."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def plot_benchmarks(data_dir: Path = Path("benchmark_data")) -> None:
    configs = sorted(
        [d for d in data_dir.iterdir() if d.is_dir() and (d / "max_MCTS.npy").exists()],
        key=lambda p: tuple(int(x) for x in p.name.split("_")),
    )
    if not configs:
        print(f"No benchmark data found in {data_dir}")
        return

    labels, mean_scores, mean_runtimes = [], [], []
    for cfg in configs:
        scores = np.load(cfg / "results_MCTS.npy")
        runtimes = np.load(cfg / "runtimes_MCTS.npy")
        iters, depth = cfg.name.split("_")
        labels.append(f"iter={iters}\ndepth={depth}")
        mean_scores.append(np.mean(scores))
        mean_runtimes.append(np.mean(runtimes))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.bar(labels, mean_scores, color="steelblue", edgecolor="black")
    ax1.set_title("MCTS Mean Score by Configuration")
    ax1.set_ylabel("Mean Score")
    ax1.tick_params(axis="x", labelsize=8)

    ax2.bar(labels, mean_runtimes, color="coral", edgecolor="black")
    ax2.set_title("MCTS Mean Game Runtime by Configuration")
    ax2.set_ylabel("Mean Runtime (s)")
    ax2.tick_params(axis="x", labelsize=8)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    plot_benchmarks()
