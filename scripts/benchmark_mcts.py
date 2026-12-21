"""Benchmark runner for MCTSBot across multiple games."""

import argparse
from pathlib import Path
import sys
import time
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.bots.mcts import MCTSBot
from src.game import Game2048


def run_benchmark(n_games: int, n_iterations: int, depth: int, save: bool = True) -> None:
    results = []
    max_exponents = []
    runtimes = []

    for _ in tqdm(range(n_games), desc=f"MCTS ({n_iterations} iters, depth {depth})"):
        start = time.time()
        bot = MCTSBot(n_iterations=n_iterations, depth=depth)
        game = Game2048()

        while not game.game_over_check():
            move = bot.next_move(game)
            game.step(move)

        runtimes.append(time.time() - start)
        results.append(game.score)
        max_exponents.append(game.max_tile)

    if save:
        out_dir = Path("benchmark_data") / "mcts" / f"{n_iterations}_{depth}"
        out_dir.mkdir(parents=True, exist_ok=True)
        np.save(out_dir / "runtimes_MCTS.npy", np.array(runtimes))
        np.save(out_dir / "results_MCTS.npy", np.array(results))
        np.save(out_dir / "max_MCTS.npy", np.array(max_exponents))

    print(f"Mean Runtime : {np.mean(runtimes):.2f}s")
    print(f"Mean Score   : {np.mean(results):.0f}")
    print(f"Best Score   : {np.max(results)}")
    print(f"Max Tile     : {2 ** int(np.max(max_exponents))}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark MCTSBot.")
    parser.add_argument("--games", type=int, default=50)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--depth", type=int, default=20)
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()

    run_benchmark(args.games, args.iterations, args.depth, save=not args.no_save)
