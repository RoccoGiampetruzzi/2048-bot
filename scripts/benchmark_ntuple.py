"""Benchmark runner for NTupleNetBot across multiple games."""

import argparse
from pathlib import Path
import sys
import time
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.bots.ntuple import NTupleNetBot, load_agent
from src.game import Game2048


def run_benchmark(
    n_games: int = 50,
    checkpoint: str = "checkpoints/ntuple_best_8006games.pkl",
    save: bool = True,
) -> None:
    ckpt_path = Path(checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    trained_games, bot = load_agent(ckpt_path)
    results, max_exponents, runtimes = [], [], []

    for _ in tqdm(range(n_games), desc=f"NTuple ({trained_games} games trained)"):
        start = time.time()
        game = Game2048()

        while not game.game_over_check():
            move = bot.next_move(game)
            if move is None:
                break
            game.step(move)

        runtimes.append(time.time() - start)
        results.append(game.score)
        max_exponents.append(game.max_tile)

    if save:
        out_dir = Path("benchmark_data") / "ntuple" / f"{trained_games}games"
        out_dir.mkdir(parents=True, exist_ok=True)
        np.save(out_dir / "runtimes_NTuple.npy", np.array(runtimes))
        np.save(out_dir / "results_NTuple.npy", np.array(results))
        np.save(out_dir / "max_NTuple.npy", np.array(max_exponents))

    print(f"Mean Runtime : {np.mean(runtimes):.4f}s")
    print(f"Mean Score   : {np.mean(results):.0f}")
    print(f"Best Score   : {np.max(results)}")
    print(f"Max Tile     : {2 ** int(np.max(max_exponents))}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark NTupleNetBot.")
    parser.add_argument("--games", type=int, default=50)
    parser.add_argument("--checkpoint", type=str, default="checkpoints/ntuple_best_8006games.pkl")
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()

    run_benchmark(args.games, args.checkpoint, save=not args.no_save)
