"""Unified CLI entry point for 2048-Bot."""

import argparse
from pathlib import Path

from src.bots.mcts import FlatMCBot, MCTSBot
from src.bots.ntuple import NTupleNetBot, load_agent, train_ntuple_bot
from src.game import Game2048


DEFAULT_NTUPLE_CHECKPOINT = Path("checkpoints/ntuples_best.pkl")


def _build_bot(args):
    if args.bot == "mcts":
        return MCTSBot(n_iterations=args.iterations, depth=args.depth)
    if args.bot == "flat":
        return FlatMCBot(n_iterations=args.iterations, depth=args.depth)
    if args.bot == "ntuple":
        ckpt = Path(args.checkpoint) if args.checkpoint else DEFAULT_NTUPLE_CHECKPOINT
        if ckpt.exists():
            n_games, agent = load_agent(ckpt)
            print(f"Loaded NTupleNetBot checkpoint from {ckpt} ({n_games} games trained)")
            return agent
        print("No checkpoint found; using untrained NTupleNetBot.")
        return NTupleNetBot()
    raise ValueError(f"Unknown bot: {args.bot}")


def _watch_cli(bot) -> None:
    game = Game2048()
    while not game.game_over_check():
        move = bot.next_move(game)
        if move is None:
            break
        game.step(move)
    print(f"GAME OVER | Score: {game.score} | Moves: {game.n_moves} | Max Tile: {game.max_tile_value}")
    game.display_board()


def main() -> None:
    parser = argparse.ArgumentParser(description="2048-Bot: Play, Watch, or Train RL/MCTS agents.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Human play
    play_p = subparsers.add_parser("play", help="Play 2048 manually.")
    play_p.add_argument("--cli", action="store_true", help="Play in the terminal instead of Pygame UI.")

    # Watch bot play
    watch_p = subparsers.add_parser("watch", help="Watch a bot play 2048.")
    watch_p.add_argument("--bot", choices=["mcts", "flat", "ntuple"], default="mcts")
    watch_p.add_argument("--iterations", type=int, default=50, help="MCTS/FlatMC iterations per move.")
    watch_p.add_argument("--depth", type=int, default=20, help="Rollout depth limit.")
    watch_p.add_argument("--checkpoint", type=str, default=None, help="Path to saved NTupleNetBot .pkl.")
    watch_p.add_argument("--delay", type=int, default=50, help="Delay between moves in ms (UI mode).")
    watch_p.add_argument("--cli", action="store_true", help="Run headless in terminal instead of Pygame UI.")

    # Train N-Tuple Network
    train_p = subparsers.add_parser("train", help="Train the N-Tuple Network TD agent.")
    train_p.add_argument("--steps", type=int, default=50, help="Number of logging steps.")
    train_p.add_argument("--episodes", type=int, default=100, help="Games per step.")
    train_p.add_argument("--alpha", type=float, default=0.1, help="TD learning rate.")
    train_p.add_argument("--td-lambda", action="store_true", help="Use TD(lambda) instead of TD(0).")
    train_p.add_argument("--checkpoint", type=str, default=None, help="Resume from checkpoint .pkl.")
    train_p.add_argument("--runs-dir", type=str, default="checkpoints/runs", help="Directory for timestamped training runs.")
    train_p.add_argument("--save-every", type=int, default=10, help="Save a checkpoint every N steps.")

    args = parser.parse_args()

    if args.command == "play":
        if args.cli:
            Game2048().play_cli()
        else:
            from src.ui import run_ui

            run_ui(bot=None)
    elif args.command == "watch":
        bot = _build_bot(args)
        if args.cli:
            _watch_cli(bot)
        else:
            from src.ui import run_ui

            run_ui(bot=bot, delay_ms=args.delay)
    elif args.command == "train":
        train_ntuple_bot(
            steps=args.steps,
            episodes=args.episodes,
            alpha=args.alpha,
            use_td_lambda=args.td_lambda,
            checkpoint_path=args.checkpoint,
            runs_dir=args.runs_dir,
            save_every=args.save_every,
        )


if __name__ == "__main__":
    main()
