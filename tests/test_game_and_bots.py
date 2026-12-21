"""Unit tests for Game2048 engine and bots."""

from pathlib import Path
import tempfile
import unittest

from src.bots.mcts import FlatMCBot, MCTSBot
from src.bots.ntuple import NTupleNetBot, play_single_game, train_ntuple_bot
from src.config import DOWN, LEFT, RIGHT, UP
from src.game import Game2048, apply_move, get_available_moves, get_tile


class TestGame2048(unittest.TestCase):
    def test_initial_board_has_two_tiles(self):
        game = Game2048()
        non_zero = sum(1 for r in range(4) for c in range(4) if get_tile(game.board, r, c) != 0)
        self.assertEqual(non_zero, 2)

    def test_merge_left(self):
        # Row 0: [2, 2, 4, 0] -> exponents [1, 1, 2, 0] -> [2, 2, 0, 0] (score 4)
        board = (1 << 0) | (1 << 4) | (2 << 8)
        new_board, score = apply_move(board, LEFT)
        self.assertEqual(score, 4)
        self.assertEqual([get_tile(new_board, 0, c) for c in range(4)], [2, 2, 0, 0])

    def test_merge_right(self):
        board = (1 << 0) | (1 << 4) | (2 << 8)
        new_board, score = apply_move(board, RIGHT)
        self.assertEqual(score, 4)
        self.assertEqual([get_tile(new_board, 0, c) for c in range(4)], [0, 0, 2, 2])

    def test_available_moves_full_locked_board(self):
        # Alternating 2 and 4 (exp 1 and 2) in a checkerboard -> no valid moves
        board = 0
        for r in range(4):
            for c in range(4):
                exp = 1 if (r + c) % 2 == 0 else 2
                board |= exp << (4 * (r * 4 + c))
        self.assertEqual(get_available_moves(board), [])
        self.assertTrue(Game2048(board).game_over_check())


class TestBots(unittest.TestCase):
    def test_mcts_bot_returns_legal_move(self):
        game = Game2048()
        bot = MCTSBot(n_iterations=5, depth=5)
        move = bot.next_move(game)
        self.assertIn(move, game.get_available_moves())

    def test_flat_mc_bot_returns_legal_move(self):
        game = Game2048()
        bot = FlatMCBot(n_iterations=3, depth=5)
        move = bot.next_move(game)
        self.assertIn(move, game.get_available_moves())

    def test_ntuple_bot_td0_and_td_lambda(self):
        agent = NTupleNetBot()
        match_td0 = play_single_game(agent, alpha=0.05, use_td_lambda=False)
        self.assertGreater(len(match_td0.transition_records), 0)
        self.assertGreaterEqual(match_td0.max_tile, 2)

        match_tdl = play_single_game(agent, alpha=0.01, use_td_lambda=True)
        self.assertGreater(len(match_tdl.transition_records), 0)

    def test_train_ntuple_creates_timestamped_run_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            n_games, _ = train_ntuple_bot(
                steps=2,
                episodes=1,
                runs_dir=tmpdir,
                save_every=1,
            )
            self.assertEqual(n_games, 2)
            pkl_files = list(Path(tmpdir).glob("*/*.pkl"))
            self.assertEqual(len(pkl_files), 2)
            self.assertTrue(any(p.name.endswith("_2games.pkl") for p in pkl_files))


if __name__ == "__main__":
    unittest.main()
