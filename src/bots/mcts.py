"""Monte Carlo Tree Search (MCTS) and Flat Monte Carlo bots for 2048."""

import math
import random
import numpy as np

from src.config import DEPTH, N_ITERATIONS
from src.game import Game2048, add_new_tile, apply_move, display_board, get_available_moves, get_tile


def compute_ucb(node, exploration: float = 2.0) -> float:
    """Compute Upper Confidence Bound (UCB1) for a tree node."""
    if node.parent is None:
        return math.inf
    if node.N == 0:
        return math.inf
    return node.V / node.N + exploration * math.sqrt((2 * math.log(node.parent.N)) / node.N)


class AdversaryNode:
    """Chance node representing the environment spawning a random tile."""

    def __init__(self, board: int, score: int, n_moves: int, parent=None):
        self.board = board
        self.score = score
        self.n_moves = n_moves
        self.parent = parent
        self.children = []
        self.N = 0
        self.V = 0.0


class PlayerNode:
    """Decision node representing the player choosing a move."""

    def __init__(self, board: int, score: int, n_moves: int, proba: float = 1.0, parent=None):
        self.board = board
        self.score = score
        self.n_moves = n_moves
        self.proba = proba
        self.parent = parent
        self.children = []
        self.N = 0
        self.V = 0.0


class MCTSBot:
    """Expectimax-style MCTS bot with UCB1 selection and bounded random rollouts."""

    def __init__(self, n_iterations: int = N_ITERATIONS, depth: int = DEPTH, verbose: int = 0):
        self.name = "MCTSBot"
        self.n_iterations = n_iterations
        self.depth = depth
        self.verbose = verbose
        self.root = None
        self.max_depth = 0
        self.move_cache: dict[int, list[int]] = {}
        self.apply_move_cache: dict[tuple[int, int], tuple[int, int]] = {}

    def __str__(self) -> str:
        return self.name

    def get_available_moves_cached(self, board: int) -> list[int]:
        if board not in self.move_cache:
            self.move_cache[board] = get_available_moves(board)
        return self.move_cache[board]

    def apply_move_cached(self, board: int, move: int) -> tuple[int, int]:
        key = (board, move)
        if key not in self.apply_move_cache:
            self.apply_move_cache[key] = apply_move(board, move)
        return self.apply_move_cache[key]

    def next_move(self, current_game: Game2048) -> int:
        """Select the best move from current_game using MCTS."""
        available = self.get_available_moves_cached(current_game.board)
        self.root = PlayerNode(current_game.board, current_game.score, current_game.n_moves)

        for move in available:
            new_board, move_score = self.apply_move_cached(current_game.board, move)
            new_node = AdversaryNode(
                new_board,
                current_game.score + move_score,
                current_game.n_moves + 1,
                parent=self.root,
            )
            self.root.children.append(new_node)

        scores = self._build_strategy()
        return available[int(np.argmax(scores))]

    def _build_strategy(self) -> list[float]:
        for _ in range(self.n_iterations):
            leaf = self._select()
            leaf = self._expand(leaf)
            result = self._simulate(leaf)
            self._backpropagate(leaf, result)

        if self.verbose >= 1:
            print("Results of Strategy:")
            for move, child in zip(self.get_available_moves_cached(self.root.board), self.root.children):
                avg_val = child.V / child.N if child.N else 0.0
                print(f"Move {move}: avg_value={avg_val:.2f}, visits={child.N}, ucb={compute_ucb(child):.2f}")

        return [child.V / child.N if child.N else 0.0 for child in self.root.children]

    def _select(self):
        leaf = self.root
        while leaf.children:
            if isinstance(leaf, AdversaryNode):
                probabilities = [child.proba for child in leaf.children]
                idx = int(np.random.choice(len(probabilities), p=probabilities))
            else:
                idx = int(np.argmax([compute_ucb(child) for child in leaf.children]))
            leaf = leaf.children[idx]
        return leaf

    def _expand(self, leaf):
        if isinstance(leaf, PlayerNode):
            available = self.get_available_moves_cached(leaf.board)
            if leaf.N == 0 or not available:
                return leaf
            for move in available:
                new_board, move_score = self.apply_move_cached(leaf.board, move)
                leaf.children.append(
                    AdversaryNode(new_board, leaf.score + move_score, leaf.n_moves + 1, parent=leaf)
                )
        else:
            empty_cells = [
                (r, c) for r in range(4) for c in range(4) if get_tile(leaf.board, r, c) == 0
            ]
            if not empty_cells:
                return leaf
            for r, c in empty_cells:
                for prob, exp in ((0.9, 1), (0.1, 2)):
                    new_board = add_new_tile(leaf.board, row=r, col=c, tile_value=exp)
                    leaf.children.append(
                        PlayerNode(
                            new_board,
                            leaf.score,
                            leaf.n_moves,
                            proba=prob / len(empty_cells),
                            parent=leaf,
                        )
                    )

        return leaf.children[0] if leaf.children else leaf

    def _simulate(self, leaf) -> float:
        game_board = leaf.board
        game_score = leaf.score
        game_n_moves = leaf.n_moves
        simulation_moves = 0

        if isinstance(leaf, AdversaryNode):
            if any(get_tile(game_board, r, c) == 0 for r in range(4) for c in range(4)):
                game_board = add_new_tile(game_board)

        while simulation_moves < self.depth:
            available = self.get_available_moves_cached(game_board)
            if not available:
                break
            move = random.choice(available)
            game_board, move_score = self.apply_move_cached(game_board, move)
            game_score += move_score
            game_n_moves += 1
            game_board = add_new_tile(game_board)
            simulation_moves += 1

        if game_n_moves > self.max_depth:
            self.max_depth = game_n_moves

        return float(game_score)

    def _backpropagate(self, node, result: float) -> None:
        node.N += 1
        node.V += result
        if node.parent is not None:
            self._backpropagate(node.parent, result)


class FlatMCBot:
    """Flat Monte Carlo rollout bot (evaluates each legal move with random rollouts)."""

    def __init__(self, n_iterations: int = N_ITERATIONS, depth: int = DEPTH, verbose: int = 0):
        self.name = "FlatMCBot"
        self.n_iterations = n_iterations
        self.depth = depth
        self.verbose = verbose
        self.move_cache: dict[int, list[int]] = {}
        self.apply_move_cache: dict[tuple[int, int], tuple[int, int]] = {}

    def __str__(self) -> str:
        return self.name

    def get_available_moves_cached(self, board: int) -> list[int]:
        if board not in self.move_cache:
            self.move_cache[board] = get_available_moves(board)
        return self.move_cache[board]

    def apply_move_cached(self, board: int, move: int) -> tuple[int, int]:
        key = (board, move)
        if key not in self.apply_move_cache:
            self.apply_move_cache[key] = apply_move(board, move)
        return self.apply_move_cache[key]

    def next_move(self, current_game: Game2048) -> int:
        available = self.get_available_moves_cached(current_game.board)
        avg_scores = []

        for move in available:
            after_board, move_score = self.apply_move_cached(current_game.board, move)
            total_score = 0.0
            for _ in range(self.n_iterations):
                board = add_new_tile(after_board)
                score = current_game.score + move_score
                sim_moves = 0
                while sim_moves < self.depth:
                    moves = self.get_available_moves_cached(board)
                    if not moves:
                        break
                    rand_move = random.choice(moves)
                    board, step_score = self.apply_move_cached(board, rand_move)
                    score += step_score
                    board = add_new_tile(board)
                    sim_moves += 1
                total_score += score
            avg_scores.append(total_score / self.n_iterations)

        return available[int(np.argmax(avg_scores))]
