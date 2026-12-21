"""64-bit bitboard 2048 game engine and helper functions."""

import itertools
import os
import random
import numpy as np

from src.config import DOWN, LEFT, RIGHT, UP, get_ops

WASD_TO_ACTION = {"a": LEFT, "s": DOWN, "w": UP, "d": RIGHT}


def move_line(line_as_list: np.ndarray) -> tuple[np.ndarray, int]:
    """Slide and merge a single 4-tile line toward index 0."""
    nonzero = line_as_list[line_as_list != 0]
    merged = []
    score = 0
    i = 0
    while i < len(nonzero):
        if i < len(nonzero) - 1 and nonzero[i] == nonzero[i + 1]:
            merged_exp = int(nonzero[i]) + 1
            merged.append(merged_exp)
            score += 2**merged_exp
            i += 2
        else:
            merged.append(int(nonzero[i]))
            i += 1
    padded = merged + [0] * (4 - len(merged))
    return np.array(padded, dtype=int), score


def precompute_operations() -> dict:
    """Precompute all 16^4 possible 4-tile line transitions and scores."""
    operations = {}
    for row in itertools.product(range(16), repeat=4):
        merged_row, score = move_line(np.array(row, dtype=int))
        operations[row] = (merged_row, score)
    return operations


def get_tile(board: int, row: int, col: int) -> int:
    """Return the exponent (0 for empty, k for 2^k) at (row, col)."""
    shift = 4 * (row * 4 + col)
    return (board >> shift) & 0xF


def get_tile_by_index(board: int, idx: int) -> int:
    """Return the exponent at flat cell index idx in [0, 15]."""
    return (board >> (4 * idx)) & 0xF


def update_row(board: int, row_values, row_index: int) -> int:
    """Return a new bitboard with row_index replaced by row_values."""
    for col in range(4):
        shift = 4 * (row_index * 4 + col)
        board &= ~(0xF << shift)
        board |= int(row_values[col]) << shift
    return board


def update_column(board: int, col_values, col_index: int) -> int:
    """Return a new bitboard with col_index replaced by col_values."""
    for row in range(4):
        shift = 4 * (row * 4 + col_index)
        board &= ~(0xF << shift)
        board |= int(col_values[row]) << shift
    return board


def board_to_grid(board: int) -> np.ndarray:
    """Convert a 64-bit bitboard into a 4x4 numpy array of base-10 tile values."""
    grid = np.zeros((4, 4), dtype=int)
    for row in range(4):
        for col in range(4):
            exp = get_tile(board, row, col)
            grid[row, col] = 2**exp if exp else 0
    return grid


def display_board(board: int) -> None:
    """Print the 4x4 board in base-10 values."""
    print(board_to_grid(board))


def max_tile_exponent(board: int) -> int:
    """Return the maximum tile exponent on the board."""
    return max(get_tile_by_index(board, i) for i in range(16))


def max_tile_value(board: int) -> int:
    """Return the maximum tile base-10 value on the board (0 if empty)."""
    exp = max_tile_exponent(board)
    return 2**exp if exp else 0


def add_new_tile(
    board: int,
    row: int | None = None,
    col: int | None = None,
    tile_value: int | None = None,
) -> int:
    """Spawn a new tile (exponent 1 with 90% prob, 2 with 10% prob) on an empty cell."""
    if row is None or col is None or tile_value is None:
        empty_tiles = [
            (r, c) for r in range(4) for c in range(4) if get_tile(board, r, c) == 0
        ]
        if not empty_tiles:
            raise ValueError("Cannot add a tile to a full board.")
        row, col = random.choice(empty_tiles)
        tile_value = random.choices([1, 2], weights=[0.9, 0.1])[0]

    shift = (row * 4 + col) * 4
    return board | (int(tile_value) << shift)


def apply_move(board: int, move: int, ops: dict | None = None) -> tuple[int, int]:
    """Apply a move (0: DOWN, 1: RIGHT, 2: UP, 3: LEFT) and return (new_board, score)."""
    if ops is None:
        ops = get_ops()

    move_score = 0
    if move == DOWN:
        for col_idx in range(4):
            line = tuple(get_tile(board, i, col_idx) for i in range(3, -1, -1))
            new_line, score = ops[line]
            board = update_column(board, new_line[::-1], col_idx)
            move_score += score
    elif move == RIGHT:
        for row_idx in range(4):
            line = tuple(get_tile(board, row_idx, i) for i in range(3, -1, -1))
            new_line, score = ops[line]
            board = update_row(board, new_line[::-1], row_idx)
            move_score += score
    elif move == UP:
        for col_idx in range(4):
            line = tuple(get_tile(board, i, col_idx) for i in range(4))
            new_line, score = ops[line]
            board = update_column(board, new_line, col_idx)
            move_score += score
    elif move == LEFT:
        for row_idx in range(4):
            line = tuple(get_tile(board, row_idx, i) for i in range(4))
            new_line, score = ops[line]
            board = update_row(board, new_line, row_idx)
            move_score += score
    else:
        raise ValueError(f"Invalid move: {move}. Expected 0 (DOWN), 1 (RIGHT), 2 (UP), or 3 (LEFT).")

    return board, move_score


def get_available_moves(board: int) -> list[int]:
    """Return a list of valid move directions for the given bitboard."""
    valid_moves = set()
    for row in range(4):
        for col in range(4):
            tile = get_tile(board, row, col)
            if not tile:
                continue
            if row < 3 and get_tile(board, row + 1, col) in (0, tile):
                valid_moves.add(DOWN)
            if col < 3 and get_tile(board, row, col + 1) in (0, tile):
                valid_moves.add(RIGHT)
            if row > 0 and get_tile(board, row - 1, col) in (0, tile):
                valid_moves.add(UP)
            if col > 0 and get_tile(board, row, col - 1) in (0, tile):
                valid_moves.add(LEFT)
    return sorted(valid_moves)


class Game2048:
    """Bitboard-backed 2048 game state."""

    def __init__(
        self,
        board: int = 0,
        operations: dict | None = None,
        n_moves: int = 0,
        score: int = 0,
    ):
        self.board = board
        self.n_moves = n_moves
        self.score = score
        self.operations = operations if operations is not None else get_ops()
        self.game_over = False

        if board == 0:
            self._add_new_tile()
            self._add_new_tile()

    @property
    def max_tile(self) -> int:
        """Maximum tile exponent currently on the board."""
        return max_tile_exponent(self.board)

    @property
    def max_tile_value(self) -> int:
        """Maximum tile base-10 value currently on the board."""
        return max_tile_value(self.board)

    def _get_tile(self, i: int, j: int) -> int:
        return get_tile(self.board, i, j)

    def _add_new_tile(
        self,
        row: int | None = None,
        col: int | None = None,
        tile_value: int | None = None,
    ) -> None:
        self.board = add_new_tile(self.board, row=row, col=col, tile_value=tile_value)

    def _apply_move(self, move: int) -> tuple[int, int]:
        self.board, move_score = apply_move(self.board, move, ops=self.operations)
        self.score += move_score
        return self.board, move_score

    def step(self, move: int) -> tuple[int, int, bool]:
        """Apply a move, spawn a tile if the board changed, and update game_over."""
        old_board = self.board
        _, move_score = self._apply_move(move)
        moved = self.board != old_board
        if moved:
            self.n_moves += 1
            self._add_new_tile()
        self.game_over = self.game_over_check()
        return self.board, move_score, moved

    def get_available_moves(self) -> list[int]:
        return get_available_moves(self.board)

    def game_over_check(self) -> bool:
        return len(self.get_available_moves()) == 0

    def to_grid(self) -> np.ndarray:
        return board_to_grid(self.board)

    def display_board(self) -> None:
        display_board(self.board)

    def reset_game(self) -> None:
        self.board = 0
        self.n_moves = 0
        self.score = 0
        self.game_over = False
        self._add_new_tile()
        self._add_new_tile()

    def clear_screen(self) -> None:
        os.system("cls" if os.name == "nt" else "clear")

    def copy(self) -> "Game2048":
        copied = Game2048(
            board=self.board,
            operations=self.operations,
            n_moves=self.n_moves,
            score=self.score,
        )
        copied.game_over = self.game_over
        return copied

    def play_cli(self) -> None:
        """Interactive terminal loop for human play (WASD)."""
        while True:
            print(f"CURRENT SCORE: {self.score}")
            self.display_board()
            if self.game_over_check():
                print(f"FINAL SCORE: {self.score} | MAX TILE: {self.max_tile_value}")
                return
            user_move = input("Pick a Move (w/a/s/d, Enter to quit): ").strip().lower()
            if user_move == "":
                print("Game Aborted")
                return
            if user_move not in WASD_TO_ACTION:
                print("Invalid Move. Use w/a/s/d.")
                continue
            self.step(WASD_TO_ACTION[user_move])
            self.clear_screen()
