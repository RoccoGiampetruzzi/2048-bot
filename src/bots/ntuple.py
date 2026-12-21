"""N-Tuple Network Reinforcement Learning bot (TD(0) and TD(lambda)) for 2048."""

from collections import namedtuple
from datetime import datetime
from pathlib import Path
import pickle
import time
import numpy as np

from src.game import Game2048, apply_move, get_tile_by_index, max_tile_value

TUPLES = [
    # Horizontal 4-tuples
    [0, 1, 2, 3],
    [4, 5, 6, 7],
    [8, 9, 10, 11],
    [12, 13, 14, 15],
    # Vertical 4-tuples
    [0, 4, 8, 12],
    [1, 5, 9, 13],
    [2, 6, 10, 14],
    [3, 7, 11, 15],
    # 2x2 squares
    [0, 1, 4, 5],
    [4, 5, 8, 9],
    [8, 9, 12, 13],
    [1, 2, 5, 6],
    [5, 6, 9, 10],
    [9, 10, 13, 14],
    [2, 3, 6, 7],
    [6, 7, 10, 11],
    [10, 11, 14, 15],
]

TransitionRecord = namedtuple("TransitionRecord", "s_after, s_next, a_next, s_next_after, r_next")
Match = namedtuple("Match", "transition_records game_score max_tile")


class NTupleNetBot:
    """N-Tuple Network agent trained with Temporal Difference learning on afterstates."""

    def __init__(self, tuples: list[list[int]] = TUPLES, max_tile_size: int = 15):
        self.name = "NTupleNetBot"
        self.TUPLES = tuples
        self.MAX_TILE_SIZE = max_tile_size
        self.LUTS = self._initialize_luts()

    def __str__(self) -> str:
        return self.name

    def _initialize_luts(self) -> list[np.ndarray]:
        return [np.zeros((self.MAX_TILE_SIZE + 1) ** len(tp), dtype=np.float64) for tp in self.TUPLES]

    def _tuple_id(self, tile_values: list[int]) -> int:
        idx = 0
        power = 1
        for v in reversed(tile_values):
            if v >= self.MAX_TILE_SIZE:
                raise ValueError(f"Tile exponent {v} exceeds base {self.MAX_TILE_SIZE}.")
            idx += v * power
            power *= self.MAX_TILE_SIZE
        return idx

    def v_value(self, board: int) -> float:
        """Estimate the state value V(board) as the mean across all N-tuple LUTs."""
        values = [
            lut[self._tuple_id([get_tile_by_index(board, i) for i in tp])]
            for tp, lut in zip(self.TUPLES, self.LUTS)
        ]
        return float(np.mean(values))

    def _update_v_value(self, board: int, delta: float) -> None:
        for tp, lut in zip(self.TUPLES, self.LUTS):
            idx = self._tuple_id([get_tile_by_index(board, i) for i in tp])
            lut[idx] += delta

    def evaluate(self, board: int, action: int) -> float:
        """Compute expected return r + V(afterstate) for taking action on board."""
        s_after, reward = apply_move(board, action)
        return reward + self.v_value(s_after)

    def best_action(self, board: int, available_actions: list[int]) -> int | None:
        """Return the legal action maximizing r + V(afterstate)."""
        best_a = None
        best_val = -float("inf")
        for a in available_actions:
            val = self.evaluate(board, a)
            if val > best_val:
                best_val = val
                best_a = a
        return best_a

    def next_move(self, current_game: Game2048) -> int | None:
        """Unified interface compatible with UI and benchmark runners."""
        return self.best_action(current_game.board, current_game.get_available_moves())

    def learn_td0(self, transition: TransitionRecord, alpha: float = 0.1) -> None:
        """TD(0) update on afterstate value."""
        delta = transition.r_next + self.v_value(transition.s_next_after) - self.v_value(transition.s_after)
        self._update_v_value(transition.s_after, alpha * delta)

    def learn_td_lambda(
        self,
        transitions: list[TransitionRecord],
        alpha: float = 0.01,
        lambda_val: float = 0.5,
        gamma: float = 1.0,
    ) -> None:
        """TD(lambda) update using accumulating eligibility traces."""
        traces = self._initialize_luts()
        for tr in reversed(transitions[:-1]):
            delta = tr.r_next + gamma * self.v_value(tr.s_next_after) - self.v_value(tr.s_after)
            for lut, e_lut, tp in zip(self.LUTS, traces, self.TUPLES):
                idx = self._tuple_id([get_tile_by_index(tr.s_after, i) for i in tp])
                e_lut[idx] = gamma * lambda_val * e_lut[idx] + 1.0
                lut[idx] += alpha * delta * e_lut[idx]


def play_single_game(
    agent: NTupleNetBot,
    board: int = 0,
    alpha: float = 0.1,
    use_td_lambda: bool = False,
    lambda_val: float = 0.5,
) -> Match:
    """Play a single episode and update the agent's LUTs."""
    game = Game2048(board)
    records: list[TransitionRecord] = []

    while True:
        if game.n_moves == 0:
            s_after = 0
        else:
            s_after = game.board
            game._add_new_tile()

        if game.game_over_check():
            break

        s_next = game.board
        a_next = agent.best_action(s_next, game.get_available_moves())
        if a_next is None:
            break
        s_next_after, r_next = game._apply_move(a_next)
        game.n_moves += 1

        records.append(
            TransitionRecord(
                s_after=s_after,
                s_next=s_next,
                a_next=a_next,
                s_next_after=s_next_after,
                r_next=r_next,
            )
        )

    match = Match(
        transition_records=records,
        game_score=game.score,
        max_tile=max_tile_value(game.board),
    )

    if use_td_lambda:
        agent.learn_td_lambda(records, alpha=alpha, lambda_val=lambda_val)
    else:
        for tr in reversed(records[:-1]):
            agent.learn_td0(tr, alpha=alpha)

    return match


def save_agent(agent: NTupleNetBot, n_games: int, path: str | Path) -> Path:
    """Save (n_games, agent) checkpoint to disk."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        pickle.dump((n_games, agent), f)
    return out_path


def load_agent(path: str | Path) -> tuple[int, NTupleNetBot]:
    """Load (n_games, agent) checkpoint from disk."""
    with Path(path).open("rb") as f:
        return pickle.load(f)


def train_ntuple_bot(
    steps: int = 50,
    episodes: int = 100,
    alpha: float = 0.1,
    use_td_lambda: bool = False,
    checkpoint_path: str | Path | None = None,
    runs_dir: str | Path = "checkpoints/runs",
    save_every: int = 10,
) -> tuple[int, NTupleNetBot]:
    """Train an NTupleNetBot and save periodic checkpoints in a timestamped run folder."""
    if checkpoint_path is not None and Path(checkpoint_path).exists():
        n_games, agent = load_agent(checkpoint_path)
        print(f"Loaded agent from {checkpoint_path} ({n_games} games played)")
    else:
        n_games = 0
        agent = NTupleNetBot(TUPLES)
        print("Initialized fresh NTupleNetBot")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(runs_dir) / timestamp
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"Checkpoints for this run will be saved under {run_dir}")

    def _ckpt_path(games_count: int) -> Path:
        return run_dir / f"ntuples_{timestamp}_{games_count}games.pkl"

    start_time = time.time()
    last_saved_games = -1
    try:
        for step_idx in range(1, steps + 1):
            matches = [
                play_single_game(agent, alpha=alpha, use_td_lambda=use_td_lambda)
                for _ in range(episodes)
            ]
            n_games += len(matches)
            n2048 = sum(1 for m in matches if m.max_tile >= 2048)
            mean_tile = np.mean([m.max_tile for m in matches])
            max_tile = max(m.max_tile for m in matches)
            mean_score = np.mean([m.game_score for m in matches])
            elapsed = int(time.time() - start_time)
            print(
                f"Games: {n_games:6d} | "
                f"Time: {elapsed // 60}m {elapsed % 60:02d}s | "
                f"Mean Score: {mean_score:7.0f} | "
                f"Mean Max Tile: {mean_tile:5.0f} | "
                f"2048 Rate: {n2048 / len(matches):4.0%} | "
                f"Max Tile: {max_tile}"
            )

            if save_every > 0 and step_idx % save_every == 0:
                saved = save_agent(agent, n_games, _ckpt_path(n_games))
                last_saved_games = n_games
                print(f"Saved periodic checkpoint -> {saved}")
    except KeyboardInterrupt:
        print("\nTraining interrupted by user.")

    if n_games != last_saved_games:
        saved = save_agent(agent, n_games, _ckpt_path(n_games))
        print(f"Saved final run checkpoint -> {saved}")
    return n_games, agent
