"""Configuration constants and move lookup table loader."""

from pathlib import Path
import pickle

# UI Constants
BACKGROUND_COLOR = (187, 173, 160)
GRID_COLOR = (205, 193, 180)
TEXT_COLOR = (119, 110, 101)
COLORS = {
    0: (205, 193, 180),
    2: (238, 228, 218),
    4: (237, 224, 200),
    8: (242, 177, 121),
    16: (245, 149, 99),
    32: (246, 124, 95),
    64: (246, 94, 59),
    128: (237, 207, 114),
    256: (237, 204, 97),
    512: (237, 200, 80),
    1024: (237, 197, 63),
    2048: (237, 194, 46),
}

WIDTH, HEIGHT = 400, 500
GRID_SIZE = 4
CELL_SIZE = 100
PADDING = 10

# Default MCTS & Benchmark Hyperparameters
N_ITERATIONS = 50
DEPTH = 20
N_GAMES = 50

# Move directions
DOWN = 0
RIGHT = 1
UP = 2
LEFT = 3
ACTION_NAMES = {DOWN: "DOWN", RIGHT: "RIGHT", UP: "UP", LEFT: "LEFT"}

_OPS_CACHE = None
_DEFAULT_OPS_PATH = Path(__file__).resolve().parent.parent / ".cache" / "move_data.pkl"


def get_ops(cache_path: Path = _DEFAULT_OPS_PATH) -> dict:
    """Load precomputed 4-tile line operations, computing and caching if needed."""
    global _OPS_CACHE
    if _OPS_CACHE is not None:
        return _OPS_CACHE

    if cache_path.exists():
        with cache_path.open("rb") as f:
            _OPS_CACHE = pickle.load(f)
        return _OPS_CACHE

    from src.game import precompute_operations

    _OPS_CACHE = precompute_operations()
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with cache_path.open("wb") as f:
            pickle.dump(_OPS_CACHE, f)
    except OSError:
        pass
    return _OPS_CACHE
