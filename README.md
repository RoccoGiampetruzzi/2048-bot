# 2048-Bot

Reinforcement Learning and Monte Carlo Tree Search (MCTS) agents for playing **2048**, built on a fast 64-bit bitboard game engine.

## Overview

This project was developed as a university Reinforcement Learning project and implements multiple AI approaches to solve 2048:

1. **64-Bit Bitboard Engine (`src/game.py`)**:
   - Encodes the entire $4 \times 4$ board into a single 64-bit integer (4 bits per tile, storing tile exponents $k$ for $2^k$).
   - Precomputes all $16^4 = 65{,}536$ possible 4-tile line transitions and merge scores on first run (cached locally in `move_data.pkl`), enabling fast move evaluation and rollouts.
2. **Monte Carlo Tree Search (`src/bots/mcts.py`)**:
   - `MCTSBot`: Expectimax-style MCTS alternating between `PlayerNode` (UCB1 selection) and `AdversaryNode` (chance nodes modeling random `2`/`4` tile spawns), with cached move lookups and bounded rollouts.
   - `FlatMCBot`: Flat Monte Carlo baseline evaluating each legal move with independent random rollouts.
3. **N-Tuple Network with Temporal Difference Learning (`src/bots/ntuple.py`)**:
   - `NTupleNetBot`: Uses 17 4-tuples (4 rows, 4 columns, and 9 $2 \times 2$ squares) backed by lookup tables (LUTs) to estimate afterstate values $V(s_{\text{after}})$.
   - Supports both **TD(0)** and **TD($\lambda$)** with eligibility traces.

## Project Structure

```text
2048-Bot/
├── main.py                     # Unified CLI (play, watch, train)
├── requirements.txt
├── src/
│   ├── config.py               # UI constants, hyperparameters, lookup table loader
│   ├── game.py                 # 64-bit bitboard 2048 engine
│   ├── ui.py                   # Pygame UI (human play & bot visualization)
│   └── bots/
│       ├── mcts.py             # MCTSBot & FlatMCBot
│       └── ntuple.py           # NTupleNetBot (TD(0) / TD(lambda))
├── scripts/
│   ├── benchmark_mcts.py       # Multi-game MCTS benchmark runner
│   └── plot_benchmarks.py      # Benchmark visualization
├── tests/
│   └── test_game_and_bots.py   # Unit tests for engine and bots
└── benchmark_data/             # Saved MCTS benchmark results (.npy)
```

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

### Play Manually
```bash
# Pygame graphical interface (Arrow keys or WASD, R to reset)
python main.py play

# Terminal mode
python main.py play --cli
```

### Watch a Bot Play
```bash
# MCTS bot in Pygame UI
python main.py watch --bot mcts --iterations 50 --depth 20

# Flat Monte Carlo bot headless in terminal
python main.py watch --bot flat --iterations 50 --depth 20 --cli

# Trained N-Tuple Network bot
python main.py watch --bot ntuple --checkpoint tmp/ntuple_checkpoint.pkl
```

### Train the N-Tuple Network Agent
```bash
# Train with TD(0)
python main.py train --steps 100 --episodes 100 --alpha 0.1

# Train with TD(lambda)
python main.py train --steps 100 --episodes 100 --alpha 0.01 --td-lambda
```

### Benchmarks & Tests
```bash
# Run MCTS benchmark
python scripts/benchmark_mcts.py --games 50 --iterations 20 --depth 20

# Plot saved benchmark results
python scripts/plot_benchmarks.py

# Run unit tests
python -m unittest discover -s tests -v
```

## Authors

- **Rocco**
- **Alessandro Ardenghi**

Reinforcement Learning and Monte Carlo Tree Search (MCTS) agents for playing **2048**, built on a fast 64-bit bitboard game engine.

## Overview

This project was developed as a university Reinforcement Learning project and implements multiple AI approaches to solve 2048:

1. **64-Bit Bitboard Engine (`src/game.py`)**:
   - Encodes the entire $4 \times 4$ board into a single 64-bit integer (4 bits per tile, storing tile exponents $k$ for $2^k$).
   - Precomputes all $16^4 = 65{,}536$ possible 4-tile line transitions and merge scores on first run (cached locally in `move_data.pkl`), enabling fast move evaluation and rollouts.
2. **Monte Carlo Tree Search (`src/bots/mcts.py`)**:
   - `MCTSBot`: Expectimax-style MCTS alternating between `PlayerNode` (UCB1 selection) and `AdversaryNode` (chance nodes modeling random `2`/`4` tile spawns), with cached move lookups and bounded rollouts.
   - `FlatMCBot`: Flat Monte Carlo baseline evaluating each legal move with independent random rollouts.
3. **N-Tuple Network with Temporal Difference Learning (`src/bots/ntuple.py`)**:
   - `NTupleNetBot`: Uses 17 4-tuples (4 rows, 4 columns, and 9 $2 \times 2$ squares) backed by lookup tables (LUTs) to estimate afterstate values $V(s_{\text{after}})$.
   - Supports both **TD(0)** and **TD($\lambda$)** with eligibility traces.

## Project Structure

```text
2048-Bot/
├── main.py                     # Unified CLI (play, watch, train)
├── requirements.txt
├── src/
│   ├── config.py               # UI constants, hyperparameters, lookup table loader
│   ├── game.py                 # 64-bit bitboard 2048 engine
│   ├── ui.py                   # Pygame UI (human play & bot visualization)
│   └── bots/
│       ├── mcts.py             # MCTSBot & FlatMCBot
│       └── ntuple.py           # NTupleNetBot (TD(0) / TD(lambda))
├── scripts/
│   ├── benchmark_mcts.py       # Multi-game MCTS benchmark runner
│   └── plot_benchmarks.py      # Benchmark visualization
├── tests/
│   └── test_game_and_bots.py   # Unit tests for engine and bots
└── benchmark_data/             # Saved MCTS benchmark results (.npy)
```

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

### Play Manually
```bash
# Pygame graphical interface (Arrow keys or WASD, R to reset)
python main.py play

# Terminal mode
python main.py play --cli
```

### Watch a Bot Play
```bash
# MCTS bot in Pygame UI
python main.py watch --bot mcts --iterations 50 --depth 20

# Flat Monte Carlo bot headless in terminal
python main.py watch --bot flat --iterations 50 --depth 20 --cli

# Trained N-Tuple Network bot
python main.py watch --bot ntuple --checkpoint tmp/ntuple_checkpoint.pkl
```

### Train the N-Tuple Network Agent
```bash
# Train with TD(0)
python main.py train --steps 100 --episodes 100 --alpha 0.1

# Train with TD(lambda)
python main.py train --steps 100 --episodes 100 --alpha 0.01 --td-lambda
```

### Benchmarks & Tests
```bash
# Run MCTS benchmark
python scripts/benchmark_mcts.py --games 50 --iterations 20 --depth 20

# Plot saved benchmark results
python scripts/plot_benchmarks.py

# Run unit tests
python -m unittest discover -s tests -v
```

## Authors

- **Rocco**
- **Alessandro Ardenghi**
