# 2048-Bot

Reinforcement Learning and Monte Carlo Tree Search (MCTS) agents for playing **2048**, built on a fast 64-bit bitboard game engine.

**Authors:** Rocco Cristiano Giampetruzzi, Alessandro Ardenghi.  
**Date:** Mar 19, 2025.  
**Course:** Design of AI Systems

## Overview

This project was developed as a university Reinforcement Learning project and implements multiple AI approaches to solve 2048:

1. **64-Bit Bitboard Engine (`src/game.py`)**:
   - Encodes the entire $4 \times 4$ board into a single 64-bit integer (4 bits per tile, storing tile exponents $k$ for $2^k$).
   - Precomputes all $16^4 = 65{,}536$ possible 4-tile line transitions and merge scores on first run (cached locally in `.cache/move_data.pkl`), enabling fast move evaluation and rollouts.
2. **Monte Carlo Tree Search (`src/bots/mcts.py`)**:
   - `MCTSBot`: Expectimax-style MCTS alternating between `PlayerNode` (UCB1 selection) and `AdversaryNode` (chance nodes modeling random `2`/`4` tile spawns), with cached move lookups and bounded rollouts.
   - `FlatMCBot`: Flat Monte Carlo baseline evaluating each legal move with independent random rollouts.
3. **N-Tuple Network with Temporal Difference Learning (`src/bots/ntuple.py`)**:
   - `NTupleNetBot`: Uses 17 4-tuples (4 rows, 4 columns, and 9 $2 \times 2$ squares) backed by lookup tables (LUTs) to estimate afterstate values $V(s_{\text{after}})$.
   - Supports both **TD(0)** and **TD($\lambda$)** with eligibility traces.

## Project Structure

```text
2048-Bot/
├── main.py                              # Unified CLI (play, watch, train)
├── results_comparison.ipynb             # Performance comparison & demo notebook
├── requirements.txt
├── src/
│   ├── config.py                        # UI constants, hyperparameters, lookup table loader
│   ├── game.py                          # 64-bit bitboard 2048 engine
│   ├── ui.py                            # Pygame UI (human play & bot visualization)
│   └── bots/
│       ├── mcts.py                      # MCTSBot & FlatMCBot
│       └── ntuple.py                    # NTupleNetBot (TD(0) / TD(lambda))
├── checkpoints/
│   ├── ntuples_best.pkl                 # Best pre-trained N-Tuple Network agent (default)
│   └── runs/                            # Local timestamped training runs (gitignored)
├── benchmark_data/
│   ├── mcts/                            # Saved MCTS benchmark results (.npy)
│   └── ntuple/                          # Saved N-Tuple benchmark results (.npy)
├── scripts/
│   ├── benchmark_mcts.py                # Multi-game MCTS benchmark runner
│   ├── benchmark_ntuple.py              # Multi-game N-Tuple Network benchmark runner
│   └── plot_benchmarks.py               # Academic-style comparison plots
└── tests/
    └── test_game_and_bots.py            # Unit tests for engine and bots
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
# Best pre-trained N-Tuple Network bot (loads checkpoints/ntuples_best.pkl)
python main.py watch --bot ntuple

# MCTS bot in Pygame UI
python main.py watch --bot mcts --iterations 50 --depth 20

# Flat Monte Carlo bot headless in terminal
python main.py watch --bot flat --iterations 50 --depth 20 --cli
```

### Train the N-Tuple Network Agent
```bash
# Train with TD(0) (saves periodic checkpoints into checkpoints/runs/<timestamp>/)
python main.py train --steps 100 --episodes 100 --alpha 0.1 --save-every 10

# Train with TD(lambda)
python main.py train --steps 100 --episodes 100 --alpha 0.01 --td-lambda
```

### Benchmarks, Notebook & Tests
```bash
# Run MCTS or N-Tuple benchmarks
python scripts/benchmark_mcts.py --games 50 --iterations 20 --depth 20
python scripts/benchmark_ntuple.py --games 50

# Plot comparison charts (or open results_comparison.ipynb)
python scripts/plot_benchmarks.py

# Run unit tests
python -m unittest discover -s tests -v
```

## Benchmark Summary (50 Games per Agent)

| Agent | Mean Score | Best Score | Max Tile | Mean Runtime / Game |
| --- | :---: | :---: | :---: | :---: |
| `MCTSBot` (`50x5`, best mean MCTS) | 10,938 | 25,436 | 2048 | 10.98s |
| `NTupleNetBot` (`8006` games, best) | **15,654** | **33,024** | **2048** | **0.39s** |

![2048-Bot Benchmark Comparison](assets/benchmark_comparison.png)
