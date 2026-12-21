from game import Game2048
from optimized_bot import MCTSBot
import config
import time
from tqdm import tqdm
import numpy as np
import os

results = [0]
max_tiles = [0]
runtimes = [0]

#pbar = tqdm(total=config.N_GAMES, desc='PLAYING GAMES')
for iteration in range(config.N_GAMES):
    starting_time = time.time()
    bot = MCTSBot(verbose=0)
    game = Game2048(0)
    while 1:
        game.clear_screen() 
        print(f'CURRENT SCORE: {game.score}')
        print(f'GAME NUMBER: {iteration}')
        print(f'PREVIOUS BEST SCORE = {max(results)}')
        print(f'AVERAGE SCORE = {np.mean(np.array(results)[1:])}')
        game.display_board()
        move = bot.next_move(game)
        old_grid = game.board
        game._apply_move(move) 
        
        if game.board != old_grid:  # Only add a new tile if the board changed
            game._add_new_tile()
        if game.game_over_check():
            print('GAME OVER')
            game.display_board()
            print(f'FINAL SCORE: {game.score}')
            print(f'MAX TILE: {2 ** game.max_tile}')
            break
    runtimes.append(time.time() - starting_time)
    results.append(game.score)
    max_tiles.append(game.max_tile)
    #pbar.update(1)
#pbar.close()
os.makedirs(f'benchmark_data/{config.N_ITERATIONS}_{config.DEPTH}', exist_ok=True)
np.save(f"benchmark_data/{config.N_ITERATIONS}_{config.DEPTH}/runtimes_MCTS.npy", np.array(runtimes)[1:])
np.save(f"benchmark_data/{config.N_ITERATIONS}_{config.DEPTH}/results_MCTS.npy", np.array(results)[1:])
np.save(f"benchmark_data/{config.N_ITERATIONS}_{config.DEPTH}/max_MCTS.npy", np.array(max_tiles)[1:])

print(f'MEAN RUNTIME: {np.mean(np.array(runtimes)[1:]):.2f}s')
print(f'MEAN SCORES: {int(np.mean(np.array(results)[1:]))}')
print(f'MAX TILE: {2 ** np.max(np.array(max_tiles)[1:])}')