import os
import numpy as np
import math
import random
from game import Game2048
import numpy as np
#from utils import apply_move, add_new_tile, get_available_moves, display_board
from utils import add_new_tile, get_available_moves, display_board, apply_move, compute_ucb, get_tile
import time
import config
    
class PlayerNode:
    def __init__(self, board, score, n_moves, parent=None):
        
        self.board = board
        self.n_moves = n_moves
        self.score = score
        self.parent = parent
        self.children = []

        self.V = 0
        self.N = 0        
    

class MCTSBot:

    def __init__(self, verbose=0):
        self.name = 'MCTSBot'
        self.root = None # starting configuration on which we start building the tree
        self.verbose = verbose
        self.max_depth = 0
        self.move_cache = {}
        self.apply_move_cache = {}
        #self.seen_games = []
    
    def __str__(self):
        return self.name
    
    def get_available_moves_cached(self, board):
        if board not in self.move_cache:
            self.move_cache[board] = get_available_moves(board)  # Compute and store result
        return self.move_cache[board]
    
    def next_move(self, current_game):
        self.root = PlayerNode(current_game.board, current_game.score, current_game.n_moves, None)
        for move in self.get_available_moves_cached(current_game.board):
            
            #new_game = self.root.update_board(move)
            new_board, move_score = apply_move(current_game.board, move)            
            new_node = PlayerNode(new_board, (move_score + current_game.score), (current_game.n_moves + 1), self.root)
            self.root.children.append(new_node)

        v_scores = self._build_strategy()
        return self._select_best_move(current_game.board, v_scores)

    def _select_best_move(self, board, scores):
        return self.get_available_moves_cached(board)[np.array(scores).argmax()]

    def _build_strategy(self):
        
        for child in self.root.children:
            for iteration in range(config.N_ITERATIONS):
                game = Game2048(child.board, child.n_moves, child.score)
                simulation_moves = 0
                    
                while len(self.get_available_moves_cached(game.board)) != 0 and simulation_moves < config.DEPTH:
                    move = random.choice(self.get_available_moves_cached(game.board))
                    game._apply_move(move)
                    game.n_moves += 1
                    game._add_new_tile()
                    simulation_moves += 1
                child.V += game.score
                child.N += 1

        return [[leaf.V/leaf.N for leaf in self.root.children]]
            
bot = MCTSBot(verbose=0)
game = Game2048(0)
while 1:
    game.clear_screen()
    print(f'CURRENT SCORE: {game.score}')
    game.display_board()
    # if len(game.get_available_moves()) == 0:
    #     print(f'FINAL SCORE: {game.score}')
    #     game.display_board()
    #     break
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
 