import os
import numpy as np
import math
import random
from game import Game2048
import numpy as np
#from utils import apply_move, add_new_tile, get_available_moves, display_board
from utils import add_new_tile, get_available_moves, display_board, apply_move, compute_ucb, get_tile

import config


class AdversaryNode:
    def __init__(self, board, score, n_moves, parent=None):
        
        self.board = board
        self.score = score
        self.n_moves = n_moves
        self.parent = parent
        self.children = []

        self.N = 0
        self.V = 0
        self.ucb = math.inf
    
class PlayerNode:
    def __init__(self, board, score, n_moves, proba, val, parent=None):
        
        self.board = board
        self.n_moves = n_moves
        self.score = score
        self.parent = parent
        self.children = []

        self.proba = proba
        self.V = val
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
    
    def apply_move_cached(self, board, move):
        # Create a key for the cache
        cache_key = (board, move)
        
        # Check if the result is already in the cache
        if cache_key in self.apply_move_cache:
            return self.apply_move_cache[cache_key]
        
        # If not, compute the result and store it in the cache
        new_board, move_score = apply_move(board, move)
        self.apply_move_cache[cache_key] = (new_board, move_score)
    
        return new_board, move_score
    
    def next_move(self, current_game):
        
        self.root = PlayerNode(current_game.board, current_game.score, current_game.n_moves, 1, None, None)
        for move in self.get_available_moves_cached(current_game.board):
            
            #new_game = self.root.update_board(move)
            new_board, move_score = apply_move(current_game.board, move)            
            new_node = AdversaryNode(new_board, (move_score + current_game.score), (current_game.n_moves + 1), self.root)
            self.root.children.append(new_node)

        v_scores = self._build_strategy()
        return self._select_best_move(current_game.board, v_scores)

    def _select_best_move(self, board, scores):
        return self.get_available_moves_cached(board)[np.array(scores).argmax()]

    def _build_strategy(self):
        
        #while resources_left():
        for iteration in range(config.N_ITERATIONS):
            if self.verbose >= 2:
                print()
                print(f'CURRENT UCB: {[compute_ucb(leaf) for leaf in self.root.children]}')
                print('SELECTING')

            leaf = self._select()
            
            if self.verbose >= 2:
                #print(f'SELECTED NODE: {display_board(leaf.state, self.size)}\n')
                print(f'SELECTED NODE:')
                display_board(leaf.board)
                print('EXPANDING')
            
            leaf = self._expand(leaf)

            if self.verbose >= 2:
                print(f'EXPANSION DONE\n')
                print(f'SIMULATING')
        
            result = self._simulate(leaf)

            if self.verbose >= 2:
                print(f'SIMULATION OVER. RESULT: {result}\n')
                print(f'BACKPROPAGATING\n')

            self._backpropagate(leaf, result)

        if self.verbose >= 1:
            print(f'Results of Strategy:\n')
            for i, move in enumerate(self.get_available_moves_cached(self.root.board)):
                leaf = self.root.children[i]
                print(f'Move: {move}:\n')
                print(f'\tUCB Score: {compute_ucb(leaf)}')
                print(f'\tAverage Value: {leaf.V/leaf.N}')
                print(f'\t# of Times Visited: {leaf.N}')

        return [[leaf.V/leaf.N for leaf in self.root.children]]
    
    def _select(self):
        """
        Select the best leaf node to expand.
        """

        leaf = self.root

        while leaf.children != []:
            
            if isinstance(leaf, AdversaryNode):
                probabilities = [child.proba for child in leaf.children]
                best_child = np.random.choice(len(probabilities), p=probabilities)
            else:
                best_child = np.array([compute_ucb(child) for child in leaf.children]).argmax()
            
            leaf = leaf.children[best_child]  
        
        return leaf

    def _expand(self, leaf):
        """
        Expand the leaf node by adding all possible children.
        """
        if isinstance(leaf, PlayerNode):  
            if leaf.N == 0 or self.get_available_moves_cached(leaf.board) == []:
                if self.verbose >= 2:
                    print('LEAF NOT VISITED OR LEAF IS TERMINAL STAGE. NOT EXPANDING')

                return leaf
            
            else:
                for move in self.get_available_moves_cached(leaf.board):
                    new_board, move_score = apply_move(leaf.board, move)
                    new_node = AdversaryNode(new_board, (leaf.score + move_score), (leaf.n_moves + 1), leaf)
                    leaf.children.append(new_node)        
        else:
            zero_entries = []
            
            for row in range(4):
                for col in range(4):
                    if get_tile(leaf.board, row, col) == 0:
                        zero_entries.append((row, col))
            
            for index in zero_entries:
                for prob, val in zip([0.9, 0.1], [2, 4]):
                    new_board = add_new_tile(leaf.board, index, val)
                    new_node = PlayerNode(new_board, leaf.score, leaf.n_moves, proba=prob/len(zero_entries), val=val, parent=leaf)
                    leaf.children.append(new_node)
        # if self.verbose >= 2:
        #     print(f'LEAF: {leaf.game.display_board()}')
        #     print(f'AVAILABLE MOVES: {leaf.game.get_available_moves()}')
                

        return leaf.children[0]


    def _simulate(self, leaf):
        """ Rollout a game from the given node """

        game_board = leaf.board
        game_score = leaf.score
        game_n_moves = leaf.n_moves
        simulation_moves = 0
            
        while len(self.get_available_moves_cached(game_board)) != 0 and simulation_moves < config.DEPTH:
            move = random.choice(self.get_available_moves_cached(game_board))
            game_board, move_score = self.apply_move_cached(game_board, move)
            game_score += move_score
            game_n_moves += 1
            game_board = add_new_tile(game_board)
            simulation_moves += 1
            
        if game_n_moves > self.max_depth:
            self.max_depth = game_n_moves
        
        return game_score

    def _backpropagate(self, node, result):
        """ Update the node statistics """
        if isinstance(node, AdversaryNode):
            node.N += 1
            node.V += result
        else:
            node.N += 1
        if node.parent is not None:
            self._backpropagate(node.parent, result)

    def print_tree(self, node, indent=0):
        print(" " * indent + str(node.status))
        # Recursively print each child, increasing the indentation.
        for child in node.children:
            self.print_tree(child, indent + 4)
            
            
# bot = MCTSBot(verbose=0)
# game = Game2048(0)
# while 1:
#     game.clear_screen() 
#     print(f'CURRENT SCORE: {game.score}')
#     game.display_board()
#     # if len(game.get_available_moves()) == 0:
#     #     print(f'FINAL SCORE: {game.score}')
#     #     game.display_board()
#     #     break
#     move = bot.next_move(game)
#     old_grid = game.board
#     game._apply_move(move) 
    
#     if game.board != old_grid:  # Only add a new tile if the board changed
#         game._add_new_tile()
#     if game.game_over_check():
#         print('GAME OVER')
#         game.display_board()
#         print(f'FINAL SCORE: {game.score}')
#         print(f'MAX TILE: {2 ** game.max_tile}')
#         break

