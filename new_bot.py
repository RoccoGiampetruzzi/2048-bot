from utils import *
import os
import numpy as np
import math
import random
from game import Game2048
import numpy as np

import config

class AdversaryNode:
    def __init__(self, game_state, parent=None):
        
        if not isinstance(game_state, Game2048):
            raise Exception('wrong game format')
        self.game = game_state
        self.parent = parent
        self.children = []

        self.N = 0
        self.V = 0
        self.ucb = math.inf
        
    def update_board(self, position, value):
        game_copy = self.game.copy()
        i, j = position
        game_copy._add_new_tile(i, j, value)
        return game_copy
    
class PlayerNode:
    def __init__(self, game_state, proba, val, parent=None):
        
        if not isinstance(game_state, Game2048):
            raise Exception('wrong game format')
        self.game = game_state
        self.parent = parent
        self.children = []

        self.proba = proba
        self.V = val
        self.N = 0

    def update_board(self, move):
        """Update the board with the given move."""
        game_copy = self.game.copy()
        game_copy._apply_move(move)
        return game_copy
    
        
    

class MCTSBot:

    def __init__(self, verbose=0):
        self.name = 'MCTSBot'
        self.operations = precompute_operations()
        self.root = None # starting configuration on which we start building the tree
        self.verbose = verbose

    def __str__(self):
        return self.name
    
    
    def next_move(self, current_game):
        
        self.root = PlayerNode(current_game, 1, None, None)

        for move in self.root.game.get_available_moves():
            
            new_game = self.root.update_board(move)
            new_node = AdversaryNode(new_game, self.root)
            self.root.children.append(new_node)

        v_scores = self._build_strategy()
        
        return self._select_best_move(v_scores)

    def _select_best_move(self, scores):
        return self.root.game.get_available_moves()[np.array(scores).argmax()]

    def _build_strategy(self):
        
        #while resources_left():
        for iteration in range(1000):
            # if self.verbose >= 2:
                # print()
                # print(f'CURRENT UCB: {[compute_ucb(leaf) for leaf in self.root.children]}')
                # print('SELECTING')

            leaf = self._select()
            
            # if self.verbose >= 2:
            #     #print(f'SELECTED NODE: {display_board(leaf.state, self.size)}\n')
            #     print(f'SELECTED NODE:')
            #     leaf.game.display_board()
            #     print('EXPANDING')
            
            leaf = self._expand(leaf)

            # if self.verbose >= 2:
            #     print(f'EXPANSION DONE\n')
            #     print(f'SIMULATING')
        
            result = self._simulate(leaf)

            if self.verbose >= 2:
                print(f'SIMULATION OVER. RESULT: {result}\n')
                #print(f'BACKPROPAGATING\n')

            self._backpropagate(leaf, result)

        if self.verbose >= 1:
            print(f'Results of Strategy:\n')
            for i, move in enumerate(self.root.game.get_available_moves()):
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
            if leaf.N == 0 or leaf.game.get_available_moves() == []:
                if self.verbose >= 2:
                    print('LEAF NOT VISITED OR LEAF IS TERMINAL STAGE. NOT EXPANDING')

                return leaf
            
            else:
                for move in leaf.game.get_available_moves():
                    new_game = leaf.update_board(move)
                    new_node = AdversaryNode(new_game, leaf)
                    leaf.children.append(new_node)        
        else:
            zero_entries = []
            
            for row in range(4):
                for col in range(4):
                    if leaf.game._get_tile(row, col) == 0:
                        zero_entries.append((row, col))
            
            for index in zero_entries:
                for prob, val in zip([0.9, 0.1], [2, 4]):
                    new_game = leaf.update_board(index, val)
                    new_node = PlayerNode(new_game, proba=prob/len(zero_entries), val=val, parent=leaf)
                    leaf.children.append(new_node)
        # if self.verbose >= 2:
        #     print(f'LEAF: {leaf.game.display_board()}')
        #     print(f'AVAILABLE MOVES: {leaf.game.get_available_moves()}')
                

        return leaf.children[0]


    def _simulate(self, leaf):
        """ Rollout a game from the given node """

        if self.verbose >= 2:
            print()
            print(f'board in simulation:')
            leaf.game.display_board()

        game = leaf.game.copy()
        if isinstance(leaf, AdversaryNode):
            if len(game.get_available_moves()) == 0:
                return game.score
            game._add_new_tile()
            
        while len(game.get_available_moves()) != 0:
            move = random.choice(game.get_available_moves())
            game._apply_move(move)
            game._add_new_tile()
        return game.score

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
            
            
