import pygame
import config
from utils import *
import os
import numpy as np
import math
import random
from game import Game2048
import numpy as np

import config

class PygameRenderer:
    def __init__(self, game, tile_size=100, grid_size=4):
        pygame.init()
        self.game = game
        self.tile_size = tile_size
        self.grid_size = grid_size
        self.screen_size = self.tile_size * self.grid_size + 200  # Extra space for score
        self.screen = pygame.display.set_mode((self.screen_size, self.screen_size))
        pygame.display.set_caption("2048 MCTS Simulation")
        self.font = pygame.font.Font(None, 50)  # Bigger font for better readability

    def render_board(self, game):
        """Draws the board using the latest game state."""
        self.screen.fill(config.BACKGROUND_COLOR)  # Background color

        board_2d = game.board.reshape(4, 4)  # Convert to 2D

        for row in range(4):
            for col in range(4):
                value = int(board_2d[row, col])  
                color = config.COLORS.get(value, (60, 58, 50))  # Default color if missing
                rect = pygame.Rect(
                    col * self.tile_size + config.PADDING,
                    row * self.tile_size + config.PADDING + 100,  # Offset for score
                    self.tile_size - config.PADDING * 2,
                    self.tile_size - config.PADDING * 2,
                )
                pygame.draw.rect(self.screen, color, rect, border_radius=8)

                if value > 0:
                    text_color = config.TEXT_COLOR if value < 8 else (255, 255, 255)
                    text = self.font.render(str(value), True, text_color)
                    text_rect = text.get_rect(center=rect.center)
                    self.screen.blit(text, text_rect)

        # ✅ Draw Score dynamically from the latest game instance
        score_text = self.font.render(f"Score: {game.score}", True, (255, 255, 255))
        self.screen.blit(score_text, (20, 20))

        pygame.display.flip()  # Refresh screen

    def update(self):
        """Handles events to keep the window responsive."""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                exit()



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
        if game_copy.board[position] != 0:
            raise Exception('INVALID POSITIONING BY ADVERSARY')
        game_copy.board[position] = value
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
            zero_entries = np.where(leaf.game.board == 0)[0]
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
        """Rollout a game from the given node with visualization."""

        renderer = PygameRenderer(leaf.game)  # Initialize pygame renderer
        renderer.render_board(leaf.game)
        #pygame.time.delay(500)  # Pause to visualize

        game = leaf.game.copy()

        if isinstance(leaf, AdversaryNode):
            if (game.board == 0).sum() == 0:
                return game.score
            game._add_new_tile()
        
        while len(game.get_available_moves()) != 0:
            move = random.choice(game.get_available_moves())
            game._apply_move(move)
            game._add_new_tile()
            #print('updating')
            # ✅ Ensure board updates immediately
            renderer.render_board(game)  
            pygame.event.pump()  # ✅ Keep pygame responsive
            pygame.display.update()  # ✅ Force display refresh
            pygame.time.delay(50)  # Slow down to see changes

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
            
game = Game2048(np.array([2, 2] + [0 for i in range(14)]), 0, 0)
c = MCTSBot(verbose=2)
print(c.next_move(game))