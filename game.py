import numpy as np
import random
import os 
import itertools
from utils import precompute_operations
import config

conversion_dict = {'a': 3,
                   's': 0,
                   'w': 2,
                   'd': 1,
}

class Game2048:
    def __init__(self, board, operations = None, n_moves = 0, score = 0):
        
        self.board = board
        self.n_moves = n_moves
        self.score = score
        self.max_tile = 0
        if board == 0:
            self._add_new_tile()
            self._add_new_tile()
        self.game_over = False
        self.operations = config.OPS
    
    def _row_to_int(self, row):
        result = 0
        for i in range(4):
            result |= (row[i] << (4 * i))
        return result
    
    def _get_tile(self, i: int, j: int) -> int:
        shift = 4 * (i * 4 + j) 
        return (self.board >> shift) & 0xF 
    
    def _update_row(self, row_as_list, row_index):
        for col in range(4):
            shift = 4 * (row_index * 4 + col)
            deletion = ~(0xF << shift)
            self.board &= deletion
            self.board |= (row_as_list[col] << shift)

    def _update_column(self, col_as_list, col_index):
        for row in range(4):
            shift = 4 * (row * 4 + col_index)
            deletion = ~(0xF << shift)
            self.board &= deletion
            self.board |= (col_as_list[row] << shift)

    
    def display_board(self):
        grid = np.zeros((4, 4), dtype=int)
        for row in range(4):
            for col in range(4):
                if self._get_tile(row, col):    
                    grid[row, col] = 2**(self._get_tile(row, col))
                else:
                    grid[row, col] = 0
        print(grid)
    
    def _add_new_tile(self, row = None, col = None, tile_value = None):
        empty_tiles = []
        for row in range(4):
            for col in range(4):
                if self._get_tile(row, col) == 0:
                    empty_tiles.append((row, col))
        if len(empty_tiles) == 0:
            raise Exception('Tried Adding a Tile to a Full Grid')
        
        if row is None or col is None or tile_value is None:
            row, col = random.choice(empty_tiles)
            tile_value = random.choices([1, 2], weights=[0.9, 0.1])[0]
        
        shift = (row * 4 + col) * 4             # We look for the row*4 + col slot, and each slot has 4 bits
        self.board |= (tile_value << shift)
    
    
    def _apply_move(self, move):
        move_score = 0

        if move == 0:       # DOWN
            for col_idx in range(4):
                line = tuple(self._get_tile(i, col_idx) for i in range(4))[::-1]
                new_line, score = self.operations[line]
                move_score += score
                self.max_tile = max(self.max_tile, max(new_line))
                self._update_column(new_line[::-1], col_idx)
        
        elif move == 1:       # RIGHT
            for row_idx in range(4):
                line = tuple(self._get_tile(row_idx, i) for i in range(4))[::-1]
                new_line, score= self.operations[line]
                move_score += score
                self.max_tile = max(self.max_tile, max(new_line))
                self._update_row(new_line[::-1], row_idx)
       
        elif move == 2:        # UP
            for col_idx in range(4):
                line = tuple(self._get_tile(i, col_idx) for i in range(4))
                new_line, score = self.operations[line]
                move_score += score
                self.max_tile = max(self.max_tile, max(new_line))
                self._update_column(new_line, col_idx)
        
        elif move == 3:      # LEFT
            for row_idx in range(4):
                line = tuple(self._get_tile(row_idx, i) for i in range(4))
                new_line, score = self.operations[line]
                move_score += score
                self.max_tile = max(self.max_tile, max(new_line))
                self._update_row(new_line, row_idx)
        
        else:
            print('Move not allowed. Try Again')
        
        self.score += move_score
        
        return self.board, move_score
        
        
    def reset_game(self):
        self.board = 0  
        self.n_moves = 0     
        self.score = 0
        self.game_over = False
    
    def play(self, player):
        if player != 'Bot':
            while 1:
                print(f'CURRENT SCORE: {self.score}')
                self.display_board()
                if self.game_over_check():
                    print(f'FINAL SCORE: {self.score}')
                    self.display_board()
                    return
                user_move = input("Pick a Move: ")
                if user_move == '':
                    print('Game Aborted')
                    return
                if user_move not in  ['a', 's', 'd', 'w']:
                    print('Invalid Move. Try Again')
                    continue
                move = conversion_dict[user_move]
                old_grid = self.board
                self._apply_move(move) 
                if self.board != old_grid:  # Only add a new tile if the board changed
                    self.n_moves += 1
                    self._add_new_tile()
                self.clear_screen() 
    
    # def get_available_moves(self):
    #     valid_moves = []
    #     for move in range(4):  # Try all moves (0: Down, 1: Right, 2: Up, 3: Left)
    #         temp_game = self.copy()
    #         temp_game._apply_move(move)  # Apply move
            
    #         if temp_game.board != self.board:  # Check if board changed
    #             valid_moves.append(move)  # Move is valid

    #     return valid_moves
    
    def get_available_moves(self):
        valid_moves = set()
        
        for row in range(4):
            for col in range(4):
                tile = self._get_tile(row, col)

                if tile:
                    if row < 3 and (self._get_tile(row + 1, col) == 0 or self._get_tile(row + 1, col) == tile):
                        valid_moves.add(0)  # DOWN
                    if col < 3 and (self._get_tile(row, col + 1) == 0 or self._get_tile(row, col + 1) == tile):
                        valid_moves.add(1)  # RIGHT
                    if row > 0 and (self._get_tile(row - 1, col) == 0 or self._get_tile(row - 1, col) == tile):
                        valid_moves.add(2)  # UP
                    if col > 0 and (self._get_tile(row, col - 1) == 0 or self._get_tile(row, col - 1) == tile):
                        valid_moves.add(3)  # LEFT

        return list(valid_moves)
    
    def game_over_check(self):
        return (len(self.get_available_moves()) == 0)

    
    def clear_screen(self):
        os.system('cls' if os.name == 'nt' else 'clear')
        
    def copy(self):
        return Game2048(self.board, self.operations, self.n_moves, self.score)

# a = Game2048(0)
# a.play('Ale')