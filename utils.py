import numpy as np
import math
import itertools
import random
import config


def move(line_as_list):
        
    nonzero_entries = line_as_list[line_as_list!= 0]
    merged = []
    score = 0
    i = 0
    while i < len(nonzero_entries):
        if i < len(nonzero_entries) - 1 and nonzero_entries[i] == nonzero_entries[i + 1]:
            merged.append(nonzero_entries[i] + 1)
            score +=  2**(nonzero_entries[i] + 1)
            i += 1
        else:
            merged.append(nonzero_entries[i])
        i += 1
    return np.array(merged + [0] * (4 - len(merged))), score
        

def precompute_operations():
    operations = {}
    for row in itertools.product(range(16), repeat=4):
        row_list = np.array(row)
        merged_row, score = move(row_list)
        #self.operations[self._row_to_int(row)] = self._row_to_int(merged_row)
        operations[row] = [merged_row, score]
    return operations
            
def get_tile(board, i, j):
    shift = 4 * (i * 4 + j) 
    return (board >> shift) & 0xF 

def display_board(board):
    grid = np.zeros((4, 4), dtype=int)
    for row in range(4):
        for col in range(4):
            if get_tile(board, row, col):    
                grid[row, col] = 2**(get_tile(board, row, col))
            else:
                grid[row, col] = 0
    print(grid)

def add_new_tile(board, row = None, col = None, tile_value = None):
    empty_tiles = []
    for row in range(4):
        for col in range(4):
            if get_tile(board, row, col) == 0:
                empty_tiles.append((row, col))
    if len(empty_tiles) == 0:
        raise Exception('Tried Adding a Tile to a Full Grid')
    
    if row is None or col is None or tile_value is None:
        row, col = random.choice(empty_tiles)
        tile_value = random.choices([1, 2], weights=[0.9, 0.1])[0]
    
    shift = (row * 4 + col) * 4             # We look for the row*4 + col slot, and each slot has 4 bits
    board |= (tile_value << shift)
    return board

def update_row(board, row_as_list, row_index):
    for col in range(4):
        shift = 4 * (row_index * 4 + col)
        deletion = ~(0xF << shift)
        board &= deletion
        board |= (row_as_list[col] << shift)
    return board

def update_column(board, col_as_list, col_index):
    board = board
    for row in range(4):
        shift = 4 * (row * 4 + col_index)
        deletion = ~(0xF << shift)
        board &= deletion
        board |= (col_as_list[row] << shift)
    return board

def apply_move(board, move):
    move_score = 0
    if move == 0:       # DOWN
        for col_idx in range(4):
            line = tuple(get_tile(board, i, col_idx) for i in range(4))[::-1]
            new_line, score = config.OPS[line]
            board = update_column(board, new_line[::-1], col_idx)
            move_score += score
    
    elif move == 1:       # RIGHT
        for row_idx in range(4):
            line = tuple(get_tile(board, row_idx, i) for i in range(4))[::-1]
            new_line, score= config.OPS[line]
            board = update_row(board, new_line[::-1], row_idx)
            move_score += score
    elif move == 2:        # UP
        for col_idx in range(4):
            line = tuple(get_tile(board, i, col_idx) for i in range(4))
            new_line, score = config.OPS[line]
            board = update_column(board, new_line, col_idx)
            move_score += score
    elif move == 3:      # LEFT
        for row_idx in range(4):
            line = tuple(get_tile(board, row_idx, i) for i in range(4))
            new_line, score = config.OPS[line]
            board = update_row(board, new_line, row_idx)
            move_score += score
    else:
        print('Move not allowed. Try Again')

    return board, move_score


# def get_available_moves(board):
#     valid_moves = []
#     for move in range(4):  # Try all moves (0: Down, 1: Right, 2: Up, 3: Left)
#         new_board, _ = apply_move(board, move)  # Apply move
        
#         if board != new_board:  # Check if board changed
#             valid_moves.append(move)  # Move is valid

#     return valid_moves

# def get_available_moves(board):
#     valid_moves = []

#     # Check if we can move DOWN (0)
#     for col in range(4):
#         for row in range(3):
#             current_tile = get_tile(board, row, col)
#             below_tile = get_tile(board, row + 1, col)
#             if current_tile and (below_tile == 0 or below_tile == current_tile):
#                 valid_moves.append(0)
#                 break  # No need to check further, move is possible

#     # Check if we can move RIGHT (1)
#     for row in range(4):
#         for col in range(3):
#             current_tile = get_tile(board, row, col)
#             right_tile = get_tile(board, row, col + 1)
#             if current_tile and (right_tile == 0 or right_tile == current_tile):
#                 valid_moves.append(1)
#                 break

#     # Check if we can move UP (2)
#     for col in range(4):
#         for row in range(1, 4):
#             current_tile = get_tile(board, row, col)
#             above_tile = get_tile(board, row - 1, col)
#             if current_tile and (above_tile == 0 or above_tile == current_tile):
#                 valid_moves.append(2)
#                 break

#     # Check if we can move LEFT (3)
#     for row in range(4):
#         for col in range(1, 4):
#             current_tile = get_tile(board, row, col)
#             left_tile = get_tile(board, row, col - 1)
#             if current_tile and (left_tile == 0 or left_tile == current_tile):
#                 valid_moves.append(3)
#                 break

#     return valid_moves
def get_available_moves(board):
    valid_moves = set()
    
    for row in range(4):
        for col in range(4):
            tile = get_tile(board, row, col)

            if tile:
                if row < 3 and (get_tile(board, row + 1, col) == 0 or get_tile(board, row + 1, col) == tile):
                    valid_moves.add(0)  # DOWN
                if col < 3 and (get_tile(board, row, col + 1) == 0 or get_tile(board, row, col + 1) == tile):
                    valid_moves.add(1)  # RIGHT
                if row > 0 and (get_tile(board, row - 1, col) == 0 or get_tile(board, row - 1, col) == tile):
                    valid_moves.add(2)  # UP
                if col > 0 and (get_tile(board, row, col - 1) == 0 or get_tile(board, row, col - 1) == tile):
                    valid_moves.add(3)  # LEFT

    return list(valid_moves)

def compute_ucb(leaf):
    if leaf.parent is None:
        print('CANNOT COMPUTE UCB FOR THE ROOT')
        return None
    if leaf.N == 0:
        return math.inf
    return leaf.V/leaf.N + 2* math.sqrt((2 * math.log(leaf.parent.N)) /leaf.N)