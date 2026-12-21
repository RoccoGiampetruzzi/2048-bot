BACKGROUND_COLOR = (187, 173, 160)
GRID_COLOR = (205, 193, 180)
TEXT_COLOR = (119, 110, 101)
COLORS = {
    0: (205, 193, 180), 2: (238, 228, 218), 4: (237, 224, 200), 8: (242, 177, 121),
    16: (245, 149, 99), 32: (246, 124, 95), 64: (246, 94, 59),
    128: (237, 207, 114), 256: (237, 204, 97), 512: (237, 200, 80),
    1024: (237, 197, 63), 2048: (237, 194, 46)
}

WIDTH, HEIGHT = 400, 500
GRID_SIZE = 4
CELL_SIZE = 100
PADDING = 10


import pickle

# Load dictionary from pickle file
with open("move_data.pkl", "rb") as f:
    OPS = pickle.load(f)
    
    
N_ITERATIONS = 20
DEPTH = 20
N_GAMES = 50