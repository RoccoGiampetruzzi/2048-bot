
import numpy as np
# from tuplebot import Board, UP, RIGHT, DOWN, LEFT, action_name
# from tuplebot import IllegalAction, GameOver
from game import Game2048
from pathlib import Path
import pickle
from collections import namedtuple
import time




class NTupleNetBot:
    def __init__(self, tuples):

        self.TUPLES = tuples
        self.MAX_TILE_SIZE = 15
        self.LUTS = self._initialize_LUTS(tuples)

    def _initialize_LUTS(self, tuples):
        """
        Initialize the Look Up Tables (LUTs) for the given tuples.
        Each LookUp Table is a numpy array of size (MAX_TILE_SIZE + 1) ** len(tuple), because each tile can have
        (MAX_TILE_SIZE + 1) possible values, namely 0 and all the power of 2 from 1 to MAX_TILE_SIZE.
        
        """

        LUTs = []
        
        for tp in tuples:
            LUTs.append(np.zeros((self.MAX_TILE_SIZE + 1) ** len(tp)))

        return LUTs
    
    def _tuple_id(self, tile_values):
        """
        Convert a list of tile values to a unique integer.
        The integer is the index of the tile tuple in the LUT.
        The fastes way to do it is to assign the position:

                    sum_{i = 0 to |tile_values|} (tile_value_i * self.MAX_TILE_SIZE ** i)
        """
        
        tile_values = tile_values[::-1]
       
        for v in tile_values:
            if v >= self.MAX_TILE_SIZE:
                raise ValueError(f"digit {v} should be smaller than the base {self.MAX_TILE_SIZE}")
        
        return sum([(tile_values[i] * self.MAX_TILE_SIZE ** i) 
                   for i in range(len(tile_values))])
    
    def V_value(self, board):
        """
        Compute the V-value of the board. The V-value is the average of the values of the tuples of the 
        N-Tuple Network in the board.
        """
        
        values = []
        
        for tp, LUT in zip(self.TUPLES, self.LUTS):

            tiles_in_tp = [extract_value(board,i) for i in tp]
            tp_idex = self._tuple_id(tiles_in_tp)
            
            v = LUT[tp_idex]

            values.append(v)
        
        return np.mean(values)
    

    def _update_V_value(self, board, delta):
        """
        Update step of the V-value of the board with the delta using the TD(0) algorithm.
        """

        for tp, LUT in zip(self.TUPLES, self.LUTS):

            tiles_in_tp = [extract_value(board,i) for i in tp]
            tp_idex = self._tuple_id(tiles_in_tp)
            
            if delta is not None:
                LUT[tp_idex] += delta


    def _evaluate(self, s, a):
        """compute the Q-value of the action a on the state s"""

        b = Game2048(s)

        # if a not in b.get_available_moves():
        #     return 0
    
        _ , r = b._apply_move(a)
        s_after = b.board
        
        return r + self.V_value(s_after)
    
    def best_action(self, s, available_actions):
        """returns the action with the highest expected total rewards on the state (s)"""

        a_best, r_best = None, -1

        for a in available_actions:
            r = self._evaluate(s, a)
            if r > r_best:
                r_best, a_best = r, a

        return a_best
    
    def _learn(self, s_after, s_next, a_next, s_next_after, r_next, alpha = 0.1, debug = False):
        """Update the V-value of the state s_after using the TD(0) algorithm"""

        delta = r_next + self.V_value(s_next_after) - self.V_value(s_after)
        self._update_V_value(s_after, alpha * delta)

        if debug:
            print(
                f"delta ({delta:.2f}) = r_next ({r_next:.2f}) + V(s_next_after) ({self.V_value(s_next_after):.2f}) - V(s_after) ({self.V_value(s_after):.2f})"
            )
            print(
                f"V(s_after) <- V(s_after) ({self.V(s_after):.2f}) + alpha * delta ({alpha} * {delta:.1f})"
            )
    
TransitionRecord = namedtuple("TransitionRecord", "s_after, s_next, a_next, s_next_after, r_next")
Match = namedtuple("Match", "transition_records game_score max_tile")

def play_single_game(agent, board=0):
    """Play a single game using the agent and save the states of the game to improve the agent"""

    game = Game2048(board)
    #reward_game = 0
    #n_moves = 0
    transition_record = []
    while True:

        if game.n_moves == 0:
            s_after = 0
            #print('inizio il game')
        else:
            s_after = game.board
            game._add_new_tile()
        
        if game.game_over_check():
            break
        
        s_next = game.board
        a_next = agent.best_action(s_next, game.get_available_moves())
        if a_next is None: ## TODO: non mi piace
            break
        s_next_after, r_next  = game._apply_move(a_next)
        #print('mossa fatta')

        game.n_moves += 1
        transition_record.append(
                TransitionRecord(s_after=s_after, s_next=s_next, a_next=a_next, 
                                 s_next_after=s_next_after, r_next=r_next)
            )
    
    mt = Match(
        transition_records=transition_record,
        game_score=game.score,
        max_tile=2 ** max([extract_value(game.board, i) for i in range(16)]),
    )

    update_agent(agent, mt)
    return mt



def update_agent(agent, match, alpha = 0.1):
    """Update the agent using the full match."""

    for tr in match.transition_records[:-1][::-1]:
        agent._learn(tr.s_after, tr.s_next, tr.a_next, tr.s_next_after, tr.r_next, alpha=alpha, debug=False)
    
    #print("agent updated")

def load_agent(path):
    return pickle.load(path.open("rb"))

def extract_value(board, i):
    """
    Extract the value of the tile at the index i from the board.
    """

    shift = 4 * i
    mask = 0xF 
    return (board >> shift) & mask


def display_numeric_board(board):
        
        def get_tile(board, i: int, j: int) -> int:
            shift = 4 * (i * 4 + j) 
            return (board >> shift) & 0xF 

        grid = np.zeros((4, 4), dtype=int)
        for row in range(4):
            for col in range(4):
                   
                grid[row, col] = (get_tile(board, row, col))
                
        print(grid)


def NTNBot_training(steps = 5000, episodes = 100, checkpoint_path = None):
    
    agent = None

    if checkpoint_path is not None:
        path = Path(checkpoint_path)
        
        n_games, agent = load_agent(path)
        print("load agent {}, {} games played".format(path.stem, n_games))

    if agent is None:
        print("initialize agent")
        n_games = 0
        agent = NTupleNetBot(TUPLES)

    print("start training")
    start_time = time.time()  

    try:
        for _ in range(steps):
            matches = []
            for _ in range(episodes):
                mt = play_single_game(agent, 0)
                matches.append(mt)
                n_games += 1

            # print statistics over the last episodes of games
            n2048 = sum([1 for mt in matches if mt.max_tile == 2048])
            mean_maxtile = np.mean([mt.max_tile for mt in matches])
            maxtile = max([mt.max_tile for mt in matches])
            mean_gamescore = np.mean([mt.game_score for mt in matches])

            # count the time passed
            elapsed_time = time.time() - start_time
            elapsed_minutes = int(elapsed_time // 60)
            elapsed_seconds = int(elapsed_time % 60)

            print(
                f"Game# {n_games}, "
                f"Time Elapsed: {elapsed_minutes}m {elapsed_seconds}s, "
                f"Mean Game Rewards: {mean_gamescore:.0f}, "
                f"Mean Max Tile: {mean_maxtile:.0f}, "
                f"2048 Rate: {n2048 / len(matches):.0%}, "
                f"Max Tile: {maxtile}"
            )


    except KeyboardInterrupt:
        print("training interrupted")
        
        if input("save the agent? (y/n)") == "y":
            path = f"tmp/NTNBot_{n_games}games.pkl"
            pickle.dump((n_games, agent), open(path, "wb"))
            print(f"agent saved to {path}")
        else:
            print("agent not saved")
        
        return


    print("training finished")
    directory = "final"
    path = f"{directory}/NTNBot_{n_games}games.pkl"
    pickle.dump((n_games, agent), open(path, "wb"))
    print("agent saved to", path)
    

    

TUPLES = [
    # horizontal 4-tuples
    [0, 1, 2, 3],
    [4, 5, 6, 7],
    [8, 9, 10, 11],
    [12, 13, 14, 15],
    # vertical 4-tuples
    [0, 4, 8, 12],
    [1, 5, 9, 13],
    [2, 6, 10, 14],
    [3, 7, 11, 15],
    # all 4-tile squares
    [0, 1, 4, 5],
    [4, 5, 8, 9],
    [8, 9, 12, 13],
    [1, 2, 5, 6],
    [5, 6, 9, 10],
    [9, 10, 13, 14],
    [2, 3, 6, 7],
    [6, 7, 10, 11],
    [10, 11, 14, 15],
]


if __name__ == "__main__":


    NTNBot_training(steps = 5000, episodes = 100, checkpoint_path = None)
