import pygame
import numpy as np
import random
import config
from game import Game2048

# Initialize Pygame
pygame.init()

# Conversion dictionary for key presses
conversion_dict = {pygame.K_LEFT: 3, pygame.K_RIGHT: 1, pygame.K_UP: 2, pygame.K_DOWN: 0}

# Set up the screen
screen = pygame.display.set_mode((config.WIDTH, config.HEIGHT))
pygame.display.set_caption("2048")

# Load font
FONT = pygame.font.Font(None, 50)


def draw_grid(game):
    screen.fill(config.BACKGROUND_COLOR)

    for row in range(config.GRID_SIZE):
        for col in range(config.GRID_SIZE):
            value = int(game.display_board()[row, col])
            color = config.COLORS.get(value, (60, 58, 50))
            rect = pygame.Rect(col * config.CELL_SIZE + config.PADDING, row * config.CELL_SIZE + config.PADDING + 100, config.CELL_SIZE - config.PADDING * 2, config.CELL_SIZE - config.PADDING * 2)
            pygame.draw.rect(screen, color, rect, border_radius=8)

            if value != 0:
                text = FONT.render(str(value), True, config.TEXT_COLOR if value < 8 else (255, 255, 255))
                text_rect = text.get_rect(center=rect.center)
                screen.blit(text, text_rect)

    # Draw Score
    score_text = FONT.render(f"Score: {game.score}", True, (255, 255, 255))
    screen.blit(score_text, (20, 20))

    # Game Over Message
    if game.game_over:
        game_over_text = FONT.render("Game Over!", True, (255, 0, 0))
        screen.blit(game_over_text, (config.WIDTH // 2 - 80, config.HEIGHT // 2 - 50))

# Main loop
def main():
    game = Game2048()
    clock = pygame.time.Clock()

    running = True
    while running:
        screen.fill(config.BACKGROUND_COLOR)
        draw_grid(game)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            elif event.type == pygame.KEYDOWN:
                if event.key in conversion_dict:
                    game._apply_move(conversion_dict[event.key])
                elif event.key == pygame.K_r:  # Reset game
                    game.reset_game()

        pygame.display.flip()
        clock.tick(10)

    pygame.quit()

if __name__ == "__main__":
    main()
