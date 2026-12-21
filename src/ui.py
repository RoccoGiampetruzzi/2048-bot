"""Pygame graphical interface for human play or watching a bot play 2048."""

import pygame

from src import config
from src.game import Game2048

KEY_TO_ACTION = {
    pygame.K_LEFT: config.LEFT,
    pygame.K_a: config.LEFT,
    pygame.K_RIGHT: config.RIGHT,
    pygame.K_d: config.RIGHT,
    pygame.K_UP: config.UP,
    pygame.K_w: config.UP,
    pygame.K_DOWN: config.DOWN,
    pygame.K_s: config.DOWN,
}


def draw_grid(screen, font, game: Game2048) -> None:
    """Render the current 2048 board and score onto the Pygame screen."""
    screen.fill(config.BACKGROUND_COLOR)
    grid = game.to_grid()

    for row in range(config.GRID_SIZE):
        for col in range(config.GRID_SIZE):
            value = int(grid[row, col])
            color = config.COLORS.get(value, (60, 58, 50))
            rect = pygame.Rect(
                col * config.CELL_SIZE + config.PADDING,
                row * config.CELL_SIZE + config.PADDING + 100,
                config.CELL_SIZE - config.PADDING * 2,
                config.CELL_SIZE - config.PADDING * 2,
            )
            pygame.draw.rect(screen, color, rect, border_radius=8)

            if value != 0:
                text_color = config.TEXT_COLOR if value < 8 else (255, 255, 255)
                text = font.render(str(value), True, text_color)
                screen.blit(text, text.get_rect(center=rect.center))

    score_text = font.render(f"Score: {game.score}", True, (255, 255, 255))
    screen.blit(score_text, (20, 20))

    if game.game_over:
        overlay = font.render("Game Over! (R)", True, (200, 30, 30))
        screen.blit(overlay, overlay.get_rect(center=(config.WIDTH // 2, 70)))


def run_ui(bot=None, delay_ms: int = 50) -> None:
    """Launch the Pygame window. If bot is None, allows keyboard control."""
    pygame.init()
    screen = pygame.display.set_mode((config.WIDTH, config.HEIGHT))
    title = f"2048 - {bot}" if bot is not None else "2048 - Human Play"
    pygame.display.set_caption(title)
    font = pygame.font.Font(None, 48)
    clock = pygame.time.Clock()

    game = Game2048()
    running = True

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_r:
                    game.reset_game()
                elif bot is None and not game.game_over and event.key in KEY_TO_ACTION:
                    game.step(KEY_TO_ACTION[event.key])

        if bot is not None and not game.game_over:
            move = bot.next_move(game)
            if move is not None:
                game.step(move)
            pygame.time.delay(delay_ms)

        draw_grid(screen, font, game)
        pygame.display.flip()
        clock.tick(30)

    pygame.quit()
