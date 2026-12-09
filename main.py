"""
Chrome Dino AI+  (원본: https://github.com/000Nobody/Chrome-Dinosaur-AI)

실행:  python main.py
메뉴
  1  사람 플레이          SPACE/↑ 점프, ↓ 숙이기
  2  사람 vs AI 대결      저장된 AI와 같은 코스를 동시에 달린다
  3  AI 시연              저장된 최고 AI가 플레이 (L: AI 시야 선, 1~3: 배속)
  4  AI 학습 (NEAT)       1~4: 배속, V: 화면 끄고 초고속 학습, ESC: 중단 후 저장
공통: P 스크린샷 저장 (screenshots/), ESC 메뉴로
"""
import json
import os
import sys
import time

import pygame

import ai
import game
import render

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
HIGHSCORE_PATH = os.path.join(BASE_DIR, 'highscore.json')
SHOT_DIR = os.path.join(BASE_DIR, 'screenshots')
FPS = 60


# ------------------------------------------------------------
# 공통 도우미
# ------------------------------------------------------------
def load_highscore():
    try:
        with open(HIGHSCORE_PATH, encoding='utf-8') as f:
            return json.load(f).get('human', 0)
    except (OSError, ValueError):
        return 0


def save_highscore(score):
    with open(HIGHSCORE_PATH, 'w', encoding='utf-8') as f:
        json.dump({'human': score}, f)


def screenshot(screen):
    os.makedirs(SHOT_DIR, exist_ok=True)
    path = os.path.join(SHOT_DIR, time.strftime('shot_%Y%m%d_%H%M%S.png'))
    pygame.image.save(screen, path)
    print('스크린샷 저장:', path)


def quit_game():
    pygame.quit()
    sys.exit()


def common_key(event, screen):
    """모든 화면에서 공통으로 쓰는 키. 처리했으면 True."""
    if event.type == pygame.QUIT:
        quit_game()
    if event.type == pygame.KEYDOWN and event.key == pygame.K_p:
        screenshot(screen)
        return True
    return False


def message(r, clock, title, lines):
    """안내 화면을 띄우고 아무 키나 누를 때까지 기다린다."""
    while True:
        clock.tick(30)
        for e in pygame.event.get():
            if common_key(e, r.screen):
                continue
            if e.type == pygame.KEYDOWN:
                return
        r.background()
        r.banner(title, lines + ['', 'Press any key'])
        r.flip()


# ------------------------------------------------------------
# 메뉴
# ------------------------------------------------------------
def menu(r, clock):
    model = ai.load_model()
    info = (f"Saved AI: generation {model.info.get('generation', '?')}, score {model.info.get('score', '?')}"
            if model else 'Saved AI: none (train with 4)')
    items = ['1   Play', '2   You vs AI', '3   Watch trained AI', '4   Train AI (NEAT)', 'ESC Quit']
    demo = game.World(seed=int(time.time()), birds=False)   # 메뉴 뒤에서 흐르는 배경
    while True:
        clock.tick(FPS)
        for e in pygame.event.get():
            if common_key(e, r.screen):
                continue
            if e.type == pygame.KEYDOWN:
                if e.key == pygame.K_ESCAPE:
                    quit_game()
                for n, key in enumerate((pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4), start=1):
                    if e.key in (key, getattr(pygame, f'K_KP{n}')):
                        return n
        demo.update()
        r.background()
        r.obstacles(demo)
        r.text('CHROME DINO AI+', (game.WIDTH // 2, 30), r.big, center=True)
        for i, item in enumerate(items):
            r.text(item, (game.WIDTH // 2 - 130, 105 + 30 * i), r.font)
        r.text(f'High score: {load_highscore()}    {info}', (game.WIDTH // 2, 420), r.font, render.GRAY, center=True)
        r.text('SPACE/UP jump   DOWN duck   P screenshot   ESC back', (game.WIDTH // 2, 455), r.font,
               render.LIGHT, center=True)
        r.flip()


# ------------------------------------------------------------
# 1, 2: 사람 플레이 / 사람 vs AI
# ------------------------------------------------------------
def play(r, clock, vs_ai=False):
    net = ai.load_model() if vs_ai else None
    if vs_ai and net is None:
        message(r, clock, 'No trained AI yet', ['Train the AI first (menu 4).'])
        return

    def new_round():
        return game.World(), game.Dino(), (game.Dino() if vs_ai else None)

    world, me, bot = new_round()
    state = 'ready'                    # ready -> run -> over
    high = load_highscore()
    show_lines = False
    result = ''

    while True:
        clock.tick(FPS)
        for e in pygame.event.get():
            if common_key(e, r.screen):
                continue
            if e.type != pygame.KEYDOWN:
                continue
            if e.key == pygame.K_ESCAPE:
                return
            if e.key == pygame.K_l:
                show_lines = not show_lines
            jump_key = e.key in (pygame.K_SPACE, pygame.K_UP, pygame.K_w)
            if state == 'ready' and jump_key:
                state = 'run'
            elif state == 'run' and jump_key:
                me.jump()
            elif state == 'over' and (e.key == pygame.K_r or jump_key):
                world, me, bot = new_round()
                state = 'run'

        if state == 'run':
            keys = pygame.key.get_pressed()
            me.duck(keys[pygame.K_DOWN] or keys[pygame.K_s])
            world.update()
            if bot is not None and bot.alive:
                game.apply_action(bot, net.activate(game.sensors(world, bot)))
                world.step_dino(bot)
            world.step_dino(me)
            if not me.alive:
                state = 'over'
                my_score = me.frames_alive // 6
                if my_score > high:
                    high = my_score
                    save_highscore(high)
                if vs_ai:
                    if bot.alive:
                        result = 'AI WINS'
                    else:
                        result = 'YOU WIN!' if me.frames_alive > bot.frames_alive else 'AI WINS'

        # ---- 그리기 ----
        r.background()
        r.obstacles(world)
        if bot is not None:
            r.dino(bot, label='AI' if bot.alive else 'AI (out)')
            if show_lines:
                r.sensor_line(world, bot)
        r.dino(me, tint=render.BLUE, label='YOU' if vs_ai else None)
        if not me.alive:               # 죽은 내 공룡도 결과 화면에서 보이게
            r.dino(me, tint=render.RED, label='YOU' if vs_ai else '')
        right = [f'HI {high:05d}', f'{me.frames_alive // 6:05d}']
        if bot is not None:
            right.append(f'AI {bot.frames_alive // 6:05d}')
        r.hud([f'Speed {world.speed:.1f}'], right)
        if state == 'ready':
            r.banner('Press SPACE to start', ['SPACE/UP jump    DOWN duck    ESC menu'])
        elif state == 'over':
            color = render.GREEN if result.startswith('YOU') else render.RED
            r.banner(result or 'GAME OVER', [f'Score {me.frames_alive // 6}', 'R / SPACE retry    ESC menu'],
                     color if vs_ai else render.BLACK)
        r.flip()


# ------------------------------------------------------------
# 3: 저장된 AI 시연
# ------------------------------------------------------------
def watch(r, clock):
    net = ai.load_model()
    if net is None:
        message(r, clock, 'No trained AI yet', ['Train the AI first (menu 4).'])
        return
    world, bot = game.World(), game.Dino()
    show_lines, speedup, dead_timer = True, 1, 0
    while True:
        clock.tick(FPS)
        for e in pygame.event.get():
            if common_key(e, r.screen):
                continue
            if e.type == pygame.KEYDOWN:
                if e.key == pygame.K_ESCAPE:
                    return
                if e.key == pygame.K_l:
                    show_lines = not show_lines
                if e.key in (pygame.K_1, pygame.K_2, pygame.K_3):
                    speedup = {pygame.K_1: 1, pygame.K_2: 2, pygame.K_3: 4}[e.key]
                if e.key == pygame.K_r:
                    world, bot, dead_timer = game.World(), game.Dino(), 0
        for _ in range(speedup):
            if bot.alive:
                world.update()
                game.apply_action(bot, net.activate(game.sensors(world, bot)))
                world.step_dino(bot)
        if not bot.alive:
            dead_timer += 1
            if dead_timer > FPS * 2:   # 2초 뒤 새 코스로 다시 시작
                world, bot, dead_timer = game.World(), game.Dino(), 0
        r.background()
        r.obstacles(world)
        r.dino(bot, label='AI' if bot.alive else 'AI (out)')
        if show_lines:
            r.sensor_line(world, bot)
        r.hud([f'Speed {world.speed:.1f}   x{speedup}', 'L lines  1/2/3 speed  R restart  ESC menu'],
              [f'{bot.frames_alive // 6:05d}', f"Trained gen {net.info.get('generation', '?')}"])
        r.flip()


# ------------------------------------------------------------
# 4: AI 학습
# ------------------------------------------------------------
class TrainView:
    """ai.Trainer가 매 프레임 호출한다. 키 처리 + 화면 그리기."""
    SPEEDS = {pygame.K_1: 1, pygame.K_2: 2, pygame.K_3: 5, pygame.K_4: 20}

    def __init__(self, r, clock):
        self.r, self.clock = r, clock
        self.speedup = 1
        self.draw = True
        self.count = 0

    def __call__(self, trainer, world, runners):
        self.count += 1
        if not self.draw and self.count % 300:      # 화면 끔: 300프레임마다 한 번만 이벤트 확인
            return True
        if self.draw and self.count % self.speedup:
            return True
        for e in pygame.event.get():
            if common_key(e, self.r.screen):
                continue
            if e.type == pygame.KEYDOWN:
                if e.key == pygame.K_ESCAPE:
                    return False
                if e.key in self.SPEEDS:
                    self.speedup = self.SPEEDS[e.key]
                if e.key == pygame.K_v:
                    self.draw = not self.draw
        r = self.r
        alive = [d for _, _, d in runners if d.alive]
        last = trainer.history[-1] if trainer.history else None
        r.background()
        if self.draw:
            self.clock.tick(FPS)
            r.obstacles(world)
            for d in alive:
                r.dino(d)
        else:
            r.banner('Fast training (screen off)', ['Press V to show the game again'])
        r.hud([f'Generation {trainer.generation}    Alive {len(alive)}/{len(runners)}',
               f'Speed x{self.speedup if self.draw else "MAX"}   1-4 speed  V screen  ESC stop & save'],
              [f'{world.score:05d}', f'Best so far {trainer.best_score}',
               f"Last gen best {last['best_score']}" if last else ''])
        r.flip()
        return True


def train_screen(r, clock):
    view = TrainView(r, clock)
    trainer = ai.train(generations=50, on_frame=view)
    lines = [f'Generations: {trainer.generation}    Best score: {trainer.best_score}',
             'Best AI saved to models/best_dino.json',
             'Graph and log saved to results/']
    message(r, clock, 'Training finished', lines)


def main():
    pygame.init()
    screen = pygame.display.set_mode((game.WIDTH, game.HEIGHT))
    pygame.display.set_caption('Chrome Dino AI+')
    r = render.Renderer(screen)
    clock = pygame.time.Clock()
    while True:
        choice = menu(r, clock)
        if choice == 1:
            play(r, clock)
        elif choice == 2:
            play(r, clock, vs_ai=True)
        elif choice == 3:
            watch(r, clock)
        elif choice == 4:
            train_screen(r, clock)


if __name__ == '__main__':
    main()
