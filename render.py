"""화면 그리기 담당 (pygame). 게임 규칙은 game.py, AI는 ai.py에 있다."""
import os

import pygame

import game

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')    # 원본 버그 수정: 실행 위치와 상관없이 이미지/폰트를 찾는다

WHITE = (255, 255, 255)
BLACK = (30, 30, 30)
GRAY = (75, 75, 75)
LIGHT = (160, 160, 160)
BLUE = (40, 110, 230)
GREEN = (50, 170, 80)
RED = (215, 60, 60)


class Renderer:
    def __init__(self, screen):
        self.screen = screen
        self.dino_img = pygame.image.load(os.path.join(DATA_DIR, 'dinosaur.png')).convert_alpha()
        self.cactus_img = pygame.image.load(os.path.join(DATA_DIR, 'cactus.png')).convert_alpha()
        font_path = os.path.join(DATA_DIR, 'roboto.ttf')
        self.font = pygame.font.Font(font_path, 22)
        self.big = pygame.font.Font(font_path, 46)
        self.mid = pygame.font.Font(font_path, 30)
        self._cache = {}

    # ---------- 이미지 ----------
    def _img(self, kind, w, h, tint=None):
        key = (kind, w, h, tint)
        if key not in self._cache:
            base = self.dino_img if kind == 'dino' else self.cactus_img
            img = pygame.transform.scale(base, (w, h))
            if tint is not None:       # 사람 공룡은 파란색으로 구분
                img = img.copy()
                img.fill(tint, special_flags=pygame.BLEND_RGB_MAX)
            self._cache[key] = img
        return self._cache[key]

    # ---------- 그리기 ----------
    def background(self):
        self.screen.fill(WHITE)
        pygame.draw.line(self.screen, GRAY, (0, game.GROUND_Y), (game.WIDTH, game.GROUND_Y), 3)

    def obstacles(self, world):
        for o in world.obstacles:
            if o.is_bird:
                self.bird(o, world.frame)
            elif o.w >= 80:            # 선인장 두 개 붙은 것
                half = o.w // 2
                img = self._img('cactus', half, o.h)
                self.screen.blit(img, (o.x, o.y))
                self.screen.blit(img, (o.x + half, o.y))
            else:
                self.screen.blit(self._img('cactus', o.w, o.h), (o.x, o.y))

    def bird(self, o, frame):
        x, y, w, h = int(o.x), int(o.y), o.w, o.h
        cy = y + h // 2
        pygame.draw.ellipse(self.screen, GRAY, (x + 8, cy - 7, w - 16, 14))            # 몸통
        pygame.draw.polygon(self.screen, GRAY, [(x + 8, cy), (x, cy - 3), (x + 8, cy - 6)])  # 부리
        up = (frame // 10) % 2 == 0                                                       # 날갯짓
        tip = y if up else y + h
        pygame.draw.polygon(self.screen, GRAY, [(x + 20, cy), (x + 34, tip), (x + 42, cy)])

    def dino(self, dino, tint=None, label=None):
        if not dino.alive and label is None:
            return
        img = self._img('dino', dino.width, dino.height, tint)
        self.screen.blit(img, (dino.x, dino.y))
        if label:
            t = self.font.render(label, True, tint or BLACK)
            self.screen.blit(t, (dino.x + dino.width // 2 - t.get_width() // 2, dino.y - 28))

    def sensor_line(self, world, dino):
        """AI가 보는 정보(다음 장애물)를 선으로 표시 - 원본의 DRAW_LINES 옵션을 키(L)로 켜고 끌 수 있게 함."""
        o = world.next_obstacle(dino)
        if o is not None and dino.alive:
            pygame.draw.line(self.screen, GREEN, (dino.x + dino.width, dino.y + dino.height // 2),
                             (int(o.x), o.y), 2)

    def text(self, msg, pos, font=None, color=BLACK, center=False):
        surf = (font or self.font).render(msg, True, color)
        if center:
            pos = (pos[0] - surf.get_width() // 2, pos[1])
        self.screen.blit(surf, pos)

    def hud(self, lines, right=None):
        y = game.HEIGHT - 32 * len(lines) - 8
        for line in lines:
            self.text(line, (10, y))
            y += 32
        if right:
            for i, line in enumerate(right):
                surf = self.font.render(line, True, BLACK)
                self.screen.blit(surf, (game.WIDTH - surf.get_width() - 12, 10 + 30 * i))

    def banner(self, title, sub=None, color=BLACK):
        self.text(title, (game.WIDTH // 2, 110), self.big, color, center=True)
        if sub:
            for i, line in enumerate(sub if isinstance(sub, list) else [sub]):
                self.text(line, (game.WIDTH // 2, 175 + 34 * i), self.font, GRAY, center=True)

    def flip(self):
        pygame.display.flip()
