"""
게임 규칙(로직)만 담은 파일.

원본은 게임 규칙, 화면 그리기, AI 학습이 main.py 한 파일에 섞여 있었다.
이 파일은 pygame을 전혀 쓰지 않기 때문에
  - 화면 없이도 AI를 빠르게 학습시킬 수 있고 (headless 학습)
  - 사람 플레이 / AI 학습 / 사람 vs AI 대결이 모두 같은 규칙을 공유한다.
"""
import random

# ------------------------------------------------------------
# 화면 크기와 물리 상수
# ------------------------------------------------------------
WIDTH, HEIGHT = 1000, 500
GROUND_Y = HEIGHT // 2 + 75          # 땅의 y 좌표 (원본과 동일: 325)

GRAVITY = 0.5                        # 원본과 동일
JUMP_VELOCITY = -11                  # 원본과 동일
FAST_FALL = 1.2                      # 공중에서 ↓를 누르면 빨리 떨어진다 (크롬 원작 동작)

START_SPEED = 7.0                    # 원본 시작 속도
MAX_SPEED = 14.0
ACCELERATION = 0.0025                # 프레임마다 속도 증가량 (약 47초에 최고 속도)

BIRD_START_FRAME = 900               # 약 15초(60fps) 뒤부터 새가 나온다
HITBOX_MARGIN = 6                    # 그림 테두리의 빈 공간만큼 충돌 판정을 줄인다


class Box:
    """충돌 판정용 사각형 (pygame.Rect 대신 사용해서 pygame 없이도 동작)."""

    def __init__(self, x, y, w, h):
        self.x, self.y, self.w, self.h = x, y, w, h

    @property
    def right(self):
        return self.x + self.w

    @property
    def bottom(self):
        return self.y + self.h

    def shrink(self, m):
        return Box(self.x + m, self.y + m, self.w - 2 * m, self.h - 2 * m)

    def overlaps(self, other):
        return (self.x < other.right and other.x < self.right and
                self.y < other.bottom and other.y < self.bottom)


class Dino:
    STAND_W, STAND_H = 80, 85        # 원본 공룡 크기
    DUCK_W, DUCK_H = 100, 50         # 숙였을 때 (새로 추가)

    def __init__(self, x=100):
        self.x = x
        self.bottom = GROUND_Y       # 발바닥 위치
        self.vy = 0.0
        self.ducking = False
        self.alive = True
        self.frames_alive = 0
        self.passed = 0              # 지나간 장애물 수
        self.last_obstacle = None    # 직전 프레임에 앞에 있던 장애물 (통과 판정용)

    # ---- 상태 ----
    @property
    def on_ground(self):
        return self.bottom >= GROUND_Y

    @property
    def width(self):
        return self.DUCK_W if self.ducking else self.STAND_W

    @property
    def height(self):
        return self.DUCK_H if self.ducking else self.STAND_H

    @property
    def y(self):
        return self.bottom - self.height

    def box(self):
        return Box(self.x, self.y, self.width, self.height)

    # ---- 조작 ----
    def jump(self):
        if self.on_ground:
            self.ducking = False
            self.vy = JUMP_VELOCITY

    def duck(self, pressed):
        if self.on_ground:
            self.ducking = pressed
        elif pressed:
            self.vy += FAST_FALL      # 공중에서 ↓ : 빠르게 착지

    # ---- 매 프레임 ----
    def update(self):
        if not self.alive:
            return
        self.vy += GRAVITY
        self.bottom += self.vy
        if self.bottom >= GROUND_Y:  # 땅에 닿으면 멈춤
            self.bottom = GROUND_Y
            self.vy = 0.0
        self.frames_alive += 1


class Obstacle:
    """장애물: 선인장(cactus) 또는 새(bird). 새는 높이에 따라 피하는 방법이 다르다."""

    def __init__(self, kind, x, y, w, h):
        self.kind = kind             # 'cactus', 'bird_low'(점프로 피함), 'bird_high'(숙여서 피함)
        self.x, self.y, self.w, self.h = float(x), y, w, h

    @property
    def is_bird(self):
        return self.kind.startswith('bird')

    @property
    def right(self):
        return self.x + self.w

    def box(self):
        return Box(self.x, self.y, self.w, self.h)

    def update(self, speed):
        self.x -= speed


def make_obstacle(kind, x):
    if kind == 'cactus_small':
        return Obstacle('cactus', x, GROUND_Y - 70, 40, 70)
    if kind == 'cactus_big':
        return Obstacle('cactus', x, GROUND_Y - 86, 50, 86)     # 원본 선인장 크기
    if kind == 'cactus_double':
        return Obstacle('cactus', x, GROUND_Y - 80, 90, 80)
    if kind == 'bird_low':
        return Obstacle('bird_low', x, GROUND_Y - 60, 60, 40)    # 서 있거나 숙여도 부딪힘 -> 점프
    if kind == 'bird_high':
        return Obstacle('bird_high', x, GROUND_Y - 110, 60, 40)  # 서 있으면 부딪힘 -> 숙이기
    raise ValueError(kind)


class World:
    """
    장애물 코스 하나. 여러 공룡(AI 50마리, 또는 사람+AI)이 같은 코스를 달린다.

    원본 버그 수정: 원본은 '공룡 한 마리가 선인장을 지날 때마다' 속도를 올려서
    살아 있는 공룡이 많을수록 게임이 빨라졌다. 여기서는 시간(프레임)에 따라서만
    속도가 오르므로 몇 마리가 달리든 난이도가 같다.
    """

    def __init__(self, seed=None, birds=True):
        self.rng = random.Random(seed)
        self.birds = birds
        self.frame = 0
        self.speed = START_SPEED
        self.obstacles = [make_obstacle('cactus_big', WIDTH + 100)]
        self.next_gap = self._random_gap()

    @property
    def score(self):
        return self.frame // 6       # 화면에 보여주는 점수 (약 10점/초)

    def _random_gap(self):
        # 속도가 빠를수록 간격을 넓혀서 '절대 못 피하는' 배치를 막는다
        return self.rng.randint(320, 700) + int(self.speed * 18)

    def _spawn(self):
        kinds = ['cactus_small', 'cactus_big', 'cactus_double']
        if self.birds and self.frame > BIRD_START_FRAME:
            kinds += ['bird_low', 'bird_high']
        self.obstacles.append(make_obstacle(self.rng.choice(kinds), WIDTH + 20))
        self.next_gap = self._random_gap()

    def update(self):
        self.frame += 1
        self.speed = min(MAX_SPEED, START_SPEED + self.frame * ACCELERATION)
        for o in self.obstacles:
            o.update(self.speed)
        # 원본 버그 수정: 반복문 도중 리스트에서 지우지 않고 새 리스트로 거른다
        self.obstacles = [o for o in self.obstacles if o.right > -20]
        if not self.obstacles or self.obstacles[-1].x < WIDTH - self.next_gap:
            self._spawn()

    def next_obstacle(self, dino):
        """공룡 앞에 있는 가장 가까운 장애물."""
        for o in self.obstacles:
            if o.right > dino.x:
                return o
        return None

    def collides(self, dino):
        hit = dino.box().shrink(HITBOX_MARGIN)
        return any(hit.overlaps(o.box().shrink(HITBOX_MARGIN // 2)) for o in self.obstacles)

    def step_dino(self, dino):
        """공룡 한 마리를 한 프레임 움직이고 충돌/통과를 처리한다."""
        if not dino.alive:
            return
        dino.update()
        if self.collides(dino):
            dino.alive = False
            return
        # 앞에 있는 장애물이 바뀌었다 = 하나를 통과했다
        current = self.next_obstacle(dino)
        if dino.last_obstacle is not None and current is not dino.last_obstacle:
            dino.passed += 1
        dino.last_obstacle = current


def sensors(world, dino):
    """
    AI에게 주는 입력 5개 (모두 0~1 근처로 정규화).

    원본 입력 2개: [공룡 y좌표, 선인장 윗면까지의 직선거리]
      -> 원본은 값의 크기가 수백 단위라 학습이 불안정했고, 속도/장애물 종류를 몰랐다.
    """
    o = world.next_obstacle(dino)
    if o is None:
        return [3.0, 0.0, 0.0, 0.0, world.speed / MAX_SPEED]
    # 장애물까지 '도착 시간' (프레임/30). 거리 대신 시간을 주면 속도가 바뀌어도 점프 타이밍이 같다
    gap = min(3.0, max(0.0, o.x - (dino.x + dino.width)) / world.speed / 30.0)
    top = (GROUND_Y - o.y) / 100.0                              # 장애물 윗면 높이
    low = (GROUND_Y - (o.y + o.h)) / 100.0                      # 장애물 아랫면 높이 (새는 떠 있음)
    height = (GROUND_Y - dino.bottom) / 100.0                   # 공룡이 뛰어오른 높이
    return [gap, top, low, height, world.speed / MAX_SPEED]


def apply_action(dino, outputs):
    """신경망 출력 2개 -> [점프, 숙이기]."""
    jump, duck = outputs[0] > 0.5, outputs[1] > 0.5
    if jump:
        dino.jump()
    dino.duck(duck and not jump)
