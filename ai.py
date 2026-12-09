"""
NEAT 학습, 학습 결과 저장/불러오기, 학습 기록(그래프) 담당.

- neat-python 0.92 ~ 2.x 어느 버전에서도 동작한다 (config.txt에 no_fitness_termination 추가).
- 가장 잘한 공룡의 뇌를 models/best_dino.json 에 저장한다.
  pickle 대신 JSON을 쓰기 때문에 neat-python 버전이 달라도 불러올 수 있고,
  메모장으로 열어 신경망 구조(연결과 가중치)를 직접 볼 수 있다.
"""
import csv
import json
import math
import os
import time

import game

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(BASE_DIR, 'config.txt')
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'best_dino.json')
RESULTS_DIR = os.path.join(BASE_DIR, 'results')

MAX_FRAMES = 6000          # 한 세대 최대 길이 (60fps 기준 100초). 끝까지 살아남으면 '완주'
FITNESS_PER_FRAME = 0.1    # 적합도 = 살아남은 프레임 * 0.1 + 지나간 장애물 수


# ------------------------------------------------------------
# 저장된 뇌(JSON)로 돌아가는 신경망 - neat 라이브러리 없이도 동작
# ------------------------------------------------------------
def _tanh(z):
    # neat-python의 tanh_activation과 같은 식
    z = max(-60.0, min(60.0, 2.5 * z))
    return math.tanh(z)


class SavedNet:
    def __init__(self, data):
        self.inputs = data['inputs']
        self.outputs = data['outputs']
        self.nodes = [(n['id'], n['bias'], n['response'], [(l[0], l[1]) for l in n['links']])
                      for n in data['nodes']]
        self.info = data.get('info', {})

    def activate(self, values):
        v = {k: 0.0 for k in self.outputs}
        v.update(zip(self.inputs, values))
        for node, bias, response, links in self.nodes:
            s = sum(v.get(i, 0.0) * w for i, w in links)
            v[node] = _tanh(bias + response * s)
        return [v[k] for k in self.outputs]


def net_to_dict(net, info):
    """neat 신경망 객체 -> JSON으로 저장할 수 있는 dict."""
    nodes = []
    for node, act, agg, bias, response, links in net.node_evals:
        nodes.append({'id': node, 'bias': bias, 'response': response,
                      'links': [[i, w] for i, w in links]})
    return {'inputs': list(net.input_nodes), 'outputs': list(net.output_nodes),
            'nodes': nodes, 'info': info}


def save_model(net, info, path=None):
    path = path or MODEL_PATH
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(net_to_dict(net, info), f, indent=1)


def load_model(path=None):
    path = path or MODEL_PATH
    if not os.path.exists(path):
        return None
    with open(path, encoding='utf-8') as f:
        return SavedNet(json.load(f))


# ------------------------------------------------------------
# NEAT 학습
# ------------------------------------------------------------
def load_config(path=None):
    path = path or CONFIG_PATH
    import neat
    return neat.config.Config(neat.DefaultGenome, neat.DefaultReproduction,
                              neat.DefaultSpeciesSet, neat.DefaultStagnation, path)


class Trainer:
    """
    세대 하나를 평가하는 함수(eval_genomes)를 제공한다.
    on_frame 콜백을 넘기면 매 프레임 화면을 그릴 수 있고(main.py),
    넘기지 않으면 화면 없이 최대 속도로 학습한다(headless).
    """

    def __init__(self, config, birds=True, on_frame=None, seed=None, log_name='training_log'):
        self.config = config
        self.birds = birds
        self.on_frame = on_frame
        self.seed = seed
        self.generation = 0
        self.history = []              # 세대별 기록
        self.best_score = 0
        self.log_name = log_name
        self.stopped = False

    def eval_genomes(self, genomes, config):
        import neat
        self.generation += 1
        seed = None if self.seed is None else self.seed + self.generation
        world = game.World(seed=seed, birds=self.birds)
        runners = []                   # (genome, net, dino)
        for _, g in genomes:
            g.fitness = 0.0
            runners.append((g, neat.nn.FeedForwardNetwork.create(g, config), game.Dino()))

        while world.frame < MAX_FRAMES and any(d.alive for _, _, d in runners):
            world.update()
            for g, net, dino in runners:
                if dino.alive:
                    game.apply_action(dino, net.activate(game.sensors(world, dino)))
                    world.step_dino(dino)
            if self.on_frame is not None:
                if self.on_frame(self, world, runners) is False:   # 사용자가 학습 중단
                    self.stopped = True
                    break

        for g, net, dino in runners:
            g.fitness = dino.frames_alive * FITNESS_PER_FRAME + dino.passed

        self._record(world, runners)
        if self.stopped:
            raise KeyboardInterrupt

    def _record(self, world, runners):
        fits = [g.fitness for g, _, _ in runners]
        best_g, best_net, best_dino = max(runners, key=lambda r: r[0].fitness)
        best_score = best_dino.frames_alive // 6
        row = {'generation': self.generation,
               'max_fitness': round(max(fits), 2),
               'mean_fitness': round(sum(fits) / len(fits), 2),
               'best_score': best_score,
               'best_passed': best_dino.passed,
               'completed': int(best_dino.frames_alive >= MAX_FRAMES)}
        self.history.append(row)
        # 지금까지 가장 잘한 공룡이면 바로 저장 (중간에 꺼도 결과가 남는다)
        if best_score > self.best_score:
            self.best_score = best_score
            save_model(best_net, {'generation': self.generation, 'score': best_score,
                                  'passed': best_dino.passed, 'birds': self.birds,
                                  'saved_at': time.strftime('%Y-%m-%d %H:%M:%S')})
        self.save_log()

    def save_log(self):
        os.makedirs(RESULTS_DIR, exist_ok=True)
        path = os.path.join(RESULTS_DIR, self.log_name + '.csv')
        with open(path, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(self.history[0].keys()))
            w.writeheader()
            w.writerows(self.history)
        return path


def train(generations=30, birds=True, on_frame=None, seed=None, log_name='training_log'):
    import neat
    config = load_config()
    population = neat.Population(config)
    population.add_reporter(neat.StdOutReporter(False))
    trainer = Trainer(config, birds=birds, on_frame=on_frame, seed=seed, log_name=log_name)
    try:
        population.run(trainer.eval_genomes, generations)
    except KeyboardInterrupt:
        pass
    if trainer.history:
        save_graph(trainer.history, log_name)
    return trainer


def save_graph(history, name='training_log'):
    """세대별 최고/평균 적합도 그래프를 results/ 에 PNG로 저장."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('matplotlib이 없어 그래프는 건너뜀 (pip install matplotlib)')
        return None
    gens = [r['generation'] for r in history]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(gens, [r['max_fitness'] for r in history], color='#257de0', linewidth=2,
            marker='o', markersize=5, label='Best fitness')
    ax.plot(gens, [r['mean_fitness'] for r in history], color='#f47230', linewidth=2,
            marker='o', markersize=5, label='Mean fitness')
    ax.axhline(MAX_FRAMES * FITNESS_PER_FRAME, linestyle='--', linewidth=1, color='#999999',
               label='Full course (100 s)')
    ax.set_xlabel('Generation')
    ax.set_ylabel('Fitness')
    ax.set_title('NEAT training progress', loc='left')
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.grid(axis='y', color='#e6e6e6')
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, name + '.png')
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


if __name__ == '__main__':
    # 화면 없이 빠르게 학습:  python ai.py 30
    import sys
    gens = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    t = train(generations=gens)
    print(f"\n학습 끝: 최고 점수 {t.best_score}, 모델 저장 위치 {MODEL_PATH}")
