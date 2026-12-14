"""Канонический генетический алгоритм с вещественным кодированием.

Состав: турнирная селекция, BLX-alpha кроссовер, гауссовская мутация,
ремонт границ (клиппинг), элитизм, остановка по бюджету фитнес-вычислений.
Доп. задание: адаптивный масштаб мутации по правилу 1/5 (Рехенберг).
"""
from __future__ import annotations
from dataclasses import dataclass, asdict, field
import time
import numpy as np

from .operators import tournament, blx_alpha, gaussian_mutation


@dataclass
class GAConfig:
    pop_size: int = 100              # размер популяции (>= 30 по заданию)
    budget: int = 30_000             # лимит обращений к фитнес-функции
    p_crossover: float = 0.9         # вероятность кроссовера
    p_mutation: float | None = None  # вероятность мутации гена; None -> 1/d
    sigma0: float = 4.0              # начальный масштаб мутации (= 0.1*(u-l))
    adaptive_sigma: bool = False     # доп. задание: правило 1/5
    sigma_min: float = 1e-3          # нижний предел sigma
    sigma_max: float = 10.0          # верхний предел sigma
    adapt_every: int = 10            # период пересмотра sigma (поколений)
    adapt_up: float = 1.25           # множитель при доле успехов > 1/5
    adapt_down: float = 0.8          # множитель при доле успехов < 1/5
    success_target: float = 0.2      # целевая доля успешных мутаций (1/5)
    tournament_k: int = 3            # размер турнира
    n_elite: int = 2                 # число элитных особей
    blx_alpha: float = 0.5           # параметр BLX-alpha


@dataclass
class RunResult:
    seed: int
    best_x: np.ndarray
    best_f: float
    n_evals: int
    generations: int
    time_s: float
    history_evals: np.ndarray   # число обращений после каждого поколения
    history_best: np.ndarray    # best-so-far после каждого поколения
    history_sigma: np.ndarray   # текущая sigma после каждого поколения
    config: dict = field(default_factory=dict)


def run_ga(problem, cfg: GAConfig, seed: int) -> RunResult:
    """Один независимый запуск GA. Все случайности — от default_rng(seed)."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    d = problem.d
    p_m = cfg.p_mutation if cfg.p_mutation is not None else 1.0 / d
    sigma = cfg.sigma0

    # 1. Инициализация в допустимой области
    pop = rng.uniform(problem.lb, problem.ub, size=(cfg.pop_size, d))
    fit = problem(pop)
    b = int(np.argmin(fit))
    best_x, best_f = pop[b].copy(), float(fit[b])

    h_evals, h_best, h_sigma = [problem.n_evals], [best_f], [sigma]
    successes = trials = 0
    gen = 0

    while problem.n_evals < cfg.budget:
        gen += 1
        n_children = min(cfg.pop_size - cfg.n_elite,
                         cfg.budget - problem.n_evals)

        # 2. Отбор родителей (турнир)
        i1 = tournament(rng, fit, n_children, cfg.tournament_k)
        i2 = tournament(rng, fit, n_children, cfg.tournament_k)

        # 3. Рекомбинация BLX-alpha; без кроссовера — копия первого родителя
        children = blx_alpha(rng, pop[i1], pop[i2], cfg.blx_alpha)
        no_cross = rng.random(n_children) >= cfg.p_crossover
        children[no_cross] = pop[i1[no_cross]]

        # 4. Мутация + 5. ремонт границ (клиппинг в [lb, ub])
        mutated = gaussian_mutation(rng, children, p_m, sigma)
        np.clip(children, problem.lb, problem.ub, out=children)

        # 6. Оценка потомков
        fc = problem(children)

        # 7. Правило 1/5: успех = мутировавший потомок лучше лучшего из двух
        #    родителей (фитнес родителей уже известен — доп. оценок нет)
        if cfg.adaptive_sigma:
            improved = fc < np.minimum(fit[i1], fit[i2])
            successes += int(np.count_nonzero(mutated & improved))
            trials += int(np.count_nonzero(mutated))
            if gen % cfg.adapt_every == 0 and trials > 0:
                rate = successes / trials
                if rate > cfg.success_target:
                    sigma *= cfg.adapt_up
                elif rate < cfg.success_target:
                    sigma *= cfg.adapt_down
                sigma = float(np.clip(sigma, cfg.sigma_min, cfg.sigma_max))
                successes = trials = 0

        # 8. Элитизм: лучшие n_elite переходят в новое поколение без изменений
        elite = np.argsort(fit)[: cfg.n_elite]
        pop = np.vstack((pop[elite], children))
        fit = np.concatenate((fit[elite], fc))

        b = int(np.argmin(fit))
        if fit[b] < best_f:
            best_f, best_x = float(fit[b]), pop[b].copy()

        h_evals.append(problem.n_evals)
        h_best.append(best_f)
        h_sigma.append(sigma)

    return RunResult(seed, best_x, best_f, problem.n_evals, gen,
                     time.perf_counter() - t0,
                     np.asarray(h_evals), np.asarray(h_best),
                     np.asarray(h_sigma), asdict(cfg))