"""Базовый метод сравнения: равномерный случайный поиск (random search)."""
from __future__ import annotations
import time
import numpy as np

from .ga import RunResult


def random_search(problem, budget: int, seed: int, batch: int = 50) -> RunResult:
    """Случайная выборка из области поиска при том же бюджете обращений."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    best_x, best_f = None, float("inf")
    h_evals, h_best = [], []

    while problem.n_evals < budget:
        n = min(batch, budget - problem.n_evals)
        X = rng.uniform(problem.lb, problem.ub, size=(n, problem.d))
        f = problem(X)
        b = int(np.argmin(f))
        if f[b] < best_f:
            best_f, best_x = float(f[b]), X[b].copy()
        h_evals.append(problem.n_evals)
        h_best.append(best_f)

    return RunResult(seed, best_x, best_f, problem.n_evals, len(h_evals),
                     time.perf_counter() - t0,
                     np.asarray(h_evals), np.asarray(h_best),
                     np.full(len(h_evals), np.nan),
                     {"method": "random_search", "batch": batch})