"""Эволюционные операторы для вещественного кодирования.

Все ключевые операторы реализованы вручную; numpy используется только
как библиотека численных вычислений и генерации случайных чисел.
"""
from __future__ import annotations
import numpy as np


def tournament(rng: np.random.Generator, fitness: np.ndarray,
               n_winners: int, k: int = 3) -> np.ndarray:
    """Турнирная селекция: k случайных кандидатов, побеждает лучший (минимум)."""
    cand = rng.integers(0, fitness.size, size=(n_winners, k))
    rows = np.arange(n_winners)
    return cand[rows, np.argmin(fitness[cand], axis=1)]


def blx_alpha(rng: np.random.Generator, p1: np.ndarray, p2: np.ndarray,
              alpha: float = 0.5) -> np.ndarray:
    """BLX-alpha: потомок ~ U[min - alpha*I, max + alpha*I], I = |p1 - p2|.

    Расширяет интервал родителей в обе стороны -> поисковая рекомбинация,
    помогает двигаться вдоль изогнутой долины.
    """
    lo, hi = np.minimum(p1, p2), np.maximum(p1, p2)
    span = hi - lo
    return rng.uniform(lo - alpha * span, hi + alpha * span)


def gaussian_mutation(rng: np.random.Generator, children: np.ndarray,
                      p_m: float, sigma: float) -> np.ndarray:
    """Погенная гауссовская мутация: каждый ген мутирует независимо с p_m.

    Возвращает маску особей, у которых мутировал хотя бы один ген
    (нужна для правила 1/5 при адаптации sigma).
    """
    mask = rng.random(children.shape) < p_m
    children += mask * rng.normal(0.0, sigma, children.shape)
    return mask.any(axis=1)