"""Вариант 19: функция «счастливая кошка» (Happy Cat) в записи таблицы ТЗ.

f(x) = |sum(x_i^2) - d|^(1/4) + (0.5*sum(x_i^2) + sum(x_i)) / d + 0.5
Область поиска по ТЗ: -20 <= x_i <= 20.
Глобальный минимум: f = 0 в точке x* = (-1, ..., -1).

Запись ТЗ эквивалентна канонической записи Beyer & Finck (PPSN XII, 2012)
[(||x||^2 - d)^2]^alpha при alpha = 1/8, т.к. (a^2)^(1/8) = |a|^(1/4).
Вычисление через модуль численно устойчивее (нет возведения в квадрат
больших величин на широкой области поиска).
"""
from __future__ import annotations
import numpy as np


class HappyCat:
    """Векторизованная фитнес-функция со счётчиком обращений (бюджет)."""

    f_opt = 0.0

    def __init__(self, d: int = 6, alpha: float = 0.125,
                 lower: float = -20.0, upper: float = 20.0):
        self.d = d
        self.alpha = alpha  # канонический параметр; показатель модуля = 2*alpha = 1/4
        self.lb = np.full(d, lower, dtype=float)
        self.ub = np.full(d, upper, dtype=float)
        self.x_opt = np.full(d, -1.0)
        self.n_evals = 0

    def __call__(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=float))
        self.n_evals += X.shape[0]          # каждая строка = одно обращение
        sq = np.einsum("ij,ij->i", X, X)    # ||x||^2
        lin = X.sum(axis=1)                 # sum(x_i)
        return np.abs(sq - self.d) ** (2.0 * self.alpha) + (0.5 * sq + lin) / self.d + 0.5

    def reset(self) -> None:
        self.n_evals = 0