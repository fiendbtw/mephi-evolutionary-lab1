"""Точка входа: полный набор экспериментов (серии) или одиночный запуск.

Примеры:
    python main.py                      # 3 серии по 20 запусков + графики
    python main.py --single --seed 42   # один запуск основной конфигурации
"""
from __future__ import annotations
import argparse
import json
import numpy as np

from evo import HappyCat, GAConfig, run_ga
from evo.experiments import run_series


def main() -> None:
    ap = argparse.ArgumentParser(description="ЛР №1: GA для функции Happy Cat (вариант 19)")
    ap.add_argument("--config", default="config.json", help="файл конфигурации экспериментов")
    ap.add_argument("--outdir", default="results", help="каталог результатов")
    ap.add_argument("--single", action="store_true", help="одиночный запуск вместо серии")
    ap.add_argument("--seed", type=int, default=20260, help="seed одиночного запуска")
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as fh:
        cfg = json.load(fh)

    if args.single:
        f = cfg["function"]
        prob = HappyCat(d=cfg["variant"]["d"], alpha=f["alpha"],
                        lower=f["lower"], upper=f["upper"])
        gc = GAConfig(budget=cfg["budget"], **cfg["series"][cfg["main_series"]]["ga"])
        r = run_ga(prob, gc, args.seed)
        print(f"seed={r.seed}  f_best={r.best_f:.6f}  evals={r.n_evals}  "
              f"generations={r.generations}  time={r.time_s:.2f}s")
        print("x_best =", np.round(r.best_x, 5))
        print(f"dist_to_opt={np.linalg.norm(r.best_x - prob.x_opt):.4f}  "
              f"groove_dev={abs(np.sum(r.best_x**2) - prob.d):.2e}")
        return

    summary = run_series(cfg, args.outdir)
    print(f"{'series':<14}{'best':>10}{'mean':>10}{'median':>10}{'std':>10}{'worst':>10}")
    for name, s in summary.items():
        f = s["final_f"]
        print(f"{name:<14}{f['best']:>10.4f}{f['mean']:>10.4f}{f['median']:>10.4f}"
              f"{f['std']:>10.4f}{f['worst']:>10.4f}")
    print(f"Результаты и графики: {args.outdir}/")


if __name__ == "__main__":
    main()