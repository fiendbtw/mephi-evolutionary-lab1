"""Серии независимых запусков, статистика, графики и машиночитаемые результаты.

Отчёт по работе оформляется отдельным PDF-файлом; данный модуль генерирует
только данные: runs.csv, history_*.csv, summary.json и графики figures/*.png.
"""
from __future__ import annotations
import csv
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .benchmark import HappyCat
from .ga import GAConfig, run_ga
from .baselines import random_search

THR = (0.1, 0.05)   # пороги "практического успеха" по значению функции


def describe(values) -> dict:
    a = np.asarray(values, dtype=float)
    return {"best": float(a.min()), "mean": float(a.mean()),
            "median": float(np.median(a)), "std": float(a.std(ddof=1)),
            "worst": float(a.max())}


def evals_to(history_evals, history_best, thr):
    """Число обращений, при котором best-so-far впервые <= thr (или None)."""
    idx = np.flatnonzero(history_best <= thr)
    return int(history_evals[idx[0]]) if idx.size else None


def run_series(cfg: dict, outdir: str) -> dict:
    os.makedirs(outdir, exist_ok=True)
    os.makedirs(f"{outdir}/figures", exist_ok=True)
    d = cfg["variant"]["d"]
    alpha = cfg["function"]["alpha"]
    lo, hi = cfg["function"]["lower"], cfg["function"]["upper"]
    seeds = list(range(cfg["seed_base"], cfg["seed_base"] + cfg["runs"]))

    all_rows, histories, summary = [], {}, {}
    for name, scfg in cfg["series"].items():
        runs = []
        for seed in seeds:
            prob = HappyCat(d=d, alpha=alpha, lower=lo, upper=hi)
            if scfg["method"] == "ga":
                gc = GAConfig(budget=cfg["budget"], **scfg["ga"])
                r = run_ga(prob, gc, seed)
            else:
                r = random_search(prob, cfg["budget"], seed, scfg.get("batch", 50))
            runs.append(r)
            row = {"series": name, "seed": seed, "best_f": r.best_f,
                   "dist_to_opt": float(np.linalg.norm(r.best_x - prob.x_opt)),
                   "groove_dev": float(abs(np.sum(r.best_x ** 2) - d)),
                   "n_evals": r.n_evals, "generations": r.generations,
                   "time_s": round(r.time_s, 4)}
            for thr in THR:
                row[f"evals_to_{thr}"] = evals_to(r.history_evals, r.history_best, thr)
            all_rows.append(row)
        histories[name] = runs
        s = {"final_f": describe([r.best_f for r in runs]),
             "dist_to_opt": describe([np.linalg.norm(r.best_x + 1.0) for r in runs]),
             "groove_dev": describe([abs(np.sum(r.best_x ** 2) - d) for r in runs]),
             "time_s_mean": float(np.mean([r.time_s for r in runs])),
             "n_evals": runs[0].n_evals, "generations": runs[0].generations}
        for thr in THR:
            hits = [e for r in runs
                    if (e := evals_to(r.history_evals, r.history_best, thr)) is not None]
            s[f"success_rate_{thr}"] = len(hits) / len(runs)
            s[f"median_evals_to_{thr}"] = float(np.median(hits)) if hits else None
        summary[name] = s

    # CSV: результаты каждого запуска
    with open(f"{outdir}/runs.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    # CSV: траектории best-so-far (колонка на каждый seed)
    for name, runs in histories.items():
        with open(f"{outdir}/history_{name}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["generation", "n_evals"] + [f"seed_{r.seed}" for r in runs])
            for g in range(len(runs[0].history_best)):
                w.writerow([g, runs[0].history_evals[g]] +
                           [f"{r.history_best[g]:.12g}" for r in runs])

    with open(f"{outdir}/summary.json", "w", encoding="utf-8") as fh:
        json.dump({"config": cfg, "summary": summary}, fh, indent=2, ensure_ascii=False)

    make_plots(cfg, histories, outdir)
    return summary


def make_plots(cfg, histories, outdir):
    d = cfg["variant"]["d"]
    lo, hi = cfg["function"]["lower"], cfg["function"]["upper"]
    fig_dir = f"{outdir}/figures"
    n_runs = len(next(iter(histories.values())))
    plt.rcParams.update({"figure.dpi": 130, "font.size": 10,
                         "font.family": "DejaVu Sans"})

    # 1. Ландшафт (d=2, иллюстрация): весь домен + приближение у центра
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.4))
    for ax, a, b, logscale in ((axes[0], lo, hi, True), (axes[1], -3.0, 3.0, False)):
        g = np.linspace(a, b, 300)
        X, Y = np.meshgrid(g, g)
        P = np.column_stack([X.ravel(), Y.ravel()])
        sq = (P ** 2).sum(1)
        Z = (np.abs(sq - 2.0) ** 0.25
             + (0.5 * sq + P.sum(1)) / 2.0 + 0.5).reshape(X.shape)
        if logscale:
            levels = np.logspace(np.log10(max(float(Z.min()), 1e-6)),
                                 np.log10(float(Z.max())), 30)
        else:
            levels = 40
        cs = ax.contourf(X, Y, Z, levels=levels, cmap="viridis")
        t = np.linspace(0, 2 * np.pi, 400)
        ax.plot(np.sqrt(2) * np.cos(t), np.sqrt(2) * np.sin(t), "r--", lw=1.2,
                label="желоб: ||x||^2 = 2")
        ax.plot(-1, -1, "r*", ms=12, label="оптимум (-1, -1)")
        ax.set_xlabel("x1")
        ax.set_ylabel("x2")
        fig.colorbar(cs, ax=ax, label="f(x)")
    axes[0].set_title(f"Общий вид [{lo:.0f}, {hi:.0f}]^2, лог-уровни (d = 2)")
    axes[1].set_title("Приближение [-3, 3]^2 (d = 2)")
    axes[1].legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{fig_dir}/landscape.png")
    plt.close(fig)

    # 2. Сходимость основной конфигурации: среднее + диапазон min-max
    runs = histories[cfg["main_series"]]
    H = np.maximum(np.array([r.history_best for r in runs]), 1e-16)
    gens = np.arange(H.shape[1])
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.semilogy(gens, H.mean(0), "b-", lw=1.8,
                label=f"среднее по {n_runs} запускам")
    ax.fill_between(gens, H.min(0), H.max(0), alpha=0.25, color="b",
                    label="диапазон min-max")
    ax.set_xlabel("поколение")
    ax.set_ylabel("лучшее найденное f (log)")
    ax.set_title(f"Сходимость GA ({cfg['main_series']}), d = {d}, бюджет {cfg['budget']}")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{fig_dir}/convergence.png")
    plt.close(fig)

    # 3. Сравнение конфигураций и случайного поиска по числу обращений
    sig_fixed = cfg["series"]["ga_fixed"]["ga"]["sigma0"]
    colors = {"ga_fixed": "tab:orange", "ga_adaptive": "tab:blue",
              "random": "tab:green"}
    labels = {"ga_fixed": f"GA, фикс. sigma = {sig_fixed:g}",
              "ga_adaptive": "GA, адаптивная sigma (1/5)",
              "random": "случайный поиск"}
    grid = np.linspace(cfg["budget"] / 600, cfg["budget"], 600)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for name, runs in histories.items():
        curves = np.array([np.interp(grid, r.history_evals, r.history_best)
                           for r in runs])
        curves = np.maximum(curves, 1e-16)
        ax.semilogy(grid, curves.mean(0), color=colors[name], lw=1.8,
                    label=labels[name])
        if name != "random":
            ax.fill_between(grid, curves.min(0), curves.max(0),
                            color=colors[name], alpha=0.15)
    ax.set_xlabel("число обращений к фитнес-функции")
    ax.set_ylabel("лучшее найденное f (log)")
    ax.set_title(f"Сравнение при равном бюджете (среднее по {n_runs} запускам)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{fig_dir}/comparison.png")
    plt.close(fig)

    # 4. Boxplot итоговых значений
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    names = list(histories.keys())
    data = [[r.best_f for r in histories[n]] for n in names]
    ax.boxplot(data, showmeans=True)
    ax.set_xticks(np.arange(1, len(names) + 1))
    ax.set_xticklabels([labels[n] for n in names], fontsize=8)
    ax.set_yscale("log")
    ax.set_ylabel("итоговое лучшее f (log)")
    ax.set_title(f"Распределение результатов {n_runs} запусков")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(f"{fig_dir}/boxplot.png")
    plt.close(fig)

    # 5. Динамика адаптивной sigma
    runs = histories.get("ga_adaptive")
    if runs:
        S = np.array([r.history_sigma for r in runs])
        fig, ax = plt.subplots(figsize=(6.4, 3.6))
        ax.semilogy(np.arange(S.shape[1]), S.mean(0), "b-", lw=1.8,
                    label="средняя sigma")
        ax.fill_between(np.arange(S.shape[1]), S.min(0), S.max(0),
                        alpha=0.25, color="b", label="min-max")
        ax.set_xlabel("поколение")
        ax.set_ylabel("sigma (log)")
        ax.set_title("Адаптация масштаба мутации по правилу 1/5")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(f"{fig_dir}/sigma.png")
        plt.close(fig)