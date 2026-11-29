"""Запуск у PyCharm: Run 'main'. Результати зберігаються поруч із програмою."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from methods import BFGS, GRAD_STOP, NEWTON, minimize
from problems import CASES, QUADRATIC, ROSEN

OUT = Path(__file__).resolve().parent / "results"
TOL = 1e-6
MAX_ITER = 300
DEFAULT_H = 1e-5
H_VALUES = (1e-2, DEFAULT_H, 1e-8, 1e-12)
METHODS = (NEWTON, BFGS)
COLORS = ("#125a89", "#b64514")


def run(problem, start, method, h=DEFAULT_H):
    return minimize(problem, start, method, h=h, tol=TOL, max_iter=MAX_ITER)


def vector_text(vector):
    return "(" + ", ".join(f"{v:.12g}" for v in vector) + ")"


def write_csv(name, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter=";")
        writer.writeheader()
        writer.writerows(rows)


def check_implementation():
    checks = []
    for pb, label, start in CASES:
        x = np.array(start)
        eye = np.eye(len(x))
        delta = 1e-5
        numerical = np.array([(pb.value(x + delta*d) - pb.value(x - delta*d)) /
                              (2*delta) for d in eye])
        grad = pb.gradient(x)
        np.testing.assert_allclose(grad, numerical, rtol=1e-6, atol=1e-6)
        checks.append(f"Градієнт: {pb.name}, {label}. Макс. абсолютна різниця "
                      f"{np.max(np.abs(grad - numerical)):.3g}.")
    for method in METHODS:
        res = run(QUADRATIC, (3, -2), method)
        assert res.reason == GRAD_STOP
        np.testing.assert_allclose(res.history[-1].x, [0, 0], atol=TOL)
        if method == NEWTON:
            assert len(res.history) == 2 and res.g_calls == 6
        checks.append(f"Квадратичний контроль, {method}. Кроків {len(res.history)-1}, "
                      f"f = {res.history[-1].value:.3g}, викликів ∇f = {res.g_calls}.")
    return checks


def summary(problem, label, start, method, h, result):
    last = result.history[-1]
    distances = {key: np.linalg.norm(last.x - ref)
                 for key, ref in problem.references.items()}
    key = min(distances, key=distances.get)
    return {"Задача": problem.name, "Старт": label, "x0": vector_text(start),
            "Метод": method, "h": h if method == NEWTON else "",
            "x": vector_text(last.x), "f": last.value, "Норма градієнта": last.grad_norm,
            "Ітерації": len(result.history)-1, "Виклики f": result.f_calls,
            "Виклики градієнта": result.g_calls, "Причина зупинки": result.reason,
            "Найближчий еталон": key, "Відстань до еталона": distances[key]}


def make_plots(pairs):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.9), constrained_layout=True)
    for ax, (pb, label, _, results) in zip(axes.flat, pairs):
        for method, color, res in zip(METHODS, COLORS, results):
            ax.semilogy([max(step.grad_norm, 1e-18) for step in res.history],
                        label=method, color=color, lw=1.8)
        ax.axhline(TOL, color="#586670", linestyle=":", label="Допуск")
        ax.set(title=f"{pb.name} · {label} старт", xlabel="Номер ітерації",
               ylabel="Норма градієнта")
        ax.grid(alpha=.22)
    axes[0, 0].legend(fontsize=8)
    fig.savefig(OUT / "convergence.png", dpi=155)
    plt.close(fig)

    results = next(pair[3] for pair in pairs if pair[0] is ROSEN)
    u, v = np.meshgrid(np.linspace(-1.5, 1.35, 450), np.linspace(-.55, 1.65, 400))
    z = (1-u)**2 + 100*(v-u*u)**2
    fig, ax = plt.subplots(figsize=(7.4, 5.3), constrained_layout=True)
    contours = ax.contour(u, v, z, levels=[.1, 1, 4, 10, 30, 100, 300, 700],
                          colors="#abb7bd", linewidths=.8)
    ax.clabel(contours, fmt="%g", fontsize=8)
    for method, color, res, marker in zip(METHODS, COLORS, results, ("o", "^")):
        points = np.array([step.x for step in res.history])
        ax.plot(*points.T, marker=marker, ms=3, lw=1.3, color=color, label=method)
    ax.scatter([-1.2], [1], s=55, facecolors="white", edgecolors="#222222",
               label="Старт", zorder=4)
    ax.scatter([1], [1], marker="*", s=120, color="#222222", label="Мінімум", zorder=5)
    ax.set(xlabel="x₁", ylabel="x₂", title="Шляхи до мінімуму функції Розенброка")
    ax.legend(fontsize=9, loc="lower right")
    fig.savefig(OUT / "rosenbrock_paths.png", dpi=155)
    plt.close(fig)


def main():
    checks = check_implementation()
    OUT.mkdir(exist_ok=True)
    totals, histories, sensitivity, pairs = [], [], [], []
    for pb, label, start in CASES:
        results = []
        for method in METHODS:
            result = run(pb, start, method)
            results.append(result)
            row = summary(pb, label, start, method, DEFAULT_H, result)
            totals.append(row)
            print(f"{pb.name:20} {label:12} {method:20} "
                  f"k={row['Ітерації']:3}  f={row['f']:.8g}  "
                  f"∇={row['Норма градієнта']:.2g}  {result.reason}")
            for k, point in enumerate(result.history):
                histories.append({"Задача": pb.name, "Старт": label, "Метод": method,
                                  "k": k, "x": vector_text(point.x), "f": point.value,
                                  "Норма градієнта": point.grad_norm, "alpha": point.alpha,
                                  "Виклики f": point.f_calls, "Виклики градієнта": point.g_calls,
                                  "Напрям": point.direction, "Оновлення BFGS": point.update})
        pairs.append((pb, label, start, results))
        if label == "стандартний":
            for h in H_VALUES:
                result = results[0] if h == DEFAULT_H else run(pb, start, NEWTON, h)
                sensitivity.append(summary(pb, label, start, NEWTON, h, result))
    write_csv("comparison.csv", totals)
    write_csv("history.csv", histories)
    write_csv("sensitivity.csv", sensitivity)
    (OUT / "checks.txt").write_text("\n".join(checks) + "\n", encoding="utf-8")
    make_plots(pairs)
    print(f"Таблиці, перевірки та графіки збережено в {OUT}")


if __name__ == "__main__":
    main()
