"""Два методи мінімізації зі спільним пошуком кроку за Арміхо."""
from dataclasses import dataclass

import numpy as np

NEWTON = "Ньютон (різницевий)"
BFGS = "BFGS"
GRAD_STOP = "досягнуто допуску за градієнтом"


@dataclass
class Evaluator:
    problem: object
    f_calls: int = 0
    g_calls: int = 0

    def value(self, x):
        self.f_calls += 1
        return self.problem.value(x)

    def gradient(self, x):
        self.g_calls += 1
        return self.problem.gradient(x)


def difference_hessian(gradient, x, h):
    matrix = np.empty((x.size, x.size))
    for j in range(x.size):
        delta = np.zeros_like(x)
        delta[j] = h * max(1.0, abs(x[j]))
        matrix[:, j] = (gradient(x + delta) - gradient(x - delta)) / (2 * delta[j])
    return (matrix + matrix.T) / 2


def armijo(value, x, fx, gradient, direction):
    slope = gradient @ direction
    alpha = 1.0
    for _ in range(50):
        trial = x + alpha * direction
        if np.array_equal(x, trial):
            break
        with np.errstate(over="ignore", invalid="ignore"):
            candidate = value(trial)
        if np.isfinite(candidate) and candidate <= fx + 1e-4 * alpha * slope:
            return trial, candidate, alpha
        alpha *= 0.5
    return None


def bfgs_update(matrix, step, gradient_change):
    """Пряма формула BFGS зі збереженням симетрії та перевіркою кривини."""
    bs = matrix @ step
    sbs = step @ bs
    sy = step @ gradient_change
    threshold = 1e-10 * np.linalg.norm(step) * np.linalg.norm(gradient_change)
    if sbs <= 0 or sy <= max(threshold, np.finfo(float).tiny):
        return matrix, "пропуск оновлення"
    updated = matrix - np.outer(bs, bs) / sbs + np.outer(gradient_change, gradient_change) / sy
    return (updated + updated.T) / 2, "оновлено"


@dataclass
class Point:
    x: np.ndarray
    value: float
    grad_norm: float
    f_calls: int
    g_calls: int
    alpha: float
    direction: str
    update: str


@dataclass
class Result:
    history: list[Point]
    reason: str
    f_calls: int
    g_calls: int


def minimize(problem, start, method, *, h=1e-5, tol=1e-6, max_iter=300):
    if method not in (NEWTON, BFGS):
        raise ValueError(f"Невідомий метод {method}")
    if not np.isfinite(h) or h <= 0 or not np.isfinite(tol) or tol <= 0 or max_iter < 0:
        raise ValueError("Перевірте крок різниць, допуск та ліміт ітерацій.")
    ev = Evaluator(problem)
    x = np.array(start, dtype=float)
    fx, grad = ev.value(x), ev.gradient(x)
    matrix = np.eye(x.size)
    history = [Point(x, fx, float(np.linalg.norm(grad)), 1, 1, 0.0, "старт", "")]
    reason = "вичерпано ліміт ітерацій"
    for k in range(max_iter + 1):
        if history[-1].grad_norm <= tol:
            reason = GRAD_STOP
            break
        if k == max_iter:
            break
        if method == NEWTON:
            matrix = difference_hessian(ev.gradient, x, h)
        mode = "основний"
        try:
            direction = np.linalg.solve(matrix, -grad)
        except np.linalg.LinAlgError:
            direction = -grad
            mode = "антиградієнт"
        if not np.all(np.isfinite(direction)) or grad @ direction >= 0:
            direction = -grad
            mode = "антиградієнт"
        accepted = armijo(ev.value, x, fx, grad, direction)
        if accepted is None:
            reason = "пошук кроку зупинився"
            break
        new_x, new_fx, alpha = accepted
        new_grad = ev.gradient(new_x)
        update = ""
        if method == BFGS:
            matrix, update = bfgs_update(matrix, new_x - x, new_grad - grad)
        x, fx, grad = new_x, new_fx, new_grad
        history.append(Point(x, fx, float(np.linalg.norm(grad)), ev.f_calls,
                             ev.g_calls, alpha, mode, update))
    return Result(history, reason, ev.f_calls, ev.g_calls)
