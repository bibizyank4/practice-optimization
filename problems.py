"""Функції Moré, Garbow і Hillstrom (1981). Нормування f = rᵀr."""
from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class Problem:
    name: str
    residuals: Callable
    jacobian: Callable
    references: dict

    def value(self, x):
        residual = self.residuals(x)
        return float(residual @ residual)

    def gradient(self, x):
        return 2 * (self.jacobian(x).T @ self.residuals(x))


def rosen_residuals(x):
    a, b = x
    return np.array([10 * (b - a**2), 1 - a])


def rosen_jacobian(x):
    return np.array([[-20 * x[0], 10], [-1, 0]])


def roth_residuals(x):
    a, b = x
    return np.array([a - 13 + ((5 - b) * b - 2) * b,
                     a - 29 + ((b + 1) * b - 14) * b])


def roth_jacobian(x):
    b = x[1]
    return np.array([[1, -3 * b**2 + 10 * b - 2],
                     [1, 3 * b**2 + 2 * b - 14]])


def powell_residuals(x):
    a, b, c, d = x
    return np.array([a + 10*b, np.sqrt(5) * (c - d),
                     (b - 2*c)**2, np.sqrt(10) * (a - d)**2])


def powell_jacobian(x):
    a, b, c, d = x
    u = 2 * (b - 2*c)
    v = 2 * np.sqrt(10) * (a - d)
    return np.array([[1, 10, 0, 0], [0, 0, np.sqrt(5), -np.sqrt(5)],
                     [0, u, -2*u, 0], [v, 0, 0, -v]])


local_y = (2 - np.sqrt(22)) / 3
local_x = 21 + 8*local_y - 3*local_y**2
ROSEN = Problem("Розенброк", rosen_residuals, rosen_jacobian,
                {"глобальний": (1, 1)})
ROTH = Problem("Фройденштейн — Рот", roth_residuals, roth_jacobian,
               {"глобальний": (5, 4), "локальний": (local_x, local_y)})
POWELL = Problem("Пауелл", powell_residuals, powell_jacobian,
                 {"глобальний": (0, 0, 0, 0)})
QUADRATIC = Problem("Квадратичний контроль", lambda x: np.array([x[0], 2*x[1]]),
                    lambda x: np.diag([1.0, 2.0]), {"глобальний": (0, 0)})

# Позначка «додатковий» означає власний старт експерименту.
CASES = [(ROSEN, "стандартний", (-1.2, 1.0)),
         (ROTH, "стандартний", (0.5, -2.0)),
         (ROTH, "додатковий", (4.0, 3.5)),
         (POWELL, "стандартний", (3.0, -1.0, 0.0, 1.0))]
