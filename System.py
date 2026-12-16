# ============================================
# Блок 1. Аналитический вывод весов квадратуры
# ============================================

import sympy as sp

a, b = sp.symbols('a b')                 # концы промежутка
w0, w1, w2 = sp.symbols('w0 w1 w2')      # веса (коэффициенты)

h = b - a                                 # длина промежутка

# Условия точности на многочленах степеней 0, 1, 2
equations = [
    sp.Eq(w0 + w1 + w2, h),
    sp.Eq(w1 * (h / 2) + w2 * h, h**2 / 2),
    sp.Eq(w1 * (h / 2)**2 + w2 * h**2, h**3 / 3),
]

solution = sp.solve(equations, (w0, w1, w2))

print("Промежуток [a, b], длина h = b - a (h != 0)")
for label, sym in zip(("w0", "w1", "w2"), (w0, w1, w2)):
    print(f"{label} = {sp.factor(solution[sym])}")

residuals = [sp.simplify((eq.lhs - eq.rhs).subs(solution)) for eq in equations]
print("Остатки после подстановки:", residuals)


# ============================================
# Блок 2. Численное интегрирование
# ============================================

import numpy as np
from scipy.integrate import quad


def f(t):
    """Подынтегральная функция sin(t)/t."""
    return np.sin(t) / t


A, B = 1.0, 2.0
N = 6
dx = (B - A) / N


def quadrature(n_points):
    """Составная квадратура с 1, 2 или 3 узлами на отрезке."""
    acc = 0.0
    for i in range(N):
        lo = A + i * dx
        hi = lo + dx

        if n_points == 1:
            acc += dx * f((lo + hi) / 2)
        elif n_points == 2:
            acc += dx * (f(lo) + f(hi)) / 2
        elif n_points == 3:
            acc += dx * (f(lo) + 4 * f((lo + hi) / 2) + f(hi)) / 6
    return acc


def trap_rule():
    """Составное правило трапеций."""
    s = (f(A) + f(B)) / 2
    for i in range(1, N):
        s += f(A + i * dx)
    return s * dx


def simpson_rule():
    """Составное правило Симпсона."""
    s = f(A) + f(B)
    for i in range(1, N):
        s += (2 if i % 2 == 0 else 4) * f(A + i * dx)
    return s * dx / 3


def rule_3_8():
    """Правило 3/8."""
    s = f(A) + f(B)
    for i in range(1, N):
        s += (2 if i % 3 == 0 else 3) * f(A + i * dx)
    return s * 3 * dx / 8


exact, _ = quad(f, A, B)

methods = {
    "Квадратура, 1 узел": quadrature(1),
    "Квадратура, 2 узла": quadrature(2),
    "Квадратура, 3 узла": quadrature(3),
    "Трапеции": trap_rule(),
    "Симпсон": simpson_rule(),
    "3/8": rule_3_8(),
}

print(f"\nТочное значение: {exact:.10f}\n")

for name, value in methods.items():
    err = abs(exact - value)
    print(f"{name}: {value:.10f}  (погрешность: {err:.10f})")

winner = min(methods, key=lambda k: abs(exact - methods[k]))
print(f"\nНаиболее точный метод: {winner}")