import math
import numpy as np
import matplotlib.pyplot as plt

# ==============================================================================
# РАЗДЕЛ 1: ПОДГОТОВКА ИНДИВИДУАЛЬНЫХ ДАННЫХ
# ==============================================================================
print("--- ШАГ 1: ФОРМИРОВАНИЕ ИСХОДНЫХ ДАННЫХ ---")
# Укажите здесь число своего дня рождения (например, 15)
N = 1

# Точки интерполяции
xs = np.array([0.0, 1.0, 2.0, 3.0])

# Ординаты в узлах согласно варианту
ys = np.array([
    1.0 + (N % 3) * 0.5,
    2.5 - (N % 4) * 0.3,
    0.5 + (N % 5) * 0.4,
    4.0 - (N % 2) * 1.0
])

print(f"Ваш вариант N = {N}")
print(f"Абсциссы: {xs}")
print(f"Ординаты: {ys}\n")

# ==============================================================================
# РАЗДЕЛ 2: РЕШЕНИЕ СЛАУ (ГАУСС С ВЫБОРОМ ВЕДУЩЕГО ЭЛЕМЕНТА)
# ==============================================================================
print("--- ШАГ 1: ПОСТРОЕНИЕ ПОЛИНОМА ЧЕРЕЗ СЛАУ ---")

# Матрица Вандермонда (степени x^3, x^2, x, 1)
M = np.array([
    [xs[0]**3, xs[0]**2, xs[0], 1.0],
    [xs[1]**3, xs[1]**2, xs[1], 1.0],
    [xs[2]**3, xs[2]**2, xs[2], 1.0],
    [xs[3]**3, xs[3]**2, xs[3], 1.0]
])
rhs = ys.copy()

det_M = np.linalg.det(M)
print(f"Определитель матрицы: {det_M:.4f} (не должен быть нулевым)")


def solve_gauss(matrix, vector):
    """Метод Гаусса с частичным выбором ведущего элемента."""
    n = len(vector)
    A = matrix.copy()
    b = vector.copy()

    # Прямой ход
    for col in range(n):
        pivot = col + np.argmax(np.abs(A[col:, col]))
        if pivot != col:
            A[[col, pivot]] = A[[pivot, col]]
            b[[col, pivot]] = b[[pivot, col]]

        for row in range(col + 1, n):
            factor = A[row, col] / A[col, col]
            A[row, col:] -= factor * A[col, col:]
            b[row] -= factor * b[col]

    # Обратный ход
    result = np.zeros(n)
    for col in range(n - 1, -1, -1):
        result[col] = (b[col] - np.dot(A[col, col+1:], result[col+1:])) / A[col, col]
    return result


coef = solve_gauss(M, rhs)
c3, c2, c1, c0 = coef
print(f"Коэффициенты: c3={c3:.4f}, c2={c2:.4f}, c1={c1:.4f}, c0={c0:.4f}\n")


def poly(x):
    """Восстановленный полином третьей степени."""
    return c3 * x**3 + c2 * x**2 + c1 * x + c0


# ==============================================================================
# РАЗДЕЛ 3: ЧИСЛЕННОЕ ИНТЕГРИРОВАНИЕ (РУЧНЫЕ ЦИКЛЫ)
# ==============================================================================
print("--- ШАГ 2: ЧИСЛЕННОЕ ИНТЕГРИРОВАНИЕ ---")
lo, hi = 0.0, 3.0

# Точное значение по формуле Ньютона-Лейбница
I_true = (c3 * (hi**4 - lo**4) / 4.0) + \
         (c2 * (hi**3 - lo**3) / 3.0) + \
         (c1 * (hi**2 - lo**2) / 2.0) + \
         (c0 * (hi - lo))
print(f"Точное значение интеграла: {I_true:.8f}\n")


def rect_left(n):
    h = (hi - lo) / n
    acc = 0.0
    for i in range(n):
        acc += poly(lo + i * h)
    return h * acc


def rect_mid(n):
    h = (hi - lo) / n
    acc = 0.0
    for i in range(n):
        acc += poly(lo + h / 2 + i * h)
    return h * acc


def trap(n):
    h = (hi - lo) / n
    acc = (poly(lo) + poly(hi)) / 2
    for i in range(1, n):
        acc += poly(lo + i * h)
    return h * acc


def simpson_third(n):
    if n % 2 != 0:
        n += 1
    h = (hi - lo) / n
    acc = poly(lo) + poly(hi)
    for i in range(1, n):
        weight = 2 if i % 2 == 0 else 4
        acc += weight * poly(lo + i * h)
    return (h / 3) * acc


def simpson_eighths(n):
    while n % 3 != 0:
        n += 1
    h = (hi - lo) / n
    acc = poly(lo) + poly(hi)
    for i in range(1, n):
        weight = 2 if i % 3 == 0 else 3
        acc += weight * poly(lo + i * h)
    return (3 * h / 8) * acc


rules = {
    "Левые прямоугольники": rect_left,
    "Средние прямоугольники": rect_mid,
    "Трапеции": trap,
    "Симпсон 1/3": simpson_third,
    "Симпсон 3/8": simpson_eighths,
}

print("Значения при n=6 и n=12:")
for name, rule in rules.items():
    v6 = rule(6)
    v12 = rule(12)
    print(f"{name:<24} | n=6: {v6:.6f} | n=12: {v12:.6f}")
print()

# ==============================================================================
# РАЗДЕЛ 4: АНАЛИЗ СХОДИМОСТИ И МНК
# ==============================================================================
print("--- ШАГ 3: АНАЛИЗ СХОДИМОСТИ (МНК) ---")
n_grid = [6, 12, 24, 48, 96]
h_grid = [(hi - lo) / n for n in n_grid]

err_table = {name: [] for name in rules}

for n in n_grid:
    for name, rule in rules.items():
        err_table[name].append(abs(I_true - rule(n)))

print(f"{'Метод':<24} | {'Ошибка (n=6)':<14} | {'Ошибка (n=96)':<14} | {'Наклон p (МНК)'}")
print("-" * 78)

slopes = {}
for name in rules:
    errs = np.array(err_table[name])
    mask = errs > 1e-15
    if np.sum(mask) > 1:
        p_val = np.polyfit(np.log(np.array(h_grid)[mask]), np.log(errs[mask]), 1)[0]
        slopes[name] = p_val
        p_text = f"{p_val:.2f}"
    else:
        slopes[name] = None
        p_text = "машинный 0"
    print(f"{name:<24} | {errs[0]:.2e}       | {errs[-1]:.2e}       | {p_text}")

# ==============================================================================
# РАЗДЕЛ 5: ГРАФИКИ
# ==============================================================================

# График 1: геометрия интеграла
plt.figure(figsize=(10, 6))
x_dense = np.linspace(-0.5, 3.5, 400)
plt.plot(x_dense, poly(x_dense), 'b-', linewidth=2, label='Полином P(x)')
plt.scatter(xs, ys, color='red', s=100, zorder=5, label='Узловые точки')

x_under = np.linspace(lo, hi, 200)
plt.fill_between(x_under, poly(x_under), color='skyblue', alpha=0.4, label='Область интегрирования')

plt.title("Геометрия интеграла")
plt.xlabel("x")
plt.ylabel("P(x)")
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.show()

# График 2: сходимость в лог-лог масштабе
plt.figure(figsize=(10, 6))

for name in rules:
    safe_errs = [max(e, 1e-16) for e in err_table[name]]
    if slopes[name] is not None:
        caption = f"{name} (наклон: {slopes[name]:.2f})"
    else:
        caption = f"{name} (машинный 0)"
    plt.loglog(h_grid, safe_errs, marker='o', label=caption)

plt.title("Сходимость численных методов (Log-Log)")
plt.xlabel("Шаг сетки h (логарифмический масштаб)")
plt.ylabel("Абсолютная погрешность (логарифмический масштаб)")
plt.grid(True, which="both", ls="--", alpha=0.6)
plt.legend()
plt.show()