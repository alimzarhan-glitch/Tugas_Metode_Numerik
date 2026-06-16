import numpy as np
np.set_printoptions(precision=6, suppress=True)

def thomas(a, d, c, b):
    a = np.array(a, dtype=float)
    d = np.array(d, dtype=float)
    c = np.array(c, dtype=float)
    b = np.array(b, dtype=float)
    n = len(d)
    l = np.zeros(n - 1)
    u = d.copy()
    r = b.copy()
    for i in range(1, n):
        l[i - 1] = a[i - 1] / u[i - 1]
        u[i] = u[i] - l[i - 1] * c[i - 1]
        r[i] = r[i] - l[i - 1] * r[i - 1]
    x = np.zeros(n)
    x[-1] = r[-1] / u[-1]
    for i in range(n - 2, -1, -1):
        x[i] = (r[i] - c[i] * x[i + 1]) / u[i]
    L = np.eye(n)
    U = np.zeros((n, n))
    for i in range(n):
        U[i, i] = u[i]
        if i < n - 1:
            L[i + 1, i] = l[i]
            U[i, i + 1] = c[i]
    return L, U, r, x

A = np.array([[2.04, -1, 0, 0], [-1, 2.04, -1, 0], [0, -1, 2.04, -1], [0, 0, -1, 2.04]], float)
L, U, _, _ = thomas([-1, -1, -1], [2.04]*4, [-1, -1, -1], [40.8, 0.8, 0.8, 200.8])

def solve_lu(L, U, b):
    y = np.zeros_like(b, dtype=float)
    for i in range(len(b)):
        y[i] = b[i] - np.dot(L[i, :i], y[:i])
    x = np.zeros_like(b, dtype=float)
    for i in range(len(b)-1, -1, -1):
        x[i] = (y[i] - np.dot(U[i, i+1:], x[i+1:])) / U[i, i]
    return x

I = np.eye(4)
A_inv = np.column_stack([solve_lu(L, U, I[:, j]) for j in range(4)])
print("L=\n", L)
print("U=\n", U)
print("A^-1 dari LU=\n", A_inv)
print("Cek A @ A^-1=\n", A @ A_inv)