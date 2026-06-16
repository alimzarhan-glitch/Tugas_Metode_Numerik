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

def gauss_seidel(A, b, x0=None, es=5.0, max_iter=100, lam=1.0):
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)
    n = len(b)
    x = np.zeros(n) if x0 is None else np.array(x0, dtype=float)
    rows = []
    for it in range(1, max_iter + 1):
        old = x.copy()
        for i in range(n):
            raw = (b[i] - np.dot(A[i, :i], x[:i]) - np.dot(A[i, i + 1:], old[i + 1:])) / A[i, i]
            x[i] = lam * raw + (1 - lam) * old[i]
        ea = np.full(n, np.nan)
        mask = x != 0
        ea[mask] = np.abs((x[mask] - old[mask]) / x[mask]) * 100
        rows.append([it, *x, np.nanmax(ea)])
        if np.nanmax(ea) < es:
            break
    return x, np.array(rows)

def jacobi(A, b, x0=None, es=5.0, max_iter=100):
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)
    n = len(b)
    x = np.zeros(n) if x0 is None else np.array(x0, dtype=float)
    rows = []
    for it in range(1, max_iter + 1):
        old = x.copy()
        for i in range(n):
            x[i] = (b[i] - np.dot(A[i, :i], old[:i]) - np.dot(A[i, i + 1:], old[i + 1:])) / A[i, i]
        ea = np.full(n, np.nan)
        mask = x != 0
        ea[mask] = np.abs((x[mask] - old[mask]) / x[mask]) * 100
        rows.append([it, *x, np.nanmax(ea)])
        if np.nanmax(ea) < es:
            break
    return x, np.array(rows)

A = np.array([[0.8, -0.4, 0.0], [-0.4, 0.8, -0.4], [0.0, -0.4, 0.8]])
b = np.array([41.0, 25.0, 105.0])
L, U, r, x_thomas = thomas([-0.4, -0.4], [0.8, 0.8, 0.8], [-0.4, -0.4], b)
x_gs, hist = gauss_seidel(A, b, es=5)
print("L=\n", L)
print("U=\n", U)
print("RHS setelah eliminasi =", r)
print("Thomas x =", x_thomas)
print("Gauss-Seidel es<5% x =", x_gs)
print("Iterasi GS =\n", hist)
print("np.linalg.solve =", np.linalg.solve(A, b))