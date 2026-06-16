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

d = [2.01475]*4
a = [-0.020875]*3
c = [-0.020875]*3
b = [4.175, 0.0, 0.0, 2.0875]
L, U, r, T = thomas(a, d, c, b)
print("L=\n", L)
print("U=\n", U)
print("RHS eliminasi =", r)
print("T =", T)