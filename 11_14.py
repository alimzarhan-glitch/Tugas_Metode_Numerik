import numpy as np
np.set_printoptions(precision=6, suppress=True)

# Contoh sederhana dua garis dengan slope +1 dan -1:
# y = x dan y = -x + 2 berpotongan di (1, 1).
# Iterasi koordinat yang bolak-balik pada dua garis akan memantul, bukan mendekat secara stabil.
pts = []
x, y = 0.0, 0.0
for k in range(6):
    y = x          # garis slope +1
    x = 2 - y      # garis slope -1
    pts.append((k + 1, x, y))
print("iterasi ilustratif (iter, x, y):")
print(np.array(pts))

