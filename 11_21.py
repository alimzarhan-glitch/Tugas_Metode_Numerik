import numpy as np
np.set_printoptions(precision=6, suppress=True)

A = np.array([[1, 2], [3, 4]], float)
Aug = np.hstack((A, np.eye(A.shape[0])))
print(Aug)
