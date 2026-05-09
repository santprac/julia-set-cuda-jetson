#Question: Element wise scaling
#B[i] = 3 * A[i] + 1

import numpy as np
from numba import cuda

#kernel
@cuda.jit
def scaling_function_cuda(A, B, n):
    # define the global thread index
    # Gives a unique index per thread
    i = cuda.grid(1)

    # total number of threads in the entire grid
    stride = cuda.gridsize(1)

    #scaling the element
    for idx in range(i, n, stride):
        B[idx] = A[idx] * 3 + 1


n = 10
A = np.arange(n, dtype=np.float32)
B = np.zeros_like(A)

d_A = cuda.to_device(A)
d_B = cuda.device_array_like(B)

threads_per_block = 4
blocks_per_grid = 1

scaling_function_cuda[blocks_per_grid, threads_per_block](d_A, d_B, n)

result = d_B.copy_to_host()


print(result)


