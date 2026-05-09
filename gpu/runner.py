from numba import cuda

from .julia_kernel import julia_kernel
from .memory import move_julia_data_to_gpu
from .launch import get_launch_config

def launch_julia_kernel (z0, julia_set, c, R, max_iter):

    #move to gpu
    d_z0, d_julia_set = move_julia_data_to_gpu(z0, julia_set)

    height, width = z0.shape

    #get blocks and threads
    blocks_per_grid, threads_per_block = get_launch_config(width, height)

    #launch kernel
    julia_kernel[blocks_per_grid, threads_per_block](
        d_z0,
        d_julia_set,
        c,
        R,
        max_iter
    )

    #copy result back
    result = d_julia_set.copy_to_host()

    return result
